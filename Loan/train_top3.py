import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures
import warnings
import os

warnings.filterwarnings('ignore')

# --- Configuration ---
TRAIN_PATH = 'Loan/train.csv'
TEST_PATH = 'Loan/test.csv'
SUBMISSION_PATH = 'Loan/sample_submission.csv'
OUTPUT_PATH = 'Loan/submission_top3.csv'

def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    submission = pd.read_csv(SUBMISSION_PATH)
    return train, test, submission

def feature_engineering(train, test):
    print("Starting Deep Feature Engineering...")
    
    y = train['loan_paid_back']
    train['is_train'] = 1
    test['is_train'] = 0
    full_df = pd.concat([train.drop(columns=['loan_paid_back']), test], axis=0).reset_index(drop=True)
    
    # 1. Standard Ratios
    full_df['loan_to_income'] = full_df['loan_amount'] / (full_df['annual_income'] + 1)
    full_df['monthly_income'] = full_df['annual_income'] / 12
    full_df['monthly_debt'] = full_df['monthly_income'] * (full_df['debt_to_income_ratio'] / 100)
    full_df['disposable_income'] = full_df['monthly_income'] - full_df['monthly_debt']
    full_df['total_interest'] = full_df['loan_amount'] * (full_df['interest_rate'] / 100)
    full_df['total_payment'] = full_df['loan_amount'] + full_df['total_interest']
    
    # 2. Polynomial Features (Interaction)
    # Focus on the most important numerical features to find hidden interactions
    poly_cols = ['annual_income', 'loan_amount', 'interest_rate', 'debt_to_income_ratio', 'credit_score']
    
    # Create interactions (degree 2)
    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    poly_feats = poly.fit_transform(full_df[poly_cols])
    
    # Create DataFrame for poly feats
    poly_df = pd.DataFrame(poly_feats, columns=[f"poly_{i}" for i in range(poly_feats.shape[1])])
    
    # Concatenate poly feats (reset index to be safe)
    full_df = pd.concat([full_df.reset_index(drop=True), poly_df.reset_index(drop=True)], axis=1)
    
    # 3. Log Transforms
    full_df['log_annual_income'] = np.log1p(full_df['annual_income'])
    
    # 4. Categorical Encoding
    grades = sorted(full_df['grade_subgrade'].unique())
    grade_map = {g: i for i, g in enumerate(grades)}
    full_df['grade_subgrade_enc'] = full_df['grade_subgrade'].map(grade_map)
    
    cat_cols = ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']
    for col in cat_cols:
        le = LabelEncoder()
        full_df[f'{col}_le'] = le.fit_transform(full_df[col].astype(str))
        
    # Drop raw columns
    drop_cols = cat_cols + ['id', 'is_train']
    
    X = full_df[full_df['is_train'] == 1].drop(columns=drop_cols)
    X_test = full_df[full_df['is_train'] == 0].drop(columns=drop_cols)
    
    return X, y, X_test

def train_and_predict(X, y, X_test, model_type='lgb'):
    """
    Trains a single model type with 10-fold CV and returns predictions.
    """
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    print(f"Training {model_type}...")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        
        if model_type == 'lgb':
            model = lgb.LGBMClassifier(
                n_estimators=3000,
                learning_rate=0.01,
                num_leaves=31,
                max_depth=-1,
                subsample=0.8,
                colsample_bytree=0.6,
                objective='binary',
                metric='auc',
                n_jobs=-1,
                random_state=42,
                verbose=-1
            )
            callbacks = [lgb.early_stopping(stopping_rounds=100, verbose=False)]
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric='auc', callbacks=callbacks)
            
        elif model_type == 'xgb':
            model = xgb.XGBClassifier(
                n_estimators=3000,
                learning_rate=0.01,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.6,
                objective='binary:logistic',
                n_jobs=-1,
                tree_method='hist',
                early_stopping_rounds=100,
                random_state=42
            )
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            
        elif model_type == 'cat':
            model = CatBoostClassifier(
                iterations=3000,
                learning_rate=0.01,
                depth=6,
                l2_leaf_reg=5,
                loss_function='Logloss',
                eval_metric='AUC',
                verbose=False,
                random_seed=42,
                allow_writing_files=False
            )
            model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)
            
        val_pred = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_pred
        test_preds += model.predict_proba(X_test)[:, 1] / 10
        
    score = roc_auc_score(y, oof_preds)
    print(f"{model_type.upper()} OOF Score: {score:.5f}")
    
    return oof_preds, test_preds

def main():
    train, test, submission = load_data()
    X, y, X_test = feature_engineering(train, test)
    
    # --- Round 1: Initial Models ---
    print("\n>>> Round 1: Training Initial Models <<<")
    oof_lgb, pred_lgb = train_and_predict(X, y, X_test, 'lgb')
    oof_cat, pred_cat = train_and_predict(X, y, X_test, 'cat')
    
    # Weighted Average for Pseudo-Labeling Selection
    # Giving more weight to LGBM/Cat based on previous performance
    ensemble_pred = (pred_lgb * 0.5) + (pred_cat * 0.5)
    
    # --- Round 2: Pseudo-Labeling ---
    print("\n>>> Round 2: Pseudo-Labeling <<<")
    
    # Select high confidence predictions
    # Top 5% most confident 1s and 0s
    upper_threshold = np.percentile(ensemble_pred, 95)
    lower_threshold = np.percentile(ensemble_pred, 5)
    
    print(f"Thresholds: < {lower_threshold:.4f} and > {upper_threshold:.4f}")
    
    high_conf_indices = np.where((ensemble_pred > upper_threshold) | (ensemble_pred < lower_threshold))[0]
    
    if len(high_conf_indices) > 0:
        print(f"Adding {len(high_conf_indices)} pseudo-labeled samples...")
        
        # Create pseudo-labeled dataframe
        X_pseudo = X_test.iloc[high_conf_indices].copy()
        # Create binary targets based on threshold (soft labels or hard labels? Hard is usually safer for boosting)
        y_pseudo = (ensemble_pred[high_conf_indices] > 0.5).astype(int)
        y_pseudo = pd.Series(y_pseudo, index=X_pseudo.index)
        
        # Concatenate with original training data
        X_aug = pd.concat([X, X_pseudo], axis=0).reset_index(drop=True)
        y_aug = pd.concat([y, y_pseudo], axis=0).reset_index(drop=True)
        
        # Retrain BEST model (LightGBM) on Augmented Data
        # We perform full training on augmented data, usually we don't CV again to save time, 
        # but for top performance, we should train on full X_aug and predict X_test.
        
        print("Retraining LightGBM on Augmented Data...")
        model_final = lgb.LGBMClassifier(
            n_estimators=4000,
            learning_rate=0.01,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.6,
            objective='binary',
            metric='auc',
            n_jobs=-1,
            random_state=42,
            verbose=-1
        )
        
        model_final.fit(X_aug, y_aug)
        final_preds = model_final.predict_proba(X_test)[:, 1]
        
    else:
        print("No confident predictions found. Using ensemble prediction.")
        final_preds = ensemble_pred
        
    # Save
    submission['loan_paid_back'] = final_preds
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"\nTop 3 Submission saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()

