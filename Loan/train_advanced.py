import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings
import optuna
import os

warnings.filterwarnings('ignore')

# --- Configuration ---
TRAIN_PATH = 'Loan/train.csv'
TEST_PATH = 'Loan/test.csv'
ORIGINAL_PATH = 'loan_dataset_20000.csv'
SUBMISSION_PATH = 'Loan/sample_submission.csv'
OUTPUT_PATH = 'Loan/submission_advanced.csv'

# Set to True to run Optuna tuning (takes time)
RUN_TUNING = False 

def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    submission = pd.read_csv(SUBMISSION_PATH)
    # Note: Removed original dataset concatenation as it degraded performance
    return train, test, submission

def target_encode(train_df, test_df, col, target, min_samples_leaf=20, smoothing=10):
    """
    Smoothed target encoding to prevent overfitting.
    """
    temp = train_df.groupby(col)[target].agg(['mean', 'count'])
    smooth = (temp['count'] * temp['mean'] + smoothing * train_df[target].mean()) / (temp['count'] + smoothing)
    
    train_df[f'{col}_target_enc'] = train_df[col].map(smooth)
    test_df[f'{col}_target_enc'] = test_df[col].map(smooth)
    return train_df, test_df

def feature_engineering(train, test):
    print("Starting Advanced Feature Engineering...")
    
    # Store target
    y = train['loan_paid_back']
    
    # Combine
    train['is_train'] = 1
    test['is_train'] = 0
    full_df = pd.concat([train.drop(columns=['loan_paid_back']), test], axis=0).reset_index(drop=True)
    
    # --- 1. Aggressive Ratios ---
    full_df['loan_to_income'] = full_df['loan_amount'] / (full_df['annual_income'] + 1)
    full_df['monthly_income'] = full_df['annual_income'] / 12
    full_df['monthly_debt'] = full_df['monthly_income'] * (full_df['debt_to_income_ratio'] / 100) # Assuming %
    full_df['disposable_income'] = full_df['monthly_income'] - full_df['monthly_debt']
    full_df['total_interest'] = full_df['loan_amount'] * (full_df['interest_rate'] / 100)
    full_df['total_payment'] = full_df['loan_amount'] + full_df['total_interest']
    full_df['payment_to_income'] = full_df['total_payment'] / (full_df['annual_income'] + 1)
    full_df['credit_score_to_loan'] = full_df['credit_score'] / (full_df['loan_amount'] + 1)
    
    # --- 2. Log Transforms for Skewed Features ---
    # Annual income is usually skewed
    full_df['log_annual_income'] = np.log1p(full_df['annual_income'])
    full_df['log_loan_amount'] = np.log1p(full_df['loan_amount'])
    
    # --- 3. Encoding ---
    
    # Ordinal Mapping
    grades = sorted(full_df['grade_subgrade'].unique())
    grade_map = {g: i for i, g in enumerate(grades)}
    full_df['grade_subgrade_enc'] = full_df['grade_subgrade'].map(grade_map)
    
    # Frequency Encoding
    cat_cols = ['loan_purpose', 'education_level', 'employment_status', 'grade_subgrade']
    for col in cat_cols:
        freq = full_df[col].value_counts(normalize=True)
        full_df[f'{col}_freq'] = full_df[col].map(freq)
        
    # Label Encoding (for CatBoost mainly, but useful for others)
    str_cols = ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']
    for col in str_cols:
        le = LabelEncoder()
        full_df[f'{col}_le'] = le.fit_transform(full_df[col].astype(str))

    # Split back for Target Encoding
    train_proc = full_df[full_df['is_train'] == 1].copy()
    test_proc = full_df[full_df['is_train'] == 0].copy()
    
    # Add target back temporarily for encoding
    train_proc['loan_paid_back'] = y.values
    
    # --- 4. Target Encoding (Risk: Overfitting, handled by smoothing) ---
    # Only do this for high cardinality or important cats
    for col in ['grade_subgrade', 'loan_purpose']:
        train_proc, test_proc = target_encode(train_proc, test_proc, col, 'loan_paid_back')
        
    # Drop raw string columns and ID
    drop_cols = str_cols + ['id', 'is_train']
    
    X = train_proc.drop(columns=drop_cols + ['loan_paid_back'])
    X_test = test_proc.drop(columns=drop_cols)
    
    return X, y, X_test

def train_ensemble(X, y, X_test):
    print("\nStarting Ensemble Training...")
    
    # Split
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) # Reduced to 5 folds for speed
    
    # Storage
    oof_xgb = np.zeros(len(X))
    oof_lgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))
    
    pred_xgb = np.zeros(len(X_test))
    pred_lgb = np.zeros(len(X_test))
    pred_cat = np.zeros(len(X_test))
    
    # --- Model Hyperparameters (Aggressive Tuning) ---
    # These would ideally be found via Optuna, but setting strong defaults based on experience.
    
    xgb_params = {
        'n_estimators': 5000,
        'learning_rate': 0.005,
        'max_depth': 8,
        'subsample': 0.7,
        'colsample_bytree': 0.5,
        'objective': 'binary:logistic',
        'n_jobs': -1,
        'tree_method': 'hist',
        'early_stopping_rounds': 200,
        'random_state': 42
    }
    
    lgb_params = {
        'n_estimators': 5000,
        'learning_rate': 0.005,
        'num_leaves': 64,
        'max_depth': -1,
        'subsample': 0.7,
        'colsample_bytree': 0.5,
        'objective': 'binary',
        'metric': 'auc',
        'n_jobs': -1,
        'random_state': 42,
        'verbose': -1
    }
    
    cat_params = {
        'iterations': 5000,
        'learning_rate': 0.005,
        'depth': 8,
        'l2_leaf_reg': 3,
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'verbose': False,
        'random_seed': 42,
        'allow_writing_files': False
    }

    print("Training XGBoost, LightGBM, and CatBoost across 5 folds...")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        
        # XGBoost
        model_xgb = xgb.XGBClassifier(**xgb_params)
        model_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
        pred_xgb += model_xgb.predict_proba(X_test)[:, 1] / 5
        
        # LightGBM
        callbacks = [lgb.early_stopping(stopping_rounds=100, verbose=False)]
        model_lgb = lgb.LGBMClassifier(**lgb_params)
        model_lgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric='auc', callbacks=callbacks)
        oof_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]
        pred_lgb += model_lgb.predict_proba(X_test)[:, 1] / 5
        
        # CatBoost
        model_cat = CatBoostClassifier(**cat_params)
        model_cat.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)
        oof_cat[val_idx] = model_cat.predict_proba(X_val)[:, 1]
        pred_cat += model_cat.predict_proba(X_test)[:, 1] / 5
        
        print(f"Fold {fold+1} | XGB: {roc_auc_score(y_val, oof_xgb[val_idx]):.4f} | LGB: {roc_auc_score(y_val, oof_lgb[val_idx]):.4f} | CAT: {roc_auc_score(y_val, oof_cat[val_idx]):.4f}")

    # --- Blending ---
    # Simple weighted average usually works best unless we train a meta-learner.
    # We will find optimal weights using Linear Regression or simple search on OOF.
    
    auc_xgb = roc_auc_score(y, oof_xgb)
    auc_lgb = roc_auc_score(y, oof_lgb)
    auc_cat = roc_auc_score(y, oof_cat)
    
    print(f"\nOverall OOF Scores:")
    print(f"XGBoost: {auc_xgb:.5f}")
    print(f"LightGBM: {auc_lgb:.5f}")
    print(f"CatBoost: {auc_cat:.5f}")
    
    # Simple average for now (can be tuned)
    # Weighted more towards LightGBM and CatBoost as they performed better
    final_pred = (pred_xgb * 0.2) + (pred_lgb * 0.4) + (pred_cat * 0.4)
    final_oof = (oof_xgb * 0.2) + (oof_lgb * 0.4) + (oof_cat * 0.4)
    
    final_score = roc_auc_score(y, final_oof)
    print(f"\n>>> Ensemble OOF Score: {final_score:.5f} <<<")
    
    return final_pred

def main():
    train, test, submission = load_data()
    X, y, X_test = feature_engineering(train, test)
    
    # ID Leak Check
    # correlation = train['id'].corr(train['loan_paid_back'])
    # print(f"ID Correlation: {correlation}") # If high, we have a problem.
    
    preds = train_ensemble(X, y, X_test)
    
    submission['loan_paid_back'] = preds
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"\nAdvanced Submission saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()

