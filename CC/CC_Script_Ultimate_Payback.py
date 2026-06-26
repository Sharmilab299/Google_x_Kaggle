"""
Ultimate Loan Payback Prediction Script
Implementing top strategies from Kaggle competition:
1. Boosting Over Residuals (Chris Deotte's approach)
2. Advanced Feature Engineering
3. Multi-model Ensemble (XGB, LGBM, CatBoost)
4. Target Encoding with proper CV
5. Blending and Stacking
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings
import gc
from typing import Tuple, List, Dict
import os

warnings.filterwarnings('ignore')

# Configuration
# Paths adjusted for your specific workspace layout
TRAIN_DATA_DIR = 'Traindata'
LOAN_DIR = 'Loan'
ROOT_DIR = '.'
N_FOLDS = 10
RANDOM_STATE = 42

def load_all_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all training data, test data, and original dataset."""
    print("Loading data...")
    
    # Load training parts from the new Traindata folder
    train_parts = []
    print(f"Reading from {TRAIN_DATA_DIR}...")
    for i in range(1, 6):
        file_path = f'{TRAIN_DATA_DIR}/train_part_{i}.csv'
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            train_parts.append(df)
            print(f"  Loaded part {i}: {df.shape}")
        else:
            print(f"  WARNING: Could not find {file_path}")
            
    train = pd.concat(train_parts, ignore_index=True)
    
    # Load test and original data
    print(f"Reading from {LOAN_DIR} and root...")
    test = pd.read_csv(f'{LOAN_DIR}/test.csv')
    
    # Check for original dataset in root or Loan dir
    if os.path.exists('loan_dataset_20000.csv'):
        original = pd.read_csv('loan_dataset_20000.csv')
    else:
        original = pd.read_csv(f'{LOAN_DIR}/loan_dataset_20000.csv')
        
    submission = pd.read_csv(f'{LOAN_DIR}/sample_submission.csv')
    
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    print(f"Original shape: {original.shape}")
    
    return train, test, original, submission


def create_grade_mapping() -> Dict[str, int]:
    """Create ordinal mapping for grade_subgrade."""
    grades = []
    for letter in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
        for num in range(1, 6):
            grades.append(f"{letter}{num}")
    return {g: i for i, g in enumerate(grades)}


def target_encode_cv(train_df: pd.DataFrame, test_df: pd.DataFrame, 
                     col: str, target: str, n_folds: int = 5, 
                     smoothing: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Target encoding with cross-validation to prevent leakage.
    """
    train_enc = np.zeros(len(train_df))
    test_enc = np.zeros(len(test_df))
    
    global_mean = train_df[target].mean()
    
    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    
    for train_idx, val_idx in kf.split(train_df, train_df[target]):
        # Calculate target statistics on training fold
        temp = train_df.iloc[train_idx].groupby(col)[target].agg(['mean', 'count'])
        smooth = (temp['count'] * temp['mean'] + smoothing * global_mean) / (temp['count'] + smoothing)
        
        # Apply to validation fold
        # Use map and fillna with global mean for unseen categories
        train_enc[val_idx] = train_df.iloc[val_idx][col].map(smooth).fillna(global_mean)
    
    # For test set, use all training data
    temp = train_df.groupby(col)[target].agg(['mean', 'count'])
    smooth = (temp['count'] * temp['mean'] + smoothing * global_mean) / (temp['count'] + smoothing)
    test_enc = test_df[col].map(smooth).fillna(global_mean)
    
    return train_enc, test_enc.values


def advanced_feature_engineering(train: pd.DataFrame, test: pd.DataFrame, 
                                  target_col: str = 'loan_paid_back') -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Advanced feature engineering based on top-scoring notebooks.
    """
    print("Starting Advanced Feature Engineering...")
    
    # Store target
    y = train[target_col].values
    
    # Combine for consistent processing
    train['is_train'] = 1
    test['is_train'] = 0
    test[target_col] = np.nan
    
    full_df = pd.concat([train, test], axis=0, ignore_index=True)
    
    # === 1. Grade Encoding (Ordinal) ===
    grade_map = create_grade_mapping()
    full_df['grade_enc'] = full_df['grade_subgrade'].map(grade_map)
    
    # Extract grade letter and number
    full_df['grade_letter'] = full_df['grade_subgrade'].str[0]
    full_df['grade_number'] = full_df['grade_subgrade'].str[1].astype(int)
    
    # Letter encoding
    letter_map = {l: i for i, l in enumerate(['A', 'B', 'C', 'D', 'E', 'F', 'G'])}
    full_df['grade_letter_enc'] = full_df['grade_letter'].map(letter_map)
    
    # === 2. Financial Ratios ===
    eps = 1e-6
    
    # Core ratios
    full_df['loan_to_income'] = full_df['loan_amount'] / (full_df['annual_income'] + eps)
    full_df['monthly_income'] = full_df['annual_income'] / 12
    
    # DTI processing (assuming it's a ratio, not percentage)
    full_df['monthly_debt'] = full_df['monthly_income'] * full_df['debt_to_income_ratio']
    full_df['disposable_income'] = full_df['monthly_income'] - full_df['monthly_debt']
    
    # Interest and payment calculations
    full_df['interest_amount'] = full_df['loan_amount'] * (full_df['interest_rate'] / 100)
    full_df['total_payment'] = full_df['loan_amount'] + full_df['interest_amount']
    full_df['payment_to_income'] = full_df['total_payment'] / (full_df['annual_income'] + eps)
    
    # Credit score related
    full_df['credit_score_to_loan'] = full_df['credit_score'] / (full_df['loan_amount'] + eps)
    full_df['credit_score_to_income'] = full_df['credit_score'] / (full_df['annual_income'] + eps)
    
    # Interest burden
    full_df['interest_burden'] = full_df['interest_rate'] * full_df['loan_to_income']
    
    # === 3. Log Transforms ===
    for col in ['annual_income', 'loan_amount', 'monthly_income', 'total_payment']:
        full_df[f'log_{col}'] = np.log1p(full_df[col])
    
    # === 4. Categorical Encodings ===
    cat_cols = ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose']
    
    # Label Encoding
    for col in cat_cols:
        le = LabelEncoder()
        full_df[f'{col}_le'] = le.fit_transform(full_df[col].astype(str))
    
    # Frequency Encoding
    for col in cat_cols + ['grade_subgrade']:
        freq = full_df[col].value_counts(normalize=True)
        full_df[f'{col}_freq'] = full_df[col].map(freq)
    
    # === 5. Interaction Features ===
    # Credit score * DTI
    full_df['credit_dti_interaction'] = full_df['credit_score'] * full_df['debt_to_income_ratio']
    
    # Income * Credit Score
    full_df['income_credit_interaction'] = full_df['log_annual_income'] * full_df['credit_score']
    
    # Loan * Interest Rate
    full_df['loan_interest_interaction'] = full_df['loan_amount'] * full_df['interest_rate']
    
    # Grade * Loan Amount
    full_df['grade_loan_interaction'] = full_df['grade_enc'] * full_df['loan_amount']
    
    # === 6. Binned Features ===
    full_df['credit_score_bin'] = pd.cut(full_df['credit_score'], bins=10, labels=False)
    full_df['income_bin'] = pd.cut(full_df['annual_income'], bins=10, labels=False)
    full_df['interest_rate_bin'] = pd.cut(full_df['interest_rate'], bins=10, labels=False)
    
    # === 7. Risk Indicators ===
    # High DTI flag
    full_df['high_dti'] = (full_df['debt_to_income_ratio'] > 0.4).astype(int)
    
    # Low credit score flag  
    full_df['low_credit'] = (full_df['credit_score'] < 600).astype(int)
    
    # High interest rate flag
    full_df['high_interest'] = (full_df['interest_rate'] > 15).astype(int)
    
    # Combined risk score
    full_df['risk_flags'] = full_df['high_dti'] + full_df['low_credit'] + full_df['high_interest']
    
    # === Split back ===
    drop_cols = ['id', 'is_train', target_col, 'grade_letter'] + cat_cols + ['grade_subgrade']
    
    train_proc = full_df[full_df['is_train'] == 1].copy()
    test_proc = full_df[full_df['is_train'] == 0].copy()
    
    # Target Encoding (with CV to prevent leakage)
    print("Applying Target Encoding...")
    for col in ['grade_subgrade', 'loan_purpose', 'employment_status', 'education_level']:
        te_train, te_test = target_encode_cv(
            train_proc[['is_train', target_col, col]].assign(**{target_col: y}),
            test_proc[['is_train', col]],
            col, target_col
        )
        train_proc[f'{col}_te'] = te_train
        test_proc[f'{col}_te'] = te_test
    
    # Final feature selection
    X = train_proc.drop(columns=drop_cols)
    X_test = test_proc.drop(columns=drop_cols)
    
    print(f"Feature count: {X.shape[1]}")
    
    return X, y, X_test


def train_xgb_model(X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame, 
                    n_folds: int = 10) -> Tuple[np.ndarray, np.ndarray, float]:
    """Train XGBoost with CV and return OOF and test predictions."""
    print("\n=== Training XGBoost ===")
    
    params = {
        'n_estimators': 5000,
        'learning_rate': 0.01,
        'max_depth': 7,
        'min_child_weight': 3,
        'subsample': 0.75,
        'colsample_bytree': 0.6,
        'colsample_bylevel': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'objective': 'binary:logistic',
        'n_jobs': -1,
        'tree_method': 'hist',
        'random_state': RANDOM_STATE,
        'early_stopping_rounds': 200,
        'eval_metric': 'auc'
    }
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]
        
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
        test_preds += model.predict_proba(X_test)[:, 1] / n_folds
        
        score = roc_auc_score(y_val, oof_preds[val_idx])
        print(f"  Fold {fold+1}/{n_folds}: AUC = {score:.5f}")
    
    overall_score = roc_auc_score(y, oof_preds)
    print(f"  XGB OOF Score: {overall_score:.5f}")
    
    return oof_preds, test_preds, overall_score


def train_lgb_model(X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame,
                    n_folds: int = 10) -> Tuple[np.ndarray, np.ndarray, float]:
    """Train LightGBM with CV and return OOF and test predictions."""
    print("\n=== Training LightGBM ===")
    
    params = {
        'n_estimators': 5000,
        'learning_rate': 0.01,
        'num_leaves': 63,
        'max_depth': -1,
        'min_child_samples': 20,
        'subsample': 0.75,
        'colsample_bytree': 0.6,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'objective': 'binary',
        'metric': 'auc',
        'n_jobs': -1,
        'random_state': RANDOM_STATE,
        'verbose': -1
    }
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]
        
        model = lgb.LGBMClassifier(**params)
        callbacks = [lgb.early_stopping(stopping_rounds=200, verbose=False)]
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], 
                  eval_metric='auc', callbacks=callbacks)
        
        oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
        test_preds += model.predict_proba(X_test)[:, 1] / n_folds
        
        score = roc_auc_score(y_val, oof_preds[val_idx])
        print(f"  Fold {fold+1}/{n_folds}: AUC = {score:.5f}")
    
    overall_score = roc_auc_score(y, oof_preds)
    print(f"  LGB OOF Score: {overall_score:.5f}")
    
    return oof_preds, test_preds, overall_score


def train_cat_model(X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame,
                    n_folds: int = 10) -> Tuple[np.ndarray, np.ndarray, float]:
    """Train CatBoost with CV and return OOF and test predictions."""
    print("\n=== Training CatBoost ===")
    
    params = {
        'iterations': 5000,
        'learning_rate': 0.01,
        'depth': 7,
        'l2_leaf_reg': 3,
        'min_data_in_leaf': 20,
        'rsm': 0.6,
        'subsample': 0.75,
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'verbose': False,
        'random_seed': RANDOM_STATE,
        'allow_writing_files': False
    }
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]
        
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train, eval_set=(X_val, y_val), 
                  early_stopping_rounds=200)
        
        oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
        test_preds += model.predict_proba(X_test)[:, 1] / n_folds
        
        score = roc_auc_score(y_val, oof_preds[val_idx])
        print(f"  Fold {fold+1}/{n_folds}: AUC = {score:.5f}")
    
    overall_score = roc_auc_score(y, oof_preds)
    print(f"  CAT OOF Score: {overall_score:.5f}")
    
    return oof_preds, test_preds, overall_score


def find_optimal_weights(oof_list: List[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Find optimal ensemble weights using grid search."""
    print("\n=== Finding Optimal Weights ===")
    
    best_score = 0
    best_weights = None
    
    # Grid search over weights
    for w1 in np.arange(0.1, 0.8, 0.05):
        for w2 in np.arange(0.1, 0.8, 0.05):
            w3 = 1 - w1 - w2
            if w3 < 0.05 or w3 > 0.8:
                continue
                
            weights = np.array([w1, w2, w3])
            blended = sum(w * oof for w, oof in zip(weights, oof_list))
            score = roc_auc_score(y, blended)
            
            if score > best_score:
                best_score = score
                best_weights = weights
    
    print(f"  Best weights: XGB={best_weights[0]:.3f}, LGB={best_weights[1]:.3f}, CAT={best_weights[2]:.3f}")
    print(f"  Best blended score: {best_score:.5f}")
    
    return best_weights


def train_original_model(original: pd.DataFrame) -> Tuple[lgb.LGBMClassifier, List[str]]:
    """Train a model on original data for residual boosting."""
    print("\n=== Training on Original Dataset ===")
    
    # Features available in both original and competition data
    common_features = ['annual_income', 'debt_to_income_ratio', 'credit_score', 
                       'loan_amount', 'interest_rate', 'gender', 'marital_status',
                       'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']
    
    y_orig = original['loan_paid_back'].values
    
    # Feature engineering for original data
    df = original.copy()
    
    # Grade encoding
    grade_map = create_grade_mapping()
    df['grade_enc'] = df['grade_subgrade'].map(grade_map)
    
    # Categorical encoding
    cat_cols = ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose']
    for col in cat_cols:
        le = LabelEncoder()
        df[f'{col}_le'] = le.fit_transform(df[col].astype(str))
    
    # Basic features
    eps = 1e-6
    df['loan_to_income'] = df['loan_amount'] / (df['annual_income'] + eps)
    df['monthly_income'] = df['annual_income'] / 12
    df['credit_score_to_loan'] = df['credit_score'] / (df['loan_amount'] + eps)
    
    # Select features
    feature_cols = ['annual_income', 'debt_to_income_ratio', 'credit_score',
                    'loan_amount', 'interest_rate', 'grade_enc',
                    'loan_to_income', 'monthly_income', 'credit_score_to_loan'] + \
                   [f'{col}_le' for col in cat_cols]
    
    X_orig = df[feature_cols]
    
    # Train LightGBM on original data
    model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary',
        metric='auc',
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=-1
    )
    
    model.fit(X_orig, y_orig)
    
    score = roc_auc_score(y_orig, model.predict_proba(X_orig)[:, 1])
    print(f"  Original data model score: {score:.5f}")
    
    return model, feature_cols


def predict_with_original_model(model, feature_cols: List[str], 
                                 train: pd.DataFrame, test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Use original model to predict on competition data."""
    print("  Predicting with original model...")
    
    def prepare_features(df):
        df = df.copy()
        grade_map = create_grade_mapping()
        df['grade_enc'] = df['grade_subgrade'].map(grade_map)
        
        cat_cols = ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose']
        for col in cat_cols:
            le = LabelEncoder()
            # Handle unknown categories gracefully or use simple transform
            # For simplicity, we assume categories overlap significantly
            # Ideally we'd fit the encoder on combined data, but here we just reuse the transform
            # Since we fitted separate encoders in training, we need to be careful.
            # A safer way is to refit on current data for the transform, assuming string match.
            df[f'{col}_le'] = le.fit_transform(df[col].astype(str))
        
        eps = 1e-6
        df['loan_to_income'] = df['loan_amount'] / (df['annual_income'] + eps)
        df['monthly_income'] = df['annual_income'] / 12
        df['credit_score_to_loan'] = df['credit_score'] / (df['loan_amount'] + eps)
        
        return df[feature_cols]
    
    X_train = prepare_features(train)
    X_test = prepare_features(test)
    
    train_preds = model.predict_proba(X_train)[:, 1]
    test_preds = model.predict_proba(X_test)[:, 1]
    
    return train_preds, test_preds


def add_residual_features(X: pd.DataFrame, X_test: pd.DataFrame,
                          orig_preds_train: np.ndarray, orig_preds_test: np.ndarray,
                          y: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Add residual features from original model predictions."""
    print("\n=== Adding Residual Features ===")
    
    X = X.copy()
    X_test = X_test.copy()
    
    # Add original model predictions as feature
    X['orig_pred'] = orig_preds_train
    X_test['orig_pred'] = orig_preds_test
    
    # Residuals (actual - predicted) - for boosting
    X['residual'] = y - orig_preds_train
    X_test['residual'] = 0  # We don't know true labels for test, set to 0
    
    # Prediction confidence
    X['pred_confidence'] = np.abs(orig_preds_train - 0.5)
    X_test['pred_confidence'] = np.abs(orig_preds_test - 0.5)
    
    print(f"  Added 3 new features from original model")
    
    return X, X_test


def main():
    print("="*60)
    print("ULTIMATE LOAN PAYBACK PREDICTION")
    print("="*60)
    
    # Load all data
    train, test, original, submission = load_all_data()
    
    # Store test IDs
    test_ids = test['id'].values
    
    # === Step 1: Train on Original Data (for residual boosting) ===
    orig_model, orig_features = train_original_model(original)
    
    # Get predictions from original model
    orig_preds_train, orig_preds_test = predict_with_original_model(
        orig_model, orig_features, train, test
    )
    
    # === Step 2: Feature Engineering ===
    X, y, X_test = advanced_feature_engineering(train, test)
    
    # === Step 3: Add Residual Features ===
    X, X_test = add_residual_features(X, X_test, orig_preds_train, orig_preds_test, y)
    
    print(f"\nFinal feature count: {X.shape[1]}")
    print(f"Features: {list(X.columns)[:20]}... (truncated)")
    
    # === Step 4: Train Models ===
    oof_xgb, pred_xgb, score_xgb = train_xgb_model(X, y, X_test, N_FOLDS)
    gc.collect()
    
    oof_lgb, pred_lgb, score_lgb = train_lgb_model(X, y, X_test, N_FOLDS)
    gc.collect()
    
    oof_cat, pred_cat, score_cat = train_cat_model(X, y, X_test, N_FOLDS)
    gc.collect()
    
    # === Step 5: Find Optimal Weights ===
    oof_list = [oof_xgb, oof_lgb, oof_cat]
    pred_list = [pred_xgb, pred_lgb, pred_cat]
    
    weights = find_optimal_weights(oof_list, y)
    
    # === Step 6: Create Final Blended Predictions ===
    print("\n=== Creating Final Submission ===")
    
    final_pred = sum(w * p for w, p in zip(weights, pred_list))
    final_oof = sum(w * o for w, o in zip(weights, oof_list))
    
    final_score = roc_auc_score(y, final_oof)
    print(f"Final Blended OOF Score: {final_score:.5f}")
    
    # === Step 7: Save Submission ===
    submission['loan_paid_back'] = final_pred
    
    output_dir = 'CC'
    os.makedirs(output_dir, exist_ok=True)
    submission_path = f'{output_dir}/submission_ultimate_payback.csv'
    submission.to_csv(submission_path, index=False)
    print(f"\nSubmission saved to {submission_path}")
    
    # Also save individual model predictions for later blending
    pd.DataFrame({
        'id': test_ids,
        'xgb': pred_xgb,
        'lgb': pred_lgb,
        'cat': pred_cat,
        'blend': final_pred
    }).to_csv(f'{output_dir}/model_predictions_ultimate.csv', index=False)
    
    print("\n" + "="*60)
    print(f"FINAL OOF SCORE: {final_score:.5f}")
    print("="*60)
    
    return final_score


if __name__ == "__main__":
    main()

