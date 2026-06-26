import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings
import os

warnings.filterwarnings('ignore')

# --- Configuration ---
TRAIN_PATH = 'Loan/train.csv'
TEST_PATH = 'Loan/test.csv'
SUBMISSION_PATH = 'Loan/sample_submission.csv'
OUTPUT_PATH = 'Loan/submission.csv'

# XGBoost Hyperparameters (Reasonable Defaults for Baseline)
XGB_PARAMS = {
    'n_estimators': 2000,
    'learning_rate': 0.05,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'n_jobs': -1,
    'random_state': 42,
    'tree_method': 'hist',  # Faster training
    'early_stopping_rounds': 100,
    # 'scale_pos_weight': 1 # Can adjust if needed, but AUC handles imbalance well
}

def load_data():
    print("Loading data...")
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    submission = pd.read_csv(SUBMISSION_PATH)
    return train, test, submission

def preprocess_and_engineer(df_train, df_test):
    print("Preprocessing and Feature Engineering...")
    
    # Combine for consistent encoding
    df_train['is_train'] = 1
    df_test['is_train'] = 0
    df_test['loan_paid_back'] = np.nan # Placeholder
    
    full_df = pd.concat([df_train, df_test], axis=0).reset_index(drop=True)
    
    # --- Feature Engineering ---
    
    # 1. Ratios and Interactions
    # Add small epsilon to avoid division by zero
    full_df['loan_to_income'] = full_df['loan_amount'] / (full_df['annual_income'] + 1)
    
    # DTI is usually monthly debt / monthly gross income. 
    # So monthly_debt ~ (annual_income / 12) * (debt_to_income_ratio / 100 or 1 depending on scale)
    # Checking scale of DTI: usually it's percentage, e.g. 20.5
    # Let's assume it's raw value.
    full_df['monthly_income'] = full_df['annual_income'] / 12
    # If DTI is > 1 it might be percentage, but let's just multiply for relative rank
    full_df['monthly_debt_proxy'] = full_df['monthly_income'] * full_df['debt_to_income_ratio']
    
    full_df['disposable_income_proxy'] = full_df['monthly_income'] - full_df['monthly_debt_proxy']
    
    full_df['interest_amount'] = full_df['loan_amount'] * (full_df['interest_rate'] / 100)
    full_df['total_payment_proxy'] = full_df['loan_amount'] + full_df['interest_amount']
    
    # --- Encoding ---
    
    # Grade Subgrade Mapping (Ordinal)
    grades = sorted(full_df['grade_subgrade'].unique())
    grade_map = {g: i for i, g in enumerate(grades)}
    full_df['grade_subgrade_enc'] = full_df['grade_subgrade'].map(grade_map)
    
    # Categorical Columns
    cat_cols = ['gender', 'marital_status', 'education_level', 
                'employment_status', 'loan_purpose']
    
    for col in cat_cols:
        le = LabelEncoder()
        full_df[col] = full_df[col].fillna('Unknown')
        full_df[f'{col}_enc'] = le.fit_transform(full_df[col].astype(str))
        
    # Drop original categorical columns and IDs
    drop_cols = cat_cols + ['grade_subgrade', 'id', 'is_train']
    
    # Split back
    train_proc = full_df[full_df['is_train'] == 1].copy()
    test_proc = full_df[full_df['is_train'] == 0].copy()
    
    # Drop target from test (it's NaN) and drop helper cols
    X = train_proc.drop(columns=drop_cols + ['loan_paid_back'])
    y = train_proc['loan_paid_back']
    X_test = test_proc.drop(columns=drop_cols + ['loan_paid_back'])
    
    return X, y, X_test

def train_model(X, y, X_test):
    print("Starting Training with 5-Fold CV...")
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        
        model = xgb.XGBClassifier(**XGB_PARAMS)
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        # Predict probability
        val_pred = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_pred
        
        score = roc_auc_score(y_val, val_pred)
        scores.append(score)
        print(f"Fold {fold+1} AUC: {score:.5f}")
        
        # Test predictions
        test_preds += model.predict_proba(X_test)[:, 1] / 5
        
    print(f"\nAverage AUC: {np.mean(scores):.5f}")
    print(f"OOF AUC: {roc_auc_score(y, oof_preds):.5f}")
    
    return test_preds

def main():
    train, test, submission = load_data()
    X, y, X_test = preprocess_and_engineer(train, test)
    
    print(f"Features used ({len(X.columns)}): {list(X.columns)}")
    
    preds = train_model(X, y, X_test)
    
    submission['loan_paid_back'] = preds
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSubmission saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()

