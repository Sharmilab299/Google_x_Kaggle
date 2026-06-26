"""
Claude Code - ADVANCED FEATURES V2
Extreme feature engineering for maximum performance
Target: +0.002-0.003 improvement

Strategy:
- 100+ engineered features
- Deep interactions
- Domain-specific calculations
- Statistical aggregations
- Polynomial expansions

Time: ~2 hours
"""

import pandas as pd
import numpy as np
import warnings
import sys
from pathlib import Path
from itertools import combinations

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

class Unbuffered:
    def __init__(self, stream):
        self.stream = stream
    def write(self, data):
        self.stream.write(data)
        self.stream.flush()
    def __getattr__(self, attr):
        return getattr(self.stream, attr)

sys.stdout = Unbuffered(sys.stdout)

BASE_PATH = Path('.')
OUTPUT_DIR = BASE_PATH / 'CC'

N_FOLDS = 5
RANDOM_STATE = 42

print("="*80)
print("CLAUDE CODE - ADVANCED FEATURES V2 (100+ Features)")
print("="*80)

def create_extreme_features(train, test, original):
    """Create 100+ advanced features"""

    print("\n[1/3] Creating extreme feature set...")

    # Synthetic features
    orig = original.copy()
    for col in ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose']:
        le = LabelEncoder()
        orig[col] = le.fit_transform(orig[col].astype(str))

    combined = pd.concat([train, test], axis=0).reset_index(drop=True)

    for col in ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose']:
        le = LabelEncoder()
        combined[f'{col}_enc'] = le.fit_transform(combined[col].astype(str))

    # All synthetic features
    common_cols = ['annual_income', 'credit_score', 'debt_to_income_ratio', 'interest_rate', 'loan_amount']
    synth_features = {}

    for feat in ['age', 'monthly_income', 'loan_term', 'installment', 'num_of_open_accounts',
                 'total_credit_limit', 'current_balance', 'delinquency_history', 'public_records',
                 'num_of_delinquencies']:
        if feat in orig.columns:
            model = lgb.LGBMRegressor(n_estimators=100, random_state=RANDOM_STATE, verbose=-1)
            X_orig = orig[common_cols + ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose']]
            model.fit(X_orig, orig[feat])

            X_comp = combined[common_cols].copy()
            for c in ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose']:
                X_comp[c] = combined[f'{c}_enc']

            synth_features[f'synth_{feat}'] = model.predict(X_comp)

    train['is_train'] = 1
    test['is_train'] = 0
    df = pd.concat([train, test], axis=0).reset_index(drop=True)

    for feat_name, feat_vals in synth_features.items():
        df[feat_name] = feat_vals

    print(f"  Added {len(synth_features)} synthetic features")

    # === BASIC FEATURES ===
    df['loan_to_income'] = df['loan_amount'] / (df['annual_income'] + 1)
    df['monthly_income'] = df['annual_income'] / 12
    df['monthly_debt'] = df['monthly_income'] * df['debt_to_income_ratio']
    df['disposable_income'] = df['monthly_income'] - df['monthly_debt']
    df['total_interest'] = df['loan_amount'] * (df['interest_rate'] / 100)
    df['total_cost'] = df['loan_amount'] + df['total_interest']
    df['payment_to_income'] = df['total_cost'] / (df['annual_income'] + 1)

    # === ADVANCED RATIOS ===
    df['credit_per_dollar'] = df['credit_score'] / (df['loan_amount'] + 1)
    df['income_per_credit_point'] = df['annual_income'] / (df['credit_score'] + 1)
    df['dti_times_interest'] = df['debt_to_income_ratio'] * df['interest_rate']
    df['loan_to_credit'] = df['loan_amount'] / (df['credit_score'] + 1)
    df['income_to_credit'] = df['annual_income'] / (df['credit_score'] + 1)
    df['payment_burden'] = df['total_cost'] / (df['disposable_income'] + 1)
    df['effective_rate'] = df['interest_rate'] / (df['credit_score'] / 100 + 1)

    # === RISK METRICS ===
    df['risk_score_v1'] = df['debt_to_income_ratio'] * df['interest_rate'] / (df['credit_score'] + 1)
    df['risk_score_v2'] = (df['loan_amount'] / df['annual_income']) * df['interest_rate']
    df['risk_score_v3'] = df['debt_to_income_ratio'] / (df['credit_score'] / 850)
    df['default_probability'] = (df['debt_to_income_ratio'] + (df['interest_rate'] / 20)) / 2
    df['creditworthiness'] = df['credit_score'] / (df['debt_to_income_ratio'] + 0.01)

    # === POLYNOMIAL FEATURES ===
    for col in ['credit_score', 'debt_to_income_ratio', 'interest_rate', 'annual_income', 'loan_amount']:
        df[f'{col}_squared'] = df[col] ** 2
        df[f'{col}_cubed'] = df[col] ** 3
        df[f'{col}_sqrt'] = np.sqrt(df[col])
        df[f'{col}_log'] = np.log1p(df[col])
        df[f'{col}_inv'] = 1 / (df[col] + 1)

    # === INTERACTIONS (2-way) ===
    key_features = ['credit_score', 'debt_to_income_ratio', 'interest_rate', 'annual_income', 'loan_amount']
    for feat1, feat2 in combinations(key_features, 2):
        df[f'{feat1}_x_{feat2}'] = df[feat1] * df[feat2]
        df[f'{feat1}_div_{feat2}'] = df[feat1] / (df[feat2] + 1)

    # === SYNTHETIC INTERACTIONS ===
    if 'synth_age' in df.columns:
        df['age_income'] = df['synth_age'] / (df['annual_income'] / 10000 + 1)
        df['age_credit'] = df['synth_age'] * df['credit_score'] / 1000
        df['age_dti'] = df['synth_age'] * df['debt_to_income_ratio']
        df['age_loan'] = df['synth_age'] * df['loan_amount'] / 10000
        df['age_squared'] = df['synth_age'] ** 2
        df['age_cubed'] = df['synth_age'] ** 3

    if 'synth_total_credit_limit' in df.columns:
        df['credit_utilization'] = df['loan_amount'] / (df['synth_total_credit_limit'] + 1)
        df['available_credit'] = df['synth_total_credit_limit'] - df['loan_amount']
        df['credit_limit_ratio'] = df['synth_total_credit_limit'] / (df['annual_income'] + 1)

    if 'synth_num_of_open_accounts' in df.columns:
        df['accounts_per_credit'] = df['synth_num_of_open_accounts'] / (df['credit_score'] + 1)
        df['loan_per_account'] = df['loan_amount'] / (df['synth_num_of_open_accounts'] + 1)

    if 'synth_current_balance' in df.columns:
        df['balance_to_income'] = df['synth_current_balance'] / (df['annual_income'] + 1)
        df['balance_to_limit'] = df['synth_current_balance'] / (df['synth_total_credit_limit'] + 1) if 'synth_total_credit_limit' in df.columns else 0

    if 'synth_num_of_delinquencies' in df.columns and 'synth_delinquency_history' in df.columns:
        df['delinquency_risk'] = (df['synth_delinquency_history'] + df['synth_num_of_delinquencies'])
        df['clean_record'] = ((df['synth_delinquency_history'] == 0) & (df['synth_num_of_delinquencies'] == 0)).astype(int)

    if 'synth_installment' in df.columns:
        df['installment_to_income'] = df['synth_installment'] / (df['monthly_income'] + 1)
        df['installment_burden'] = df['synth_installment'] / (df['disposable_income'] + 1)

    if 'synth_loan_term' in df.columns:
        df['total_payment'] = df['synth_installment'] * df['synth_loan_term'] if 'synth_installment' in df.columns else 0
        df['term_squared'] = df['synth_loan_term'] ** 2

    # === BINNING ===
    df['credit_bin_fine'] = pd.cut(df['credit_score'], bins=10, labels=False).fillna(0).astype(int)
    df['dti_bin_fine'] = pd.cut(df['debt_to_income_ratio'], bins=10, labels=False).fillna(0).astype(int)
    df['income_bin_fine'] = pd.qcut(df['annual_income'], q=10, labels=False, duplicates='drop').fillna(0).astype(int)
    df['interest_bin_fine'] = pd.cut(df['interest_rate'], bins=10, labels=False).fillna(0).astype(int)
    df['loan_bin_fine'] = pd.qcut(df['loan_amount'], q=10, labels=False, duplicates='drop').fillna(0).astype(int)

    # === CATEGORICAL ENCODING ===
    cat_cols = ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']

    for col in cat_cols:
        le = LabelEncoder()
        df[f'{col}_le'] = le.fit_transform(df[col].astype(str))
        freq = df[col].value_counts(normalize=True)
        df[f'{col}_freq'] = df[col].map(freq)

    # === TARGET ENCODING ===
    train_df = df[df['is_train'] == 1].copy()
    if 'loan_paid_back' in train.columns:
        train_df['target'] = train['loan_paid_back'].values

        for col in ['grade_subgrade', 'loan_purpose', 'employment_status', 'education_level', 'marital_status']:
            means = train_df.groupby(col)['target'].agg(['mean', 'count'])
            smooth = 10
            smoothed = (means['count'] * means['mean'] + smooth * train_df['target'].mean()) / (means['count'] + smooth)
            df[f'{col}_target'] = df[col].map(smoothed).fillna(train_df['target'].mean())

    # === STATISTICAL AGGREGATIONS ===
    for cat in ['grade_subgrade', 'loan_purpose', 'employment_status']:
        for num in ['credit_score', 'debt_to_income_ratio', 'annual_income', 'interest_rate', 'loan_amount']:
            agg = train_df.groupby(cat)[num].agg(['mean', 'std', 'median', 'min', 'max'])
            for stat in ['mean', 'std', 'median', 'min', 'max']:
                df[f'{cat}_{num}_{stat}'] = df[cat].map(agg[stat]).fillna(agg[stat].mean())

    # Split
    train_out = df[df['is_train'] == 1].copy()
    test_out = df[df['is_train'] == 0].copy()

    drop_cols = ['is_train', 'id'] + cat_cols

    X_train = train_out.drop(columns=[c for c in drop_cols if c in train_out.columns])
    if 'loan_paid_back' in X_train.columns:
        y_train = X_train['loan_paid_back']
        X_train = X_train.drop(columns=['loan_paid_back'])

    X_test = test_out.drop(columns=[c for c in drop_cols + ['loan_paid_back'] if c in test_out.columns])

    # Clean
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    for col in X_train.columns:
        if X_train[col].isnull().any():
            med = X_train[col].median()
            X_train[col].fillna(med, inplace=True)
            X_test[col].fillna(med, inplace=True)

    print(f"  Total features created: {len(X_train.columns)}")

    return X_train, y_train, X_test

def train_advanced_models(X, y, X_test):
    """Train with advanced features"""

    print("\n[2/3] Training with advanced features...")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))

    test_lgb = np.zeros(len(X_test))
    test_xgb = np.zeros(len(X_test))
    test_cat = np.zeros(len(X_test))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n  Fold {fold+1}/{N_FOLDS}")

        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # LightGBM
        lgb_model = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.01, num_leaves=40,
            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE+fold,
            verbose=-1, n_jobs=-1
        )
        lgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                     callbacks=[lgb.early_stopping(150, verbose=False)])
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]
        test_lgb += lgb_model.predict_proba(X_test)[:, 1] / N_FOLDS

        # XGBoost
        xgb_model = xgb.XGBClassifier(
            n_estimators=2000, learning_rate=0.01, max_depth=7,
            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE+fold,
            n_jobs=-1, tree_method='hist'
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]
        test_xgb += xgb_model.predict_proba(X_test)[:, 1] / N_FOLDS

        # CatBoost
        cat_model = CatBoostClassifier(
            iterations=2000, learning_rate=0.01, depth=7,
            random_seed=RANDOM_STATE+fold, verbose=False, allow_writing_files=False
        )
        cat_model.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=150)
        oof_cat[val_idx] = cat_model.predict_proba(X_val)[:, 1]
        test_cat += cat_model.predict_proba(X_test)[:, 1] / N_FOLDS

        lgb_score = roc_auc_score(y_val, oof_lgb[val_idx])
        xgb_score = roc_auc_score(y_val, oof_xgb[val_idx])
        cat_score = roc_auc_score(y_val, oof_cat[val_idx])

        print(f"    LGB: {lgb_score:.5f} | XGB: {xgb_score:.5f} | CAT: {cat_score:.5f}")

    score_lgb = roc_auc_score(y, oof_lgb)
    score_xgb = roc_auc_score(y, oof_xgb)
    score_cat = roc_auc_score(y, oof_cat)

    print(f"\n  Overall OOF Scores:")
    print(f"    LGB: {score_lgb:.5f}")
    print(f"    XGB: {score_xgb:.5f}")
    print(f"    CAT: {score_cat:.5f}")

    # Ensemble
    weights = np.array([score_lgb, score_xgb, score_cat])
    weights = weights / weights.sum()

    final_test = test_lgb * weights[0] + test_xgb * weights[1] + test_cat * weights[2]
    final_oof = oof_lgb * weights[0] + oof_xgb * weights[1] + oof_cat * weights[2]
    final_score = roc_auc_score(y, final_oof)

    print(f"\n  Ensemble OOF: {final_score:.5f}")

    return final_test, final_score

def main():
    print("\nLoading data...")
    train = pd.read_csv(BASE_PATH / 'Loan/train.csv')
    test = pd.read_csv(BASE_PATH / 'Loan/test.csv')
    original = pd.read_csv(BASE_PATH / 'loan_dataset_20000.csv')
    submission = pd.read_csv(BASE_PATH / 'Loan/sample_submission.csv')

    X_train, y_train, X_test = create_extreme_features(train, test, original)
    final_pred, final_score = train_advanced_models(X_train, y_train, X_test)

    print("\n[3/3] Generating submission...")
    submission['loan_paid_back'] = final_pred
    submission.to_csv(OUTPUT_DIR / 'CC_submission_advanced.csv', index=False)

    print("\n" + "="*80)
    print("ADVANCED FEATURES COMPLETE!")
    print("="*80)
    print(f"Final Score: {final_score:.5f}")
    print(f"Submission: {OUTPUT_DIR / 'CC_submission_advanced.csv'}")
    print("="*80)

if __name__ == "__main__":
    main()
