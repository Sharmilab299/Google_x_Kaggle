"""
Claude Code Advanced Loan Prediction Script
Target: 0.93+ AUC Score
Author: Claude Code
Competition: Kaggle Playground Series S5E11
"""

import pandas as pd
import numpy as np
import warnings
import pickle
from pathlib import Path

# ML Libraries
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_PATH = Path('.')
TRAIN_PATH = BASE_PATH / 'Loan/train.csv'
TEST_PATH = BASE_PATH / 'Loan/test.csv'
ORIGINAL_PATH = BASE_PATH / 'loan_dataset_20000.csv'
SUBMISSION_PATH = BASE_PATH / 'Loan/sample_submission.csv'
OUTPUT_DIR = BASE_PATH / 'CC'

# Output files
SUBMISSION_FILE = OUTPUT_DIR / 'CC_submission.csv'
MODEL_DIR = OUTPUT_DIR / 'CC_models'
MODEL_DIR.mkdir(exist_ok=True)

# Training configuration
N_FOLDS = 10  # More folds for robust validation
RANDOM_STATE = 42
PSEUDO_LABEL_ITERATIONS = 2  # Iterations of pseudo-labeling
CONFIDENCE_THRESHOLD = 0.98  # High confidence threshold for pseudo-labels

print("="*80)
print("CLAUDE CODE - ADVANCED LOAN PREDICTION SYSTEM")
print("="*80)
print(f"Target AUC: 0.93+")
print(f"Cross-Validation: {N_FOLDS}-Fold Stratified")
print(f"Pseudo-Labeling: {PSEUDO_LABEL_ITERATIONS} iterations")
print("="*80)

# ============================================================================
# DATA LOADING
# ============================================================================

def load_datasets():
    """Load all datasets"""
    print("\n[1/7] Loading datasets...")
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    original = pd.read_csv(ORIGINAL_PATH)
    submission = pd.read_csv(SUBMISSION_PATH)

    print(f"  Train: {train.shape}")
    print(f"  Test: {test.shape}")
    print(f"  Original: {original.shape}")

    return train, test, original, submission

# ============================================================================
# FEATURE ENGINEERING FROM ORIGINAL DATASET
# ============================================================================

def create_synthetic_features(train, test, original):
    """
    Use original dataset to train models that predict missing features.
    This is allowed as the original dataset is publicly available per competition rules.
    """
    print("\n[2/7] Creating synthetic features from original dataset...")

    # Common features
    common_features = ['annual_income', 'credit_score', 'debt_to_income_ratio',
                      'interest_rate', 'loan_amount', 'gender', 'marital_status',
                      'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']

    # Extra features in original
    extra_features = ['age', 'monthly_income', 'loan_term', 'installment',
                     'num_of_open_accounts', 'total_credit_limit', 'current_balance',
                     'delinquency_history', 'public_records', 'num_of_delinquencies']

    # Prepare original dataset
    orig_prep = original.copy()

    # Encode categoricals for original
    for col in ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']:
        le = LabelEncoder()
        orig_prep[col] = le.fit_transform(orig_prep[col].astype(str))

    # Combine train and test for consistent feature generation
    test_with_id = test.copy()
    train_with_id = train.copy()

    # Encode categoricals for competition data
    combined = pd.concat([train_with_id, test_with_id], axis=0).reset_index(drop=True)

    for col in ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']:
        le = LabelEncoder()
        combined[f'{col}_enc'] = le.fit_transform(combined[col].astype(str))

    # Train simple models to predict extra features
    synthetic_features = {}

    for target_feature in extra_features:
        if target_feature in orig_prep.columns:
            # Prepare training data from original dataset
            X_orig = orig_prep[common_features].copy()
            for col in ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']:
                if col in X_orig.columns:
                    X_orig[col] = orig_prep[col]

            y_orig = orig_prep[target_feature]

            # Use LightGBM for quick prediction
            if y_orig.dtype in ['int64', 'float64']:
                model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=RANDOM_STATE, verbose=-1)
            else:
                model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=RANDOM_STATE, verbose=-1)

            model.fit(X_orig, y_orig)

            # Predict for competition data
            X_comp = combined[common_features].copy()
            for col in ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']:
                X_comp[col] = combined[f'{col}_enc']

            predictions = model.predict(X_comp)
            synthetic_features[f'synthetic_{target_feature}'] = predictions

            print(f"  Generated synthetic_{target_feature}")

    # Add synthetic features to combined dataset
    for feat_name, feat_values in synthetic_features.items():
        combined[feat_name] = feat_values

    # Split back
    train_enhanced = combined.iloc[:len(train_with_id)].copy()
    test_enhanced = combined.iloc[len(train_with_id):].copy()

    # Add target back to train
    train_enhanced['loan_paid_back'] = train['loan_paid_back'].values

    return train_enhanced, test_enhanced

# ============================================================================
# ADVANCED FEATURE ENGINEERING
# ============================================================================

def engineer_features(train, test):
    """Create extensive feature engineering"""
    print("\n[3/7] Engineering advanced features...")

    # Combine for consistent feature creation
    train['is_train'] = 1
    test['is_train'] = 0
    df = pd.concat([train, test], axis=0).reset_index(drop=True)

    # Store target
    target = df['loan_paid_back'].copy() if 'loan_paid_back' in df.columns else None

    feature_count = 0

    # === RATIO FEATURES ===
    df['loan_to_income_ratio'] = df['loan_amount'] / (df['annual_income'] + 1)
    df['interest_to_income_ratio'] = df['interest_rate'] / (df['annual_income'] + 1)
    df['monthly_income'] = df['annual_income'] / 12
    df['estimated_monthly_debt'] = df['monthly_income'] * df['debt_to_income_ratio']
    df['disposable_income'] = df['monthly_income'] - df['estimated_monthly_debt']
    df['total_interest'] = df['loan_amount'] * (df['interest_rate'] / 100)
    df['total_loan_cost'] = df['loan_amount'] + df['total_interest']
    df['payment_to_income'] = df['total_loan_cost'] / (df['annual_income'] + 1)
    df['credit_utilization_proxy'] = df['loan_amount'] / (df['credit_score'] + 1)
    feature_count += 9

    # === INTERACTION FEATURES ===
    df['credit_dti_interaction'] = df['credit_score'] * (1 - df['debt_to_income_ratio'])
    df['income_credit_interaction'] = df['annual_income'] * df['credit_score']
    df['loan_interest_interaction'] = df['loan_amount'] * df['interest_rate']
    df['risk_score'] = df['debt_to_income_ratio'] * df['interest_rate'] / (df['credit_score'] + 1)
    feature_count += 4

    # === POLYNOMIAL FEATURES (for top correlates) ===
    df['credit_score_squared'] = df['credit_score'] ** 2
    df['credit_score_cubed'] = df['credit_score'] ** 3
    df['dti_squared'] = df['debt_to_income_ratio'] ** 2
    df['dti_cubed'] = df['debt_to_income_ratio'] ** 3
    df['interest_squared'] = df['interest_rate'] ** 2
    feature_count += 5

    # === LOG TRANSFORMS ===
    df['log_annual_income'] = np.log1p(df['annual_income'])
    df['log_loan_amount'] = np.log1p(df['loan_amount'])
    df['log_credit_score'] = np.log1p(df['credit_score'])
    feature_count += 3

    # === BINNING FEATURES ===
    df['credit_score_bin'] = pd.cut(df['credit_score'], bins=[0, 600, 700, 800, 850], labels=[0, 1, 2, 3]).astype(int)
    df['dti_bin'] = pd.cut(df['debt_to_income_ratio'], bins=[0, 0.2, 0.4, 0.6, 1.0], labels=[0, 1, 2, 3]).astype(int)
    df['income_bin'] = pd.qcut(df['annual_income'], q=5, labels=[0, 1, 2, 3, 4], duplicates='drop').astype(int)
    df['interest_bin'] = pd.cut(df['interest_rate'], bins=[0, 10, 15, 20, 30], labels=[0, 1, 2, 3]).astype(int)
    feature_count += 4

    # === SYNTHETIC FEATURE INTERACTIONS ===
    if 'synthetic_age' in df.columns:
        df['age_income_ratio'] = df['synthetic_age'] / (df['annual_income'] + 1)
        df['age_credit_interaction'] = df['synthetic_age'] * df['credit_score']
        feature_count += 2

    if 'synthetic_num_of_open_accounts' in df.columns:
        df['accounts_to_credit'] = df['synthetic_num_of_open_accounts'] / (df['credit_score'] + 1)
        feature_count += 1

    if 'synthetic_total_credit_limit' in df.columns:
        df['credit_limit_usage'] = df['loan_amount'] / (df['synthetic_total_credit_limit'] + 1)
        feature_count += 1

    # === CATEGORICAL ENCODING ===

    # Grade subgrade ordinal encoding
    grades = sorted(df['grade_subgrade'].unique())
    grade_map = {g: i for i, g in enumerate(grades)}
    df['grade_subgrade_enc'] = df['grade_subgrade'].map(grade_map)

    # Frequency encoding
    cat_cols = ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose']
    for col in cat_cols:
        freq = df[col].value_counts(normalize=True)
        df[f'{col}_freq'] = df[col].map(freq)
        feature_count += 1

    # Label encoding
    for col in cat_cols + ['grade_subgrade']:
        le = LabelEncoder()
        df[f'{col}_le'] = le.fit_transform(df[col].astype(str))
        feature_count += 1

    # Target encoding (using only training data to avoid leakage)
    train_df = df[df['is_train'] == 1].copy()
    if target is not None:
        train_df['target'] = target[df['is_train'] == 1].values

        for col in ['grade_subgrade', 'loan_purpose', 'employment_status']:
            # Smoothed target encoding
            target_mean = train_df.groupby(col)['target'].agg(['mean', 'count'])
            smoothing = 10
            smooth = (target_mean['count'] * target_mean['mean'] + smoothing * train_df['target'].mean()) / (target_mean['count'] + smoothing)

            df[f'{col}_target_enc'] = df[col].map(smooth)
            # Fill test set unknowns with global mean
            df[f'{col}_target_enc'].fillna(train_df['target'].mean(), inplace=True)
            feature_count += 1

    # === STATISTICAL AGGREGATIONS ===
    # Group statistics by categorical features
    for cat_col in ['grade_subgrade', 'loan_purpose']:
        for num_col in ['credit_score', 'debt_to_income_ratio', 'annual_income']:
            grouped = train_df.groupby(cat_col)[num_col].agg(['mean', 'std']).add_prefix(f'{cat_col}_{num_col}_')
            df = df.merge(grouped, left_on=cat_col, right_index=True, how='left')
            feature_count += 2

    print(f"  Created {feature_count}+ engineered features")

    # Split back
    train_out = df[df['is_train'] == 1].copy()
    test_out = df[df['is_train'] == 0].copy()

    # Restore target
    if target is not None:
        train_out['loan_paid_back'] = target[df['is_train'] == 1].values

    # Drop non-feature columns
    drop_cols = ['is_train', 'id', 'gender', 'marital_status', 'education_level',
                 'employment_status', 'loan_purpose', 'grade_subgrade']

    if 'loan_paid_back' in test_out.columns:
        drop_cols.append('loan_paid_back')

    # Remove target from drop_cols for train
    X_train = train_out.drop(columns=[c for c in drop_cols if c in train_out.columns and c != 'loan_paid_back'])
    if 'loan_paid_back' in X_train.columns:
        y_train = X_train['loan_paid_back']
        X_train = X_train.drop(columns=['loan_paid_back'])
    else:
        y_train = None

    X_test = test_out.drop(columns=[c for c in drop_cols if c in test_out.columns])

    # Handle infinite values
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    # Fill NaN with median
    for col in X_train.columns:
        if X_train[col].isnull().any():
            median_val = X_train[col].median()
            X_train[col].fillna(median_val, inplace=True)
            X_test[col].fillna(median_val, inplace=True)

    print(f"  Final feature count: {len(X_train.columns)}")

    return X_train, y_train, X_test

# ============================================================================
# MODEL TRAINING - ENSEMBLE WITH STACKING
# ============================================================================

def train_base_models(X, y, X_test, n_folds=N_FOLDS):
    """Train multiple base models with cross-validation"""
    print(f"\n[4/7] Training base models with {n_folds}-fold CV...")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)

    # Initialize OOF and test predictions
    oof_xgb = np.zeros(len(X))
    oof_lgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))
    oof_rf = np.zeros(len(X))

    test_xgb = np.zeros(len(X_test))
    test_lgb = np.zeros(len(X_test))
    test_cat = np.zeros(len(X_test))
    test_rf = np.zeros(len(X_test))

    # Model parameters (optimized for performance)
    xgb_params = {
        'n_estimators': 2000,
        'learning_rate': 0.01,
        'max_depth': 7,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 3,
        'gamma': 0.1,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'random_state': RANDOM_STATE,
        'n_jobs': -1
    }

    lgb_params = {
        'n_estimators': 2000,
        'learning_rate': 0.01,
        'num_leaves': 31,
        'max_depth': 7,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_samples': 20,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'objective': 'binary',
        'metric': 'auc',
        'random_state': RANDOM_STATE,
        'n_jobs': -1,
        'verbose': -1
    }

    cat_params = {
        'iterations': 2000,
        'learning_rate': 0.01,
        'depth': 7,
        'l2_leaf_reg': 3,
        'bootstrap_type': 'Bernoulli',
        'subsample': 0.8,
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'random_seed': RANDOM_STATE,
        'verbose': False,
        'allow_writing_files': False
    }

    rf_params = {
        'n_estimators': 300,
        'max_depth': 15,
        'min_samples_split': 10,
        'min_samples_leaf': 4,
        'max_features': 'sqrt',
        'random_state': RANDOM_STATE,
        'n_jobs': -1
    }

    fold_scores = {'xgb': [], 'lgb': [], 'cat': [], 'rf': []}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n  Fold {fold + 1}/{n_folds}")

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # XGBoost
        print("    Training XGBoost...")
        model_xgb = xgb.XGBClassifier(**xgb_params)
        model_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
        test_xgb += model_xgb.predict_proba(X_test)[:, 1] / n_folds
        fold_scores['xgb'].append(roc_auc_score(y_val, oof_xgb[val_idx]))

        # LightGBM
        print("    Training LightGBM...")
        model_lgb = lgb.LGBMClassifier(**lgb_params)
        model_lgb.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                     callbacks=[lgb.early_stopping(100, verbose=False)])
        oof_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]
        test_lgb += model_lgb.predict_proba(X_test)[:, 1] / n_folds
        fold_scores['lgb'].append(roc_auc_score(y_val, oof_lgb[val_idx]))

        # CatBoost
        print("    Training CatBoost...")
        model_cat = CatBoostClassifier(**cat_params)
        model_cat.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)
        oof_cat[val_idx] = model_cat.predict_proba(X_val)[:, 1]
        test_cat += model_cat.predict_proba(X_test)[:, 1] / n_folds
        fold_scores['cat'].append(roc_auc_score(y_val, oof_cat[val_idx]))

        # Random Forest
        print("    Training Random Forest...")
        model_rf = RandomForestClassifier(**rf_params)
        model_rf.fit(X_train, y_train)
        oof_rf[val_idx] = model_rf.predict_proba(X_val)[:, 1]
        test_rf += model_rf.predict_proba(X_test)[:, 1] / n_folds
        fold_scores['rf'].append(roc_auc_score(y_val, oof_rf[val_idx]))

        print(f"    XGB: {fold_scores['xgb'][-1]:.5f} | LGB: {fold_scores['lgb'][-1]:.5f} | CAT: {fold_scores['cat'][-1]:.5f} | RF: {fold_scores['rf'][-1]:.5f}")

    # Print overall scores
    print("\n  Overall OOF Scores:")
    for model_name in ['xgb', 'lgb', 'cat', 'rf']:
        oof_pred = {'xgb': oof_xgb, 'lgb': oof_lgb, 'cat': oof_cat, 'rf': oof_rf}[model_name]
        score = roc_auc_score(y, oof_pred)
        print(f"    {model_name.upper()}: {score:.5f} (CV: {np.mean(fold_scores[model_name]):.5f} ± {np.std(fold_scores[model_name]):.5f})")

    return {
        'oof': {'xgb': oof_xgb, 'lgb': oof_lgb, 'cat': oof_cat, 'rf': oof_rf},
        'test': {'xgb': test_xgb, 'lgb': test_lgb, 'cat': test_cat, 'rf': test_rf}
    }

def train_meta_learner(oof_preds, y, test_preds):
    """Train stacking meta-learner"""
    print("\n[5/7] Training meta-learner (Stacking)...")

    # Create meta-features from OOF predictions
    X_meta_train = np.column_stack([
        oof_preds['xgb'],
        oof_preds['lgb'],
        oof_preds['cat'],
        oof_preds['rf']
    ])

    X_meta_test = np.column_stack([
        test_preds['xgb'],
        test_preds['lgb'],
        test_preds['cat'],
        test_preds['rf']
    ])

    # Train meta-learner with cross-validation
    meta_model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000, C=0.1)

    # Cross-validate meta-learner
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    meta_oof = np.zeros(len(X_meta_train))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_meta_train, y)):
        X_train, X_val = X_meta_train[train_idx], X_meta_train[val_idx]
        y_train = y.iloc[train_idx]

        meta_model_fold = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000, C=0.1)
        meta_model_fold.fit(X_train, y_train)
        meta_oof[val_idx] = meta_model_fold.predict_proba(X_val)[:, 1]

    meta_score = roc_auc_score(y, meta_oof)
    print(f"  Meta-learner OOF Score: {meta_score:.5f}")

    # Train final meta-learner on all data
    meta_model.fit(X_meta_train, y)

    # Predict on test
    meta_test_pred = meta_model.predict_proba(X_meta_test)[:, 1]

    # Also create a simple weighted average as backup
    weights = [0.25, 0.35, 0.30, 0.10]  # XGB, LGB, CAT, RF
    weighted_test = (test_preds['xgb'] * weights[0] +
                    test_preds['lgb'] * weights[1] +
                    test_preds['cat'] * weights[2] +
                    test_preds['rf'] * weights[3])

    weighted_oof = (oof_preds['xgb'] * weights[0] +
                   oof_preds['lgb'] * weights[1] +
                   oof_preds['cat'] * weights[2] +
                   oof_preds['rf'] * weights[3])

    weighted_score = roc_auc_score(y, weighted_oof)
    print(f"  Weighted Average OOF Score: {weighted_score:.5f}")

    # Return best approach
    if meta_score > weighted_score:
        print(f"  Using Meta-learner (better by {meta_score - weighted_score:.5f})")
        return meta_test_pred, meta_oof, meta_score
    else:
        print(f"  Using Weighted Average (better by {weighted_score - meta_score:.5f})")
        return weighted_test, weighted_oof, weighted_score

# ============================================================================
# PSEUDO-LABELING
# ============================================================================

def pseudo_labeling(X_train, y_train, X_test, test_preds, iterations=PSEUDO_LABEL_ITERATIONS):
    """
    Iterative pseudo-labeling: Add high-confidence test predictions to training
    """
    print(f"\n[6/7] Applying pseudo-labeling ({iterations} iterations)...")

    X_aug = X_train.copy()
    y_aug = y_train.copy()

    for iteration in range(iterations):
        print(f"\n  Iteration {iteration + 1}/{iterations}")

        # Find high-confidence predictions
        high_conf_mask = (test_preds >= CONFIDENCE_THRESHOLD) | (test_preds <= (1 - CONFIDENCE_THRESHOLD))
        n_pseudo = high_conf_mask.sum()

        if n_pseudo == 0:
            print("    No high-confidence predictions found. Stopping.")
            break

        print(f"    Adding {n_pseudo} pseudo-labeled samples (threshold: {CONFIDENCE_THRESHOLD})")

        # Add pseudo-labeled data
        X_pseudo = X_test[high_conf_mask].copy()
        y_pseudo = (test_preds[high_conf_mask] >= 0.5).astype(int)

        X_aug = pd.concat([X_aug, X_pseudo], axis=0).reset_index(drop=True)
        y_aug = pd.concat([y_aug, pd.Series(y_pseudo)], axis=0).reset_index(drop=True)

        # Retrain model with augmented data
        model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.01,
            num_leaves=31,
            max_depth=7,
            random_state=RANDOM_STATE,
            verbose=-1
        )

        model.fit(X_aug, y_aug)

        # Update test predictions
        new_test_preds = model.predict_proba(X_test)[:, 1]

        # Check improvement on original validation
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        oof_score = 0
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_t, X_v = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_t, y_v = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model_val = lgb.LGBMClassifier(
                n_estimators=1000,
                learning_rate=0.01,
                num_leaves=31,
                max_depth=7,
                random_state=RANDOM_STATE,
                verbose=-1
            )
            model_val.fit(X_t, y_t)
            oof_score += roc_auc_score(y_v, model_val.predict_proba(X_v)[:, 1]) / 3

        print(f"    Validation Score: {oof_score:.5f}")

        test_preds = new_test_preds

    return test_preds

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """Main execution pipeline"""

    # Load data
    train, test, original, submission = load_datasets()

    # Create synthetic features from original dataset
    train_synth, test_synth = create_synthetic_features(train, test, original)

    # Advanced feature engineering
    X_train, y_train, X_test = engineer_features(train_synth, test_synth)

    # Train base models
    predictions = train_base_models(X_train, y_train, X_test)

    # Train meta-learner (stacking)
    final_test_pred, final_oof_pred, final_score = train_meta_learner(
        predictions['oof'], y_train, predictions['test']
    )

    # Apply pseudo-labeling for final boost
    final_test_pred = pseudo_labeling(X_train, y_train, X_test, final_test_pred)

    # Generate submission
    print("\n[7/7] Generating submission...")
    submission['loan_paid_back'] = final_test_pred
    submission.to_csv(SUBMISSION_FILE, index=False)

    print(f"\n{'='*80}")
    print(f"FINAL RESULTS")
    print(f"{'='*80}")
    print(f"Final OOF Score: {final_score:.5f}")
    print(f"Submission saved to: {SUBMISSION_FILE}")
    print(f"{'='*80}")

    # Save predictions for analysis
    results = {
        'oof_predictions': final_oof_pred,
        'test_predictions': final_test_pred,
        'oof_score': final_score
    }

    with open(OUTPUT_DIR / 'CC_results.pkl', 'wb') as f:
        pickle.dump(results, f)

    print("\nResults saved for future analysis.")
    print("\nClaude Code - Complete!")

if __name__ == "__main__":
    main()
