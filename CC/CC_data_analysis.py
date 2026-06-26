import pandas as pd
import numpy as np
from scipy import stats

# Load datasets
print("Loading datasets...")
train = pd.read_csv('./Loan/train.csv')
test = pd.read_csv('./Loan/test.csv')
original = pd.read_csv('./loan_dataset_20000.csv')

print(f"\nTrain shape: {train.shape}")
print(f"Test shape: {test.shape}")
print(f"Original shape: {original.shape}")

print("\n" + "="*80)
print("TARGET DISTRIBUTION")
print("="*80)
print(train['loan_paid_back'].value_counts())
print(f"Target mean: {train['loan_paid_back'].mean():.4f}")

print("\n" + "="*80)
print("COMMON FEATURES BETWEEN COMPETITION AND ORIGINAL")
print("="*80)
comp_features = set(train.columns) - {'id', 'loan_paid_back'}
orig_features = set(original.columns) - {'loan_paid_back'}
common = comp_features & orig_features
print(f"Common features: {sorted(common)}")

print("\n" + "="*80)
print("EXTRA FEATURES IN ORIGINAL DATASET")
print("="*80)
extra = orig_features - comp_features
print(f"Extra features: {sorted(extra)}")

print("\n" + "="*80)
print("DISTRIBUTION COMPARISON (Train vs Original)")
print("="*80)
for col in sorted(common):
    if train[col].dtype in ['int64', 'float64']:
        ks_stat, p_value = stats.ks_2samp(train[col].dropna(), original[col].dropna())
        print(f"{col:25s} | KS-stat: {ks_stat:.4f} | p-value: {p_value:.4f}")

print("\n" + "="*80)
print("MISSING VALUES CHECK")
print("="*80)
print("Train missing:")
print(train.isnull().sum()[train.isnull().sum() > 0])
print("\nTest missing:")
print(test.isnull().sum()[test.isnull().sum() > 0])

print("\n" + "="*80)
print("CATEGORICAL FEATURE CARDINALITY")
print("="*80)
cat_cols = ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade']
for col in cat_cols:
    print(f"{col:25s} | Train: {train[col].nunique():3d} | Test: {test[col].nunique():3d} | Original: {original[col].nunique():3d}")

print("\n" + "="*80)
print("FEATURE CORRELATIONS WITH TARGET")
print("="*80)
numeric_cols = train.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols.remove('id')
numeric_cols.remove('loan_paid_back')
correlations = train[numeric_cols + ['loan_paid_back']].corr()['loan_paid_back'].drop('loan_paid_back').sort_values(ascending=False)
print(correlations)

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
