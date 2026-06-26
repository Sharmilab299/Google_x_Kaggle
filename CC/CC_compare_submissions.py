import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr

# Load both submissions
sub1 = pd.read_csv('./Loan/submission_final_fix.csv')
sub2 = pd.read_csv('./CC/CC_submission_ultra.csv')

print("="*80)
print("SUBMISSION COMPARISON")
print("="*80)

print("\n1. BASIC INFO")
print(f"submission_final_fix.csv: {len(sub1)} rows")
print(f"CC_submission_ultra.csv:  {len(sub2)} rows")

print("\n2. PREDICTION STATISTICS")
print("\nsubmission_final_fix.csv:")
print(f"  Mean:   {sub1['loan_paid_back'].mean():.6f}")
print(f"  Median: {sub1['loan_paid_back'].median():.6f}")
print(f"  Min:    {sub1['loan_paid_back'].min():.6f}")
print(f"  Max:    {sub1['loan_paid_back'].max():.6f}")
print(f"  Std:    {sub1['loan_paid_back'].std():.6f}")

print("\nCC_submission_ultra.csv:")
print(f"  Mean:   {sub2['loan_paid_back'].mean():.6f}")
print(f"  Median: {sub2['loan_paid_back'].median():.6f}")
print(f"  Min:    {sub2['loan_paid_back'].min():.6f}")
print(f"  Max:    {sub2['loan_paid_back'].max():.6f}")
print(f"  Std:    {sub2['loan_paid_back'].std():.6f}")

print("\n3. CORRELATION BETWEEN PREDICTIONS")
pearson_corr, _ = pearsonr(sub1['loan_paid_back'], sub2['loan_paid_back'])
spearman_corr, _ = spearmanr(sub1['loan_paid_back'], sub2['loan_paid_back'])

print(f"  Pearson correlation:  {pearson_corr:.6f}")
print(f"  Spearman correlation: {spearman_corr:.6f}")

print("\n4. PREDICTION DIFFERENCES")
diff = np.abs(sub1['loan_paid_back'] - sub2['loan_paid_back'])
print(f"  Mean absolute diff:   {diff.mean():.6f}")
print(f"  Median absolute diff: {diff.median():.6f}")
print(f"  Max absolute diff:    {diff.max():.6f}")
print(f"  # predictions differ by > 0.1: {(diff > 0.1).sum()}")
print(f"  # predictions differ by > 0.2: {(diff > 0.2).sum()}")

print("\n5. DISTRIBUTION COMPARISON")
bins = [0, 0.3, 0.5, 0.7, 0.9, 1.0]
print("\nsubmission_final_fix.csv distribution:")
for i in range(len(bins)-1):
    count = ((sub1['loan_paid_back'] >= bins[i]) & (sub1['loan_paid_back'] < bins[i+1])).sum()
    pct = count / len(sub1) * 100
    print(f"  [{bins[i]:.1f} - {bins[i+1]:.1f}): {count:6d} ({pct:5.2f}%)")

print("\nCC_submission_ultra.csv distribution:")
for i in range(len(bins)-1):
    count = ((sub2['loan_paid_back'] >= bins[i]) & (sub2['loan_paid_back'] < bins[i+1])).sum()
    pct = count / len(sub2) * 100
    print(f"  [{bins[i]:.1f} - {bins[i+1]:.1f}): {count:6d} ({pct:5.2f}%)")

print("\n6. SAMPLE COMPARISONS (First 20 rows)")
print("\nID       | Final_Fix | CC_Ultra  | Diff")
print("-" * 50)
for i in range(20):
    id_val = sub1.iloc[i]['id']
    pred1 = sub1.iloc[i]['loan_paid_back']
    pred2 = sub2.iloc[i]['loan_paid_back']
    diff_val = abs(pred1 - pred2)
    print(f"{id_val:8d} | {pred1:.6f} | {pred2:.6f} | {diff_val:.6f}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
