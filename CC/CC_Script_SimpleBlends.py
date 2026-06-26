"""
Claude Code - SIMPLE BLENDING
Sometimes simple is better - create multiple simple blends
"""

import pandas as pd
import numpy as np
from pathlib import Path

BASE_PATH = Path('.')
OUTPUT_DIR = BASE_PATH / 'CC'
LOAN_DIR = BASE_PATH / 'Loan'

print("="*80)
print("CREATING SIMPLE BLENDS")
print("="*80)

# Load submissions
print("\nLoading submissions...")
ultra = pd.read_csv(OUTPUT_DIR / 'CC_submission_ultra.csv')['loan_paid_back'].values
optuna = pd.read_csv(OUTPUT_DIR / 'CC_submission_optuna.csv')['loan_paid_back'].values
final_fix = pd.read_csv(LOAN_DIR / 'submission_final_fix.csv')['loan_paid_back'].values

sample = pd.read_csv(LOAN_DIR / 'sample_submission.csv')

print("  ✓ Ultra (OOF: 0.92306)")
print("  ✓ Optuna (OOF: 0.92223)")
print("  ✓ Final Fix (Public: 0.92232)")

# Create simple blends
blends = {}

# 1. Just ultra (best OOF)
blends['ultra_only'] = ultra

# 2. Simple average: ultra + optuna
blends['ultra_optuna_avg'] = (ultra + optuna) / 2

# 3. Simple average: ultra + final_fix
blends['ultra_finalfix_avg'] = (ultra + final_fix) / 2

# 4. Simple average: all 3
blends['all3_avg'] = (ultra + optuna + final_fix) / 3

# 5. Weighted: 70% ultra, 30% optuna
blends['ultra70_optuna30'] = 0.7 * ultra + 0.3 * optuna

# 6. Weighted: 60% ultra, 40% final_fix
blends['ultra60_finalfix40'] = 0.6 * ultra + 0.4 * final_fix

# 7. Weighted: 50% ultra, 25% optuna, 25% final_fix
blends['ultra50_opt25_fix25'] = 0.5 * ultra + 0.25 * optuna + 0.25 * final_fix

print(f"\n\nCreated {len(blends)} simple blends:")
for i, (name, preds) in enumerate(blends.items(), 1):
    output_file = OUTPUT_DIR / f'CC_simple_{name}.csv'
    sample['loan_paid_back'] = preds
    sample.to_csv(output_file, index=False)
    print(f"  {i}. {name}")
    print(f"     File: CC_simple_{name}.csv")
    print(f"     Mean: {preds.mean():.5f}, Std: {preds.std():.5f}")

print("\n" + "="*80)
print("RECOMMENDATIONS (in order of priority):")
print("="*80)
print("1. CC_simple_ultra_only.csv - Best individual OOF (0.92306)")
print("2. CC_simple_ultra60_finalfix40.csv - Combines best OOF + best public")
print("3. CC_simple_ultra_finalfix_avg.csv - Simple 50/50 blend")
print("4. CC_simple_ultra70_optuna30.csv - Emphasizes best model")
print("="*80)
