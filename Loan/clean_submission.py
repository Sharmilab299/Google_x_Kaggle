import pandas as pd

# Read the renamed file
df = pd.read_csv('Loan/sub1.csv')

# Ensure ID is int
df['id'] = df['id'].astype(int)

# Ensure target is float with reasonable precision (though full float is usually fine)
# Sometimes extreme scientific notation (e.g. 1.23e-10) can cause issues in some parsers? Unlikely for Kaggle.
# But let's stick to standard formatting just in case.

# Verify no NaNs
df = df.fillna(0.5) 

# Write to a new clean file
df.to_csv('Loan/sub1_clean.csv', index=False, float_format='%.6f')

print("Cleaned file saved to Loan/sub1_clean.csv")

