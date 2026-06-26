import pandas as pd
import numpy as np

def check_submission():
    print("Checking sub1.csv...")
    try:
        df = pd.read_csv('Loan/sub1.csv')
        sample = pd.read_csv('Loan/sample_submission.csv')
        
        print(f"Submission Shape: {df.shape}")
        print(f"Sample Shape: {sample.shape}")
        
        print(f"Submission Columns: {list(df.columns)}")
        print(f"Sample Columns: {list(sample.columns)}")
        
        if list(df.columns) != list(sample.columns):
            print("ERROR: Column mismatch!")
            
        # Check NaNs
        nans = df.isnull().sum().sum()
        print(f"NaN count: {nans}")
        
        # Check IDs
        if not df['id'].equals(sample['id']):
            print("ERROR: IDs do not match sample submission!")
        else:
            print("IDs match correctly.")
            
        # Check values
        print("Value Stats:")
        print(df['loan_paid_back'].describe())
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_submission()

