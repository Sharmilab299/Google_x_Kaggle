# ==========================================
# COPY THIS ENTIRE SCRIPT INTO A KAGGLE NOTEBOOK
# ==========================================

# 1. Install AutoGluon
# !pip install autogluon

import pandas as pd
from autogluon.tabular import TabularPredictor

# 2. Load Data
train = pd.read_csv('/kaggle/input/playground-series-s5e11/train.csv')
test = pd.read_csv('/kaggle/input/playground-series-s5e11/test.csv')
submission = pd.read_csv('/kaggle/input/playground-series-s5e11/sample_submission.csv')

# 3. Prepare Data
# AutoGluon handles feature engineering automatically, but we can help it
# by providing the raw data. We just need to specify the target.

label = 'loan_paid_back'
train = train.drop(columns=['id']) # Drop ID from train
test_ids = test['id'] # Keep IDs for submission
test_data = test.drop(columns=['id']) # Drop ID from test for prediction

# 4. Train AutoGluon
# time_limit: set to 3600 (1 hour) or more for better results
# presets: 'best_quality' ensures it tries stacking and bagging (CRITICAL for top score)

print("Starting AutoGluon Training...")
predictor = TabularPredictor(label=label, eval_metric='roc_auc').fit(
    train,
    time_limit=3600*3, # Run for 3 hours if possible
    presets='best_quality', 
    verbosity=2
)

# 5. Predict
print("Predicting...")
# We want probabilities for class 1
preds = predictor.predict_proba(test_data)[1]

# 6. Create Submission
submission['loan_paid_back'] = preds
submission.to_csv('submission.csv', index=False)
print("AutoGluon submission saved!")

