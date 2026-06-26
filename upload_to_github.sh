#!/bin/bash
# Script to safely upload Ultimate Ensemble solution to GitHub
# Ensures no competition data is uploaded

cd "."

echo "=========================================="
echo "Preparing GitHub Upload"
echo "=========================================="

# Check if files exist
if [ ! -f "Loan/Ultimate_Ensemble.ipynb" ]; then
    echo "❌ Error: Ultimate_Ensemble.ipynb not found!"
    exit 1
fi

if [ ! -f "Loan/submission_ultimate_ensemble.csv" ]; then
    echo "❌ Error: submission_ultimate_ensemble.csv not found!"
    exit 1
fi

# Verify submission file is valid (has header and correct format)
HEADER=$(head -1 Loan/submission_ultimate_ensemble.csv)
if [ "$HEADER" != "id,loan_paid_back" ]; then
    echo "⚠️  Warning: Submission file header doesn't match expected format"
    echo "   Found: $HEADER"
    echo "   Expected: id,loan_paid_back"
fi

# Check file sizes (competition data would be very large)
SUBMISSION_SIZE=$(wc -l < Loan/submission_ultimate_ensemble.csv)
if [ "$SUBMISSION_SIZE" -lt 254000 ] || [ "$SUBMISSION_SIZE" -gt 255000 ]; then
    echo "⚠️  Warning: Submission file has unexpected line count: $SUBMISSION_SIZE"
    echo "   Expected: ~254570 (254569 test rows + 1 header)"
fi

echo ""
echo "Files to be committed:"
echo "  ✓ README.md"
echo "  ✓ .gitignore"
echo "  ✓ Loan/Ultimate_Ensemble.ipynb"
echo "  ✓ Loan/submission_ultimate_ensemble.csv"
echo ""

# Stage only the necessary files
git add README.md .gitignore Loan/Ultimate_Ensemble.ipynb Loan/submission_ultimate_ensemble.csv

echo "Staged files:"
git status --short

echo ""
read -p "Proceed with commit? (y/n) " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 1
fi

# Commit
git commit -m "Add Ultimate Ensemble solution (0.928+ LB score)

- Ultimate_Ensemble.ipynb: Complete solution with 5-model ensemble
- submission_ultimate_ensemble.csv: Final submission file
- Updated README with comprehensive documentation
- Added .gitignore to prevent competition data upload"

echo ""
echo "=========================================="
echo "Commit successful!"
echo "=========================================="
echo ""
echo "To push to GitHub, run:"
echo "  git push origin master"
echo ""
read -p "Push to GitHub now? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    git push origin master
    echo ""
    echo "✅ Successfully pushed to GitHub!"
    echo "   Repository: https://github.com/SharmilaB/Kaggle-Loan-Prediction-"
else
    echo "Skipped push. Run 'git push origin master' when ready."
fi

