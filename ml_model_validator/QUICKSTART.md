# ML Model Validator - Quick Start Guide

## Get Running in 3 Minutes

### 1. Install (1 minute)

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Run (30 seconds)

```bash
# Launch the application
python main.py
```

### 3. Test with Sample Data (1 minute)

1. Click "Browse..." button
2. Select `sample_data_binary.csv` or `sample_data_multiclass.csv`
3. Click "Analyze Model"
4. Review results in the tabs!

## What You'll See

### Summary Tab
- **Reliability Grade**: A-F letter grade
- **Key Metrics**: Accuracy, Cramer's V, p-value
- **Composite Score**: Weighted overall score

### Detailed Metrics Tab
- Per-class precision, recall, F1-score
- Confusion matrix statistics
- Statistical test results

### Recommendations Tab
- Identified weaknesses
- Specific improvement suggestions
- Requirements for higher grades

## Understanding Your Grade

- **A (Excellent)**: >95% accuracy, deploy with confidence
- **B (Good)**: >85% accuracy, suitable for production
- **C (Acceptable)**: >75% accuracy, use with caution
- **D (Poor)**: >65% accuracy, needs improvement
- **F (Failing)**: Not suitable for deployment

## Your Own Data

### Required Format

Excel (.xlsx, .xls) or CSV file with columns:

```
Actual     | Predicted  | Count
-----------|------------|-------
Class1     | Class1     | 50
Class1     | Class2     | 10
Class2     | Class1     | 5
Class2     | Class2     | 35
```

### Column Names

The app auto-detects columns, but typical names:
- **Actual**: actual, true, observed, ground_truth
- **Predicted**: predicted, forecast, model_output
- **Count**: count, frequency, n, samples

If no count column, each row = 1 observation.

## Key Features

✅ Chi-square test of independence  
✅ Cramer's V association strength  
✅ Precision, Recall, F1, Specificity  
✅ A-F reliability grading  
✅ Actionable recommendations  
✅ Professional visualizations (coming soon to UI)

## Tips

1. **Minimum 10 samples** required for analysis
2. **Remove null values** from your data
3. **Consistent class names** (case-sensitive)
4. **Check log file** if errors occur: `~/.ml_validator/ml_validator.log`

## Next Steps

- Load your own model data
- Compare multiple models by running analysis on each
- Export results for reporting
- Review recommendations to improve model performance

## Need Help?

Check the full README.md for:
- Detailed documentation
- Troubleshooting guide
- Technical architecture
- Development guidelines

---

**Ready to validate your ML models professionally!**
