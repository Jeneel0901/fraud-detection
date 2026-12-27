# Credit Card Fraud Detection System

## Project Overview
This project develops a machine learning model to identify potentially fraudulent credit card transactions using logistic regression.

The goal is to detect fraud while balancing missed fraud cases against false alerts.

## Dataset
Source: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- Original transactions: 284,807
- Transactions after duplicate removal: 283,726
- Fraud cases after cleaning: 473
- Features: 30
- Target: `Class` (1 = Fraud, 0 = Normal)

The dataset is not included in this repository.

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Methodology
1. Inspected and cleaned the dataset.
2. Removed duplicate transactions.
3. Created stratified training, validation, and test sets (60/20/20).
4. Trained a Logistic Regression model with balanced class weights.
5. Selected a decision threshold using validation data.
6. Evaluated the final model on the untouched test set.

## Final Test Results

| Metric | Result |
|---|---:|
| Precision | 0.8315 |
| Recall | 0.7789 |
| F1-score | 0.8043 |
| PR-AUC | 0.7308 |
| ROC-AUC | 0.9670 |

### Confusion Matrix

| | Predicted Normal | Predicted Fraud |
|---|---:|---:|
| Actual Normal | 56,636 | 15 |
| Actual Fraud | 21 | 74 |

## Decision Threshold
Selected threshold: `0.999984`

The threshold was selected using an illustrative cost function:
- Missed fraud cost = full transaction amount.
- False positive cost = €10 per false alert.

These are assumptions for this learning project, not real operational costs. The selected threshold is specific to this model, dataset, and cost assumption.

## Visualizations

### Precision-Recall Curve
![Precision Recall Curve](images/precision_recall_curve.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

### Fraud Probability Distribution
![Fraud Probability Distribution](images/fraud_probability_distribution.png)

## Project Structure

```text
fraud-detection/
├── data/
├── images/
├── notebooks/
├── reports/
├── src/
├── .gitignore
├── README.md
└── requirements.txt
```

## Limitations
- The dataset represents transactions from a limited historical period.
- Logistic Regression may not capture complex fraud patterns.
- The threshold depends on assumed financial costs.
- Model performance may change when applied to newer transactions.
- This project is for educational purposes, not real financial transaction monitoring.

## Future Improvements
- Experiment with tree-based models.
- Test performance over time.
- Improve threshold selection using realistic cost estimates.
- Explore explainability techniques.

## Author
Jeneel Chhatrala

---

**Disclaimer:** This is an educational machine learning project and is not intended for real-world financial decision-making.