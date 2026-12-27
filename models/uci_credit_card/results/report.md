# UCI credit card default: algorithm comparison

All models use the same preprocessing and the same stratified 80/20 split.

| # | model | test_roc_auc | train_roc_auc | gap | test_f1 | test_recall | test_precision | test_accuracy | fit_seconds |
|---|---|---|---|---|---|---|---|---|---|
| 1 | HistGradientBoosting | 0.7786 | 0.8579 | 0.0793 | 0.4750 | 0.3730 | 0.6539 | 0.8177 | 0.3 |
| 2 | GradientBoosting | 0.7782 | 0.8061 | 0.0280 | 0.4710 | 0.3640 | 0.6671 | 0.8192 | 8.1 |
| 3 | AdaBoost | 0.7712 | 0.7841 | 0.0129 | 0.4433 | 0.3301 | 0.6749 | 0.8167 | 6.9 |
| 4 | RandomForest | 0.7595 | 1.0000 | 0.2405 | 0.4641 | 0.3655 | 0.6356 | 0.8133 | 3.6 |
| 5 | ExtraTrees | 0.7456 | 1.0000 | 0.2544 | 0.4620 | 0.3738 | 0.6049 | 0.8075 | 2.1 |
| 6 | DecisionTree | 0.7445 | 0.7759 | 0.0314 | 0.4634 | 0.3580 | 0.6570 | 0.8167 | 0.2 |
| 7 | KNeighbors | 0.7304 | 0.8246 | 0.0942 | 0.4418 | 0.3421 | 0.6236 | 0.8088 | 0.1 |
| 8 | GaussianNB | 0.7248 | 0.7351 | 0.0102 | 0.4701 | 0.6805 | 0.3590 | 0.6607 | 0.0 |
| 9 | SVC | 0.7205 | 0.7893 | 0.0688 | 0.4499 | 0.3399 | 0.6652 | 0.8162 | 27.2 |
| 10 | LogisticRegression | 0.7100 | 0.7296 | 0.0196 | 0.3610 | 0.2442 | 0.6923 | 0.8088 | 0.5 |

- **Best by test ROC AUC:** HistGradientBoosting (0.7786).
- **Margin over GradientBoosting:** 0.0004 ROC AUC. Differences this small can be noise on one split.
- **Fastest of the top 3:** HistGradientBoosting (0.3 s to fit).
- **Largest train/test gap (overfitting):** ExtraTrees (train 1.000 vs test 0.746).
- Precision, recall and F1 are for the default class at the 0.5 threshold. ROC AUC does not depend on the threshold, so it is the ranking metric.
