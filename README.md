# Predicting Climate-Sensitive Deaths in Eastern Uganda

End-to-end machine learning project (Data Science and Machine Learning course). The task is to predict whether a recorded death is climate-sensitive (`is_climate_sensitive` = 1) from demographic, location, time and climate variables.

## Contents
| File | Description |
|---|---|
| `Climate_Sensitive_Mortality_Model.ipynb` | Full analysis: data checks, EDA, feature engineering, model comparison, tuning, evaluation, interpretation, findings |
| `predictions.csv` | Predictions for `Test.csv`: label at 0.50 threshold, label at balanced threshold, and probability |
| `Train*.csv`, `Test.csv`, `data_dictionary*.csv` | Training data, test data and the data dictionary |
| `requirements.txt` | Python packages |

## How to run
```bash
pip install -r requirements.txt
jupyter notebook Climate_Sensitive_Mortality_Model.ipynb
```
Run all cells. The notebook looks for the data files in the same folder (or in a `data/` folder). It takes a few minutes (hyperparameter search is the slowest step).

## Approach
- Checked data quality (no missing values, duplicates or ID overlap).
- Explored the target, age, climate variables, time and location; ran statistical tests.
- Built features: age flags, temperature range, log rainfall, cyclical month, year, district parsed from location.
- Compared a baseline, logistic regression, random forest, extra trees and gradient boosting, then tuned the two best with randomised search.
- Validated with **5-fold cross-validation grouped by location**, because 97.5% of test rows come from villages not in the training data.

## Results (grouped cross-validation)
| Model | ROC-AUC | PR-AUC | Accuracy |
|---|---|---|---|
| Baseline (majority class) | 0.500 | 0.651 | 0.651 |
| Logistic Regression | 0.806 | 0.877 | 0.739 |
| Hist. Gradient Boosting (tuned) | 0.822 | 0.893 | 0.747 |
| **Random Forest (tuned, selected)** | **0.823** | 0.891 | 0.748 |

## Key findings
- **Age is the main driver**: about 79% to 92% of deaths under 5 are climate-sensitive, versus about 30% above age 60.
- **Climate variables add almost nothing** in this dataset (single-feature AUC about 0.51; no gain in the ablation study).
- **Year is the second driver**: the share climate-sensitive among children under 5 drops sharply after 2017, which looks like a change in recording or classification (a hypothesis to confirm with the data owners).
- Performance on unseen villages matches performance on seen villages, so the model is not memorising locations.

## Limitations
Test labels are not available, the tuned model was selected on the same grouped folds used to report performance (slightly optimistic), and the separate downloaded climate feature file (described in the second data dictionary) was not supplied, so only the climate columns already in the data are used.
