# Post Feature Engineering ADS injury models 

Results from `scripts/train_models.py`. Models use the input prep in `scripts/model_features.py`.

## Setup

- **Models:** baseline ("no injury"), logistic regression, and random forest, XGBoost each with and without Crash With. The three real models use class weighting because only about 10% of crashes involve an injury.
- **Tuning:** trained on archives 2021–2024, settings picked by PR-AUC on 2025.
- **Final test:** retrained on 2021–2025 and scored once on 2026 (850 crashes, 79 injuries).
- **Metrics:** PR-AUC (main), ROC-AUC, and macro-F1 at a 50% cutoff. Because the test set has only 79 injuries, PR-AUC also has a 95% range from resampling the test crashes.

## Results 

### (2025 validation set)

| Model | Crash With | Training PR-AUC | Validation PR-AUC |
|---|---|---:|---:|
| Baseline (no injury) | with | 0.099 | 0.100 |
| Logistic regression | with | 0.385 | 0.251 |
| Random forest | with | 0.507 | 0.241 |
| XGBoost | with | 0.593 | 0.250 |
| Baseline (no injury) | without | 0.099 | 0.100 |
| Logistic regression | without | 0.262 | 0.185 |
| Random forest | without | 0.814 | 0.208 |
| XGBoost | without | 0.721 | 0.211 |

### (2026 test set)

| Model | Crash With | PR-AUC (95% range) | ROC-AUC | Macro-F1 |
|---|---|---:|---:|---:|
| Baseline | either | 0.09 (0.07–0.11) | 0.50 | 0.48 |
| Logistic regression | with | 0.27 (0.20–0.36) | 0.81 | 0.59 |
| Random forest | with | 0.33 (0.25–0.44) | 0.84 | 0.60 |
| XGBoost | with | **0.38 (0.28–0.48)** | **0.85** | **0.61** |
| Logistic regression | without | 0.20 (0.16–0.28) | 0.77 | 0.57 |
| Random forest | without | 0.29 (0.22–0.39) | 0.81 | 0.59 |
| XGBoost | without | 0.27 (0.20–0.36) | 0.80 | 0.59 |

## What the plots show

### Precision-recall curves

![Precision-recall curves](figures/pr_curves.png)

- The gray dashed line is the baseline, picking crashes at random, about 9% of flagged crashes are injuries.
- **With Crash With (left):** All models perform well.
- **Without Crash With (right):** All models >0.1 above the baseline, meaning that our other features are relevant now.

### Feature importance

![Random forest feature importance](figures/rf_feature_importance.png)
![XGBoost feature importance](figures/XGB_feature_importance.png)

- Each bar is how much PR-AUC drops on 2026 when that feature's values are shuffled; a bigger drop means the model relies on it more.
- Crash With still strong, but only third for XGBoost and fourth for RF.
- Some features have low magnitude, indicating that they may not be useful to the model, but are different between the 2.

## Analysis

- For feature analysis, see ensemble_model.md. This md file will address differences for XGBoost specifically.
    - barring 2 notes: that these models use the roadway type feature, and that the speed bin was unused.
- XGBoost does about as well as the other models attempted in the "Other Ideas I Tried" section, performing better on 2026, but slightly worse on 2025.
- Compared to the feature importance charts noted using Sci-Kit learn's gradient boosting model and the RF model, XGBoost appears to have more features which are important to the model's performance, indicating that XGBoost may be better at utilizing some of the features.

## Limitations

- Crash With is partly a reporting effect, since hitting a cyclist or pedestrian is itself a reason a crash gets reported.
- The test set is small (79 injuries), so differences of a few points are within noise.
- 2026 only runs through August for now.
- Model year and vehicle age may not carry over to newer years; removed

## File locations
Code: `scripts/train_models.py`  
Results: `results/models/model_results.csv`, `results/models/rf_feature_importance.csv`, `results/models/XGB_feature_importance.csv`  
Charts: `docs/figures/pr_curves.png`, `docs/figures/rf_feature_importance.png`, `docs/figures/XGB_feature_importance.png`
