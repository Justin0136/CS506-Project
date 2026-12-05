# City and Driver / Operator Type feature experiment

started from the direction-of-impact + other-vehicle-movement features (`DIR_MOVE` in `scripts/injury_features.py`) and added time of day and seat-belt status. On top of that base, I tested **City** and the full **Driver / Operator Type**, each with and without **Crash With**:

| # | Feature configuration |
|---|---|
| 1 | Dir + move + time + belt + City |
| 2 | Dir + move + time + belt + Driver |
| 3 | Dir + move + time + belt + City + Driver |
| 4–6 | Configurations 1–3 + Crash With |

Each configuration was trained with logistic regression (LR), random forest (RF) and XGBoost (XGB), for 18 models in total.

**Method:**
- **Splits:** `data/processed/model_input/` (train 2021–2024, validate 2025, test 2026). The report IDs, labels and original feature values match the splits used for this run. We rebuild the experiment's additional features from the latest reports in `data/raw/ADS_archive.csv` and `data/raw/ADS_current.csv`.
- **Preprocessing:** Emily's pipeline from `feature_experiments.py`, fit on the training data inside every model.
- **Selection:** settings picked by 2025 average precision (AP), from a small fixed grid.
- **Cutoff:** set on 2025 at about 75% injury recall.
- **Final scoring:** each model was refit on 2021–2025 and scored once on 2026 with the frozen cutoff.
- **Uncertainty:** 95% ranges come from 2,000 bootstrap resamples of the 2026 crashes.

The 2026 test set had already been looked at in earlier team experiments, so it is not a fully untouched hold-out.

**New features:**
- **Time:** the local hour from `Incident Time (24:00)`, encoded as sin/cos, plus four fixed periods (00–06, 06–12, 12–18, 18–24). Missing or unparsable times get sin = cos = 0 and the period "Unknown".
- **Belt:** the old and new schema fields merged into four groups: passengers all belted / passengers not all belted / no passengers / unknown.
- **City:** whitespace and capitalization cleaned. Cities with fewer than 10 training crashes are grouped together.
- **Driver / Operator Type:** all raw categories kept. The text `None` is a real category and is not treated as missing.

## Code

- `scripts/city_driver_experiments.py`: new script for this experiment. It reuses the feature definitions, splits, cutoff and bootstrap helpers from `injury_features.py` and `train_injury_models.py`, and does not change any existing file.

Run from the project root:

```
python scripts/city_driver_experiments.py
```

It takes about 2 minutes and needs the packages in `requirements.txt` (the results here were made with Python 3.13, scikit-learn 1.9.1, xgboost 3.4.1 and pandas 3.1.1).

## Charts

Both charts are in this folder:

- `ap_2026_best_model_per_config.png`: the main chart. It shows one row per configuration, using the model with the best 2025 AP.
- `ap_2026_all_models.png`: all 18 configuration and model combinations.

In both charts, the x-axis is PR-AUC (average precision) on 2026. The dot is the score and the line is the 95% bootstrap range. The dashed line marks guessing, which equals the 2026 injury rate of 0.093.

## Result files

| File | Contents |
|---|---|
| `model_results.csv` | One row per configuration and model: selected settings, 2025 / 2026 AP, 95% range, cutoff, 2025 recall, 2026 precision / recall / TP / FP / FN / TN / share flagged |
| `tuning_results.csv` | 2025 AP of every candidate setting (the selected one is marked) |
| `predictions.csv` | Per-crash scores, cutoff and flag for 2025 and 2026 |
| `run_info.json` | Feature definitions, candidate settings, split checks and package versions |
| `feature_value_counts.csv` | Counts and injuries for each value of the new features, by split |
| `model_input_columns.csv` | Columns after one-hot encoding, for each configuration |

## Main results (2026)

This table shows the configuration each model picked on 2025 AP:

| Model | Best configuration | 2026 AP (95% range) | Precision | Recall |
|---|---|---|---|---|
| LR | Dir + move + time + belt + City + Crash With | 0.329 (0.239–0.437) | 0.158 | 0.937 |
| RF | Dir + move + time + belt + City + Crash With | 0.286 (0.219–0.382) | 0.163 | 0.924 |
| XGB | Dir + move + time + belt + City + Driver + Crash With | 0.304 (0.229–0.415) | 0.151 | 0.937 |

All 18 models score well above guessing (0.093), but their 95% ranges overlap a lot.

The cutoff was set for 75% recall on 2025. On 2026, the same cutoff gives higher recall (0.87–0.98 across the 18 models), but it flags 48–61% of crashes, so precision is only 0.14–0.18.

The share of reports with Driver / Operator Type `None` changes sharply across years: 50% in train, 87% in 2025 and 83% in 2026.
