# ADS injury models with the new features (Nov check-in follow-up)

Results from `scripts/train_injury_models.py`. This adds Emily's direction-of-impact and other-vehicle's-movement features (`docs/feature_experiments.md`) to the main models, reruns logistic regression (LR), random forest (RF) and XGBoost (XGB), and reports precision and recall at a cutoff chosen on 2025, as asked at the November check-in.

Run everything with one command (about 2 minutes):

```
python scripts/train_injury_models.py
```

## What was added

- **Shared feature module, `scripts/injury_features.py`.** Emily's feature-building code was moved here unchanged, and `scripts/feature_experiments.py` now imports it, so there is one copy of the definitions. Rerunning her script gives byte-identical results (`results/feature_experiments/feature_set_results.csv` is unchanged), and the feature tables match her original code exactly for all three splits.
- **Join checks.** The new columns come from the raw ADS files, joined by Report ID (latest report version). All 2,878 crashes match exactly one raw report. The join stops with an error if a crash has no raw report or a Report ID appears twice, so it cannot add, drop or mix up crashes.
- **Explicit model inputs.** Each configuration lists its columns, and the models only receive those columns. Injury, Report ID, Same Incident ID, incident date and year are rejected if listed. The columns after encoding are saved in `model_input_columns.csv`.
- **Five feature configurations × three models**, with the same settings to try as `train_models.py`:

| Configuration | Inputs |
|---|---|
| Original + Crash With | Same as `train_models.py`: Crash With, roadway type, pre-crash movement, speed, 6 weather flags, wet surface, model year, vehicle age |
| Original, no Crash With | The same without Crash With |
| New + Crash With | Emily's "direction + movement" set, plus Crash With |
| New, no Crash With | Emily's "direction + movement" set: roadway type, pre-crash movement, speed bin, stopped, bad weather, wet surface, other vehicle's movement, 6 contact-side flags (front/rear/side of each vehicle), head-on, side impact, rear-ended while stopped |
| Crash With only | Crash With |

The new configurations leave out model year, vehicle age, number of impact points, Waymo, driverless and state, as in Emily's set.

## How the cutoff is chosen

1. Each model is trained on 2021–2024. The setting with the best 2025 PR-AUC is kept.
2. With **that model's 2025 scores**, the cutoff is the highest score that still flags at least 75% of 2025 injury crashes. Crashes with tied scores are flagged together, so the recall actually reached is saved too (it can be above 75%).
3. The model is retrained on 2021–2025 with the same setting and scores 2026 once. The cutoff stays frozen, and 2026 labels are not used to choose anything.

PR-AUC is average precision (`sklearn.metrics.average_precision_score`). The 95% ranges come from resampling the 2026 crashes 2,000 times.

## Results

The baseline (no injury for everyone) has PR-AUC 0.10 on 2025 and 0.09 on 2026.

### Ranking quality (all cutoffs)

| Features | Model | 2025 PR-AUC | 2026 PR-AUC (95% range) | 2026 ROC-AUC |
|---|---|---|---|---|
| Original + Crash With | LR | 0.195 | 0.178 (0.12–0.26) | 0.65 |
| Original + Crash With | RF | 0.174 | 0.158 (0.11–0.23) | 0.66 |
| Original + Crash With | XGB | 0.191 | 0.173 (0.12–0.26) | 0.66 |
| Original, no Crash With | LR | 0.131 | 0.112 (0.09–0.15) | 0.57 |
| Original, no Crash With | RF | 0.150 | 0.110 (0.09–0.15) | 0.58 |
| Original, no Crash With | XGB | 0.141 | 0.114 (0.08–0.17) | 0.55 |
| New + Crash With | LR | 0.198 | 0.224 (0.16–0.32) | 0.73 |
| New + Crash With | RF | 0.185 | 0.221 (0.17–0.31) | 0.77 |
| New + Crash With | XGB | **0.217** | 0.235 (0.17–0.32) | 0.77 |
| New, no Crash With | LR | 0.156 | 0.154 (0.12–0.21) | 0.69 |
| New, no Crash With | RF | 0.183 | 0.215 (0.16–0.30) | 0.75 |
| New, no Crash With | XGB | **0.196** | 0.192 (0.14–0.26) | 0.73 |
| Crash With only | LR | 0.151 | 0.143 (0.10–0.21) | 0.61 |
| Crash With only | RF | 0.151 | 0.145 (0.11–0.21) | 0.61 |
| Crash With only | XGB | 0.151 | 0.148 (0.11–0.21) | 0.64 |

![Precision-recall curves](../results/injury_models/figures/pr_curves_2026.png)

### At the frozen cutoff (2026 test set, 850 crashes, 79 injuries)

"Flagged" = share of crashes marked as likely injury. TP = injuries caught, FP = false alarms, FN = injuries missed, TN = correctly not flagged.

| Features | Model | Cutoff | 2025 recall / precision / flagged | 2026 recall (95% range) | 2026 precision | 2026 flagged | 2026 macro-F1 | TP / FP / FN / TN |
|---|---|---|---|---|---|---|---|---|
| Original + Crash With | LR | 0.309 | 75% / 13% / 60% | 94% (88%–99%) | 11.6% | 75% | 0.31 | 74 / 563 / 5 / 208 |
| Original + Crash With | RF | 0.368 | 75% / 10% / 74% | 99% (96%–100%) | 10.1% | 90% | 0.19 | 78 / 691 / 1 / 80 |
| Original + Crash With | XGB | 0.207 | 75% / 11% / 67% | 92% (86%–98%) | 12.4% | 69% | 0.36 | 73 / 514 / 6 / 257 |
| Original, no Crash With | LR | 0.384 | 82% / 11% / 77% | 94% (88%–99%) | 10.2% | 86% | 0.22 | 74 / 653 / 5 / 118 |
| Original, no Crash With | RF | 0.328 | 84% / 10% / 82% | 94% (88%–99%) | 10.5% | 83% | 0.25 | 74 / 629 / 5 / 142 |
| Original, no Crash With | XGB | 0.325 | 75% / 12% / 62% | 22% (13%–31%) | 8.4% | 24% | 0.47 | 17 / 186 / 62 / 585 |
| New + Crash With | LR | 0.370 | 75% / 15% / 51% | 91% (84%–97%) | 14.8% | 57% | 0.44 | 72 / 416 / 7 / 355 |
| New + Crash With | RF | 0.277 | 75% / 16% / 47% | 95% (89%–99%) | 14.3% | 62% | 0.42 | 75 / 451 / 4 / 320 |
| New + Crash With | XGB | 0.105 | 75% / 15% / 50% | 97% (93%–100%) | 12.4% | 73% | 0.34 | 77 / 542 / 2 / 229 |
| New, no Crash With | LR | 0.383 | 75% / 13% / 59% | 91% (84%–97%) | 13.8% | 61% | 0.41 | 72 / 450 / 7 / 321 |
| New, no Crash With | RF | 0.307 | 75% / 16% / 46% | 95% (89%–99%) | 15.5% | 57% | 0.45 | 75 / 410 / 4 / 361 |
| New, no Crash With | XGB | 0.169 | 75% / 16% / 47% | 92% (86%–98%) | 13.4% | 64% | 0.40 | 73 / 471 / 6 / 300 |
| Crash With only | LR | 0.374 | 96% / 11% / 87% | 96% (92%–100%) | 11.6% | 77% | 0.30 | 76 / 580 / 3 / 191 |
| Crash With only | RF | 0.369 | 96% / 11% / 87% | 97% (94%–100%) | 10.1% | 89% | 0.19 | 77 / 683 / 2 / 88 |
| Crash With only | XGB | 0.338 | 96% / 11% / 87% | 96% (92%–100%) | 11.6% | 77% | 0.30 | 76 / 580 / 3 / 191 |

![Confusion matrices](../results/injury_models/figures/confusion_matrices_2026.png)

## What this shows

- **The new features help, with and without Crash With.** Without Crash With, 2025 PR-AUC rises from 0.13–0.15 (original) to 0.16–0.20 (new), and the 2026 scores move the same way (0.11 → 0.15–0.22). The new features without Crash With also beat Crash With alone on 2025 for RF and XGB (0.18–0.20 vs. 0.15).
- **Fewer false alarms for the same recall.** On 2025, at 75% recall the new features flag 46–59% of crashes (precision 13–16%), compared with 60–82% (precision 10–13%) for the original features. On 2026, new-feature RF without Crash With catches 75 of 79 injuries while flagging 57% of crashes. The original LR with Crash With catches 74 while flagging 75%.
- **Precision stays low.** Even the best models are right about 1 time in 7 when they flag a crash, because injuries are only ~10% of crashes. Catching 3 in 4 injuries or more means flagging around half of all crashes. This is the cost of high recall: it is useful for ranking or screening, not for a confident yes/no call.
- **Model choice (by 2025 only).** XGB has the highest 2025 PR-AUC in both new configurations (0.217 with Crash With, 0.196 without). With 101 injuries in 2025, the gaps between LR, RF and XGB are a few points and probably noise. 2026 was not used to choose.
- **Crash With only gives a few distinct scores**, one per Crash With category. The cutoff can't stop at 75%, so the closest option catches 96% of 2025 injuries but flags 87% of crashes.
- **Macro-F1 can mislead.** The original XGB without Crash With has the highest 2026 macro-F1 (0.47) while catching only 22% of injuries, because macro-F1 rewards the many correct "no injury" calls.

## Cutoff stability across years and after retraining

The cutoff targets 75% recall on 2025, but 2026 recall lands at 91–97% for most models. To separate the two causes, the 2021–2024 model (before retraining) was also scored on 2026 with the same cutoff. This check was not used to choose anything (`check:` columns in `model_results.csv`).

| Features | Model | 2025 recall | 2026 recall, 2021–2024 model | 2026 recall, retrained | 2026 flagged, 2021–2024 model → retrained |
|---|---|---|---|---|---|
| Original + Crash With | LR | 75% | 84% | 94% | 64% → 75% |
| Original + Crash With | RF | 75% | 90% | 99% | 78% → 90% |
| Original + Crash With | XGB | 75% | 75% | 92% | 55% → 69% |
| Original, no Crash With | LR | 82% | 86% | 94% | 75% → 86% |
| Original, no Crash With | RF | 84% | 90% | 94% | 81% → 83% |
| Original, no Crash With | XGB | 75% | 34% | 22% | 24% → 24% |
| New + Crash With | LR | 75% | 84% | 91% | 55% → 57% |
| New + Crash With | RF | 75% | 85% | 95% | 53% → 62% |
| New + Crash With | XGB | 75% | 91% | 97% | 57% → 73% |
| New, no Crash With | LR | 75% | 82% | 91% | 60% → 61% |
| New, no Crash With | RF | 75% | 80% | 95% | 48% → 57% |
| New, no Crash With | XGB | 75% | 77% | 92% | 49% → 64% |
| Crash With only | LR | 96% | 99% | 96% | 88% → 77% |
| Crash With only | RF | 96% | 99% | 97% | 88% → 89% |
| Crash With only | XGB | 96% | 99% | 96% | 88% → 77% |

- **Year change:** even without retraining, most models catch as many or more 2026 injuries than 2025 injuries at the same cutoff (75–91%).
- **Retraining:** after adding 2025 to the training data, most models give higher scores overall, so the frozen cutoff flags more crashes. Recall goes up, and so does the share flagged.
- **One model breaks:** the original XGB without Crash With gives much lower scores on 2026, so it catches only 22–34% of injuries.
- A cutoff is a score threshold, and a retrained model's scores are not on the same scale. Recall near 75% on new data is not guaranteed. In practice the cutoff should be checked again after each retrain on data the model hasn't seen.

## Contact area: what it can and cannot mean

The new features use the reported contact areas: which part of each vehicle was hit. They describe **the moment of the crash, as written in the report afterwards**. They are not known before the crash.

- These models answer "given how a reported crash happened, was someone likely hurt?" They do not show that injuries can be predicted before a crash.
- Contact areas also capture some of how violent the crash was (a head-on hit is both a crash type and a sign of a harder impact). That is why number of impact points was left out, but direction of impact is not completely free of this either.
- **Encoding:** the raw columns are "Y", blank, or missing. A contact area counts as hit only when it is "Y". Blank, missing and "Unknown" all count as not hit. For the other vehicle, 445 of 2,878 crashes have no contact area marked (234 "Unknown", 103 missing, the rest blank). Most are crashes with objects, cyclists or "Other". Their injury rate (9.7%) is about the same as the rest (9.8%), so this probably matters little. We kept Emily's definition. An explicit "contact unknown" flag would be a possible next step.
- Missing speed (9 crashes): Stopped = 0 and the speed bin is filled as "Unknown" by the pipeline.

## Differences from Emily's experiment

The new-feature numbers differ a little from `docs/feature_experiments.md`. The feature values are identical. The differences come from using the main training setup for every configuration, which we chose before seeing any results.

| Feature set | Model | Emily (2026 PR-AUC) | Here | Cause |
|---|---|---|---|---|
| Direction + movement | LR | 0.178 | 0.154 | Preprocessing: `train_models.py` scales the one-hot columns too, which changes the regularization and the chosen C (0.01 vs. 0.1) |
| Direction + movement | RF | 0.198 | 0.215 | Larger search: the main setup also tries `min_samples_leaf=1` and `max_depth=10`, and picked them on 2025 |
| Direction + movement + Crash With | LR | 0.253 | 0.224 | Preprocessing, as above (C=0.01 vs. 1). On 2025, the main setup scored higher (0.198 vs. 0.178) |
| Direction + movement + Crash With | RF | 0.198 | 0.221 | Larger search, as above |
| Crash With only | LR / RF | 0.144 / 0.146 | 0.143 / 0.145 | Small preprocessing and search differences |

This was checked by rerunning each combination of preprocessing and search on the same features. The cutoff rule did not cause any of these differences: in the four cases checked, Emily's rule (`np.quantile` of the 2025 injury scores) gave the same cutoff as ours. XGB was not in her experiment.

The original-feature results match `results/models/model_results.csv` exactly for LR and RF. XGB differs slightly (2026 PR-AUC 0.173 vs. 0.176 with Crash With, 0.114 vs. 0.105 without), probably because of different library versions. The versions behind the old run were not recorded.

## Limitations

- 2026 was already looked at in the feature experiments, so it is not a fully untouched test set. Here it was only used for reporting.
- Small samples: 101 injuries in 2025, 79 in 2026. The 95% ranges overlap for most comparisons between models.
- With the new features, RF and XGB fit the training data much better than validation (training PR-AUC 0.57–0.77 vs. 0.18–0.22), so they are overfitting with this little data.
- The cutoff isn't stable after retraining (see above).

## For Justin (ensemble) and others

- **Saved predictions:** `results/injury_models/predictions.csv` has one row per crash, configuration, model and split. It includes Report ID, Same Incident ID, Incident Year, Injury, score, cutoff and flagged.
  - `split = validate`: 2025 scores from the 2021–2024 model. Use these to fit or weight an ensemble and to choose its cutoff.
  - `split = test`: 2026 scores from the retrained 2021–2025 model. Use these only for the final report.
  - `split = test (check only)`: 2026 scores from the 2021–2024 model. Only for the stability check above.
- **Shared features:** `from injury_features import load_splits, MODEL_CONFIGS` gives the three splits with all engineered features and the column lists. `from model_features import build_preprocessor` with `categorical=` / `numerical=` gives the same encoding used here.

## Reproducibility

- Seed 0 for the models and bootstrap. Running the script twice gave identical results.
- Versions used: Python 3.13.16, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, xgboost 3.4.1, scipy 1.18.1, matplotlib 3.11.2. They are also saved in `results/injury_models/run_info.json`.
- Checks: `python tests/test_injury_models.py` covers the feature definitions, join, input columns, cutoff with ties, and split sizes.

## File locations

Code: `scripts/injury_features.py`, `scripts/model_features.py`, `scripts/train_injury_models.py`  
Results: `results/injury_models/` (`model_results.csv`, `tuning_results.csv`, `predictions.csv`, `model_input_columns.csv`, `run_info.json`)  
Charts: `results/injury_models/figures/pr_curves_2026.png`, `results/injury_models/figures/confusion_matrices_2026.png`  
Checks: `tests/test_injury_models.py`
