# Feature experiments: what predicts injury besides Crash With? (Nov check-in feedback)

![Feature experiments](figures/feature_experiments.png)

Results from `scripts/feature_experiments.py`. Same setup as `train_models.py`: settings picked on 2025, retrained on 2021–2025, tested once on 2026 (850 crashes, 79 injuries). Guessing scores a PR-AUC of 0.09.

## New features tested

All are built from columns already in the raw SGO files.

- **Simplified versions of current features:** speed bins, a "stopped" flag, one "bad weather" flag instead of six weather columns.
- **Direction of impact:** which side of the robotaxi and of the other vehicle was hit (front, rear, side), plus crash types built from them: head-on, side impact, rear-ended while stopped.
- **Other vehicle's movement:** what the other vehicle was doing (going straight, backing, passing, turning).
- **Context:** Waymo vs. other operators, fully driverless vs. safety driver, state (CA, AZ, TX, other).
- **Number of impact points:** how many areas of each vehicle were hit. Kept separate because it partly measures how severe the crash was.

## Results (2026, best model per feature set)

| Feature set (no Crash With unless noted) | PR-AUC (95% range) |
|---|---|
| Current features | 0.11 (0.09–0.15) |
| Simplified | 0.12 (0.09–0.17) |
| + direction of impact | 0.18 (0.14–0.25) |
| + other vehicle's movement | 0.19 (0.14–0.26) |
| + context (Waymo, driverless, state) | 0.13 (0.10–0.18) |
| Direction of impact + other vehicle's movement | 0.20 (0.15–0.27) |
| Direction + movement + number of impact points | 0.24 (0.18–0.33) |
| Crash With only | 0.15 (0.11–0.22) |
| Direction + movement + Crash With | 0.25 (0.18–0.35) |

## What this shows

- **How the crash happened predicts injury better than what was hit.** Direction of impact + other vehicle's movement, without Crash With, scores 0.20, compared with 0.15 for Crash With alone and 0.11 for the current features. The low end of its range (0.15) is above the current features' score.
- **The other vehicle's movement is a clear signal.** Injury rates range from about 2–3% when the other vehicle was backing up or passing, to about 15% when it was going straight.
- **Direction of impact matters.** Head-on crashes (both vehicles hit in the front) have an injury rate of about 17%, compared with about 9% for all other crashes.
- **Context features barely help.** Waymo, driverless and state add little.
- **Number of impact points helps most** (injury rate rises from about 9% with one area hit to about 21% with three), but it partly reflects how violent the crash was, so it is borderline as a "pre-crash" feature. We report it separately.
- **The simplified features alone don't help;** they make the model simpler without losing anything.

## Recall-focused check

A cutoff was picked on 2025 to catch about 75% of injuries. On 2026, the direction + movement random forest catches **91% of injuries while flagging 57% of crashes**, with precision 15%. The current features need to flag 71% of crashes to catch about 90%, with precision 12%. Full numbers are in `results/feature_experiments/feature_set_results.csv`.

## Limitations

- Only 79 injuries in the test set, so ranges are wide. Differences of a few points are within noise.
- Contact areas describe the crash itself, but they are reported after the crash. Direction of impact is a reasonable "at the moment of crash" feature; the number of impact points is less clearly so.
- This is an experiment script. Direction of impact + other vehicle's movement has since been added to the main models: the feature code now lives in `scripts/injury_features.py` (used by this script too), and results are in `docs/injury_models_nov.md`.

## File locations
Code: `scripts/feature_experiments.py`  
Results: `results/feature_experiments/feature_set_results.csv`  
Chart: `docs/figures/feature_experiments.png`
