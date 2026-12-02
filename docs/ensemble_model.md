# Ensemble Injury Model

After the November check-in, our TA said our features weren't informative enough, and that without Crash With our models were barely better than guessing. I worked on improving the injury model by finding better features, trying ensembling, picking a cutoff that focuses on recall, and doing more exploration on what is actually linked to injury.

- **New feature: occupancy.** I found that the "passengers belted" field also tells us whether anyone was inside the ADS vehicle. Both the archive and current files have a "No Passengers in Vehicle" answer, so I turned that into an Occupied feature.
- **Shared features.** I added Emily's direction of impact and other vehicle's movement features to the shared input prep, along with a grouped version of Crash With, so every model now uses them.
- **Dropped features.** I removed weather, wet surface, roadway type, model year and vehicle age from the models, since they either had no link to injury or didn't help the predictions.
- **New models.** I added gradient boosting and an ensemble, which averages the predictions of logistic regression, random forest and gradient boosting.
- **Recall cutoff.** I picked a cutoff on 2025 that catches 75% of injuries, then reported recall, precision and a confusion matrix on 2026.
- **Data exploration.** I ran chi-square tests on 2021–2025 to see which features are actually linked to injury.

## How I Made Choices

I made every choice (features, models, settings and the cutoff) using only the validation years, never the 2026 test set. I did this because if I tried a bunch of ideas and kept whatever scored best on 2026, the score would look better than the model really is. The test set would basically be helping choose the model.

I also didn't want my choices to depend on just one year, since 2025 only has 101 injury crashes. So I checked every option on two validation years: training on 2021–2023 and checking on 2024, and training on 2021–2024 and checking on 2025. Once everything was chosen, I retrained the final models on 2021–2025 and scored them on 2026 one time.

## Results (2026 test set, 850 crashes, 79 injuries)

| Model | Crash With | PR-AUC (95% range) | ROC-AUC |
|---|---|---|---|
| Guessing | – | 0.09 | 0.50 |
| Old features, logistic regression | with | 0.18 (0.12–0.26) | 0.65 |
| Old features, XGBoost | with | 0.18 (0.13–0.26) | 0.66 |
| Logistic regression | with | 0.27 (0.20–0.35) | 0.81 |
| Random forest | with | 0.37 (0.28–0.48) | 0.85 |
| Gradient boosting | with | 0.33 (0.25–0.42) | 0.84 |
| **Ensemble (average of 3)** | with | **0.35 (0.26–0.46)** | 0.84 |
| Old features, best model | without | 0.11 (0.09–0.15) | 0.59 |
| Logistic regression | without | 0.21 (0.16–0.28) | 0.77 |
| Random forest | without | 0.27 (0.20–0.37) | 0.81 |
| Gradient boosting | without | 0.24 (0.18–0.32) | 0.79 |
| **Ensemble (average of 3)** | without | **0.27 (0.20–0.36)** | 0.80 |

![Precision-recall curves](figures/ensemble_pr_curves.png)

- **PR-AUC roughly doubled.** It went from 0.18 to 0.35 with Crash With, and from 0.11 to 0.27 without it. The new 95% ranges don't overlap with the old ones, so this isn't just noise from the small test set.
- **We met our goal.** Without Crash With, the ensemble beats guessing by 0.17, which is well past the +0.10 target we set in the proposal.
- **Why the ensemble and not random forest?** Random forest actually scored highest on 2026 (0.37), but it wasn't the best on either validation year. If I switched to it now, I'd be picking the model based on the test score, which is exactly what I was trying to avoid. The ensemble was close to the best model every year, so it's the safer choice.

## Recall Cutoff and Confusion Matrix

Since only about 10% of crashes involve an injury, a cutoff of 0.5 doesn't make sense. Our TA also pointed out that recall matters more here, since missing an injury crash is worse than flagging a crash that turns out fine. So I picked the cutoff on 2025 that catches 75% of injuries, then used that same cutoff on 2026.

![Confusion matrix](figures/ensemble_confusion_matrix.png)

| Model | Injuries caught (recall) | Crashes flagged | Precision |
|---|---|---|---|
| Old features (Emily's recall check) | about 90% | 71% | 12% |
| Ensemble, with Crash With | 71 of 79 (90%) | 37% | 22% |
| Ensemble, without Crash With | 69 of 79 (87%) | 43% | 19% |

To catch about 90% of injuries, the old features had to flag 71% of all crashes, which isn't very useful. The new model catches the same share while flagging only 37%, so about half as many crashes.

## What Is Linked to Injury (2021–2025)

Before adding features, I wanted to know which ones are actually linked to injury. I ran a chi-square test for each feature and measured how strong the link is (0 means no link, 1 means a perfect link). I only used 2021–2025 so the test set stayed untouched.

| Feature | Link strength | Injury rate range |
|---|---|---|
| Crash With group | 0.24 | 3% (big vehicle) to 46% (person) |
| Occupied | 0.19 | 3% (empty) to 15% (occupied) |
| Other vehicle's movement | 0.17 | 3% (backing) to 15% (stopped) |
| Pre-crash movement | 0.12 | 5% (parked) to 21% (other) |
| Roadway type | 0.10 | 3% (parking lot) to 13% (intersection) |
| Weather - Rain | 0.02 (not significant) | same value in 96% of crashes |
| Wet surface | 0.01 (not significant) | same value in 95% of crashes |

- **Occupancy matters most in car crashes.** When the ADS vehicle hit a car, the injury rate was 2.5% if it was empty and 15.5% if someone was inside. This makes sense: if nobody is in the robotaxi, the only people who can get hurt are in the other vehicle. Crashes with pedestrians or cyclists are high either way (38–49%), since the person outside is the one at risk.
- **Weather has no link to injury.** Most of our crashes happen in California, Arizona and Texas, where the weather is pretty stable. 96% of crashes happened without rain, so the weather columns are almost always the same value and can't tell crashes apart. This is what our TA suspected.
- **Vehicle age looks linked, but it's misleading.** Older vehicles mostly belong to companies other than Waymo, so vehicle age is really just telling the model which company it is. It also didn't help predictions on either validation year, so I left it out.

## Feature Importance

![Feature importance](figures/ensemble_feature_importance.png)

I measured feature importance by shuffling one feature at a time and seeing how much PR-AUC drops. I used gradient boosting trained on 2021–2024 and measured it on 2025. The model relies on three features the most: whether the other vehicle's front was hit (meaning it drove into the ADS vehicle), Crash With group, and occupancy. Everything else adds very little.

## Takeaways

The biggest improvement came from giving the model information it didn't have, not from using fancier models. Occupancy and how the crash happened explain a lot that Crash With can't, especially in car-vs-car crashes, which make up most of our data. Before, a crash where a car bumped an empty robotaxi looked the same to the model as one where a car hit a robotaxi with passengers inside.

Ensembling helped a little, but its main benefit was being consistent. The best single model changed from year to year (gradient boosting on both validation years, random forest on 2026), while the ensemble stayed close to the best every time.

## Other Ideas I Tried

After getting the ensemble working, I tried several more ideas to see if I could push it further. I compared each one against the current ensemble on the same two validation years. Before running anything, I set a rule: I would only use an idea if it beat the current ensemble on both years. I'm showing the 2026 scores so everything is transparent, but I didn't use them to decide.

| Idea | With Crash With (2024 / 2025 / 2026) | Without Crash With (2024 / 2025 / 2026) |
|---|---|---|
| **Current ensemble (average of 3)** | **0.30 / 0.26 / 0.35** | **0.23 / 0.19 / 0.27** |
| Stacking (logistic regression on top of the 3 models) | 0.30 / 0.27 / 0.33 | 0.24 / 0.20 / 0.28 |
| Logistic + linear regression → random forest | 0.30 / 0.24 / 0.31 | 0.17 / 0.15 / 0.22 |
| Weight recent years more (×1.5 per year) | 0.30 / 0.26 / 0.31 | 0.20 / 0.19 / 0.27 |
| Weight recent years more (×2 per year) | 0.32 / 0.25 / 0.30 | 0.20 / 0.19 / 0.27 |
| Train on the last 2 years only | 0.32 / 0.24 / 0.30 | 0.23 / 0.20 / 0.25 |
| Monotonic constraints in gradient boosting | 0.29 / 0.26 / 0.34 | 0.21 / 0.20 / 0.27 |
| Separate models for empty and occupied vehicles | 0.31 / 0.25 / 0.38 | 0.23 / 0.19 / 0.30 |
| Add narrative text from before the crash | 0.31 / 0.27 / 0.32 | 0.22 / 0.23 / 0.28 |
| Add time of day (Matthew's feature) | 0.29 / 0.26 / 0.39 | 0.19 / 0.19 / 0.29 |
| Add seat-belt status (Matthew's feature) | 0.31 / 0.24 / 0.33 | 0.22 / 0.19 / 0.27 |
| Add time of day + seat-belt status | 0.31 / 0.24 / 0.39 | 0.21 / 0.18 / 0.30 |

None of these ended up beating the simple average, so I kept it.

- **Stacking.** Instead of averaging the three models, stacking trains another model on top to learn how to combine them. Without Crash With, it was about 0.01 better every year, but with Crash With it wasn't. A gain that small is within noise, and an average is easier to explain, so I didn't switch.
- **Logistic + linear regression → random forest.** This did worse. Logistic and linear regression rank crashes almost the same way (rank correlation of 0.81–0.97), so the random forest on top was basically combining the same opinion twice. A random forest on top also overfits when there are so few injury crashes to learn from.
- **Weighting recent years.** I expected this to help, since the fleet changed a lot. Waymo went from under half of crashes in 2021–2023 to 83–88% from 2024 on. But giving recent years more weight made things slightly worse, which tells me the older crashes still teach the model something useful.
- **Monotonic constraints.** These force gradient boosting to follow common sense, for example that being occupied can only raise the injury risk. It didn't change much.
- **Separate models for empty and occupied vehicles.** This scored the highest on 2026 (0.38), which was tempting. But it lost on 2025, so picking it would have meant choosing by test score again.
- **Seat-belt status.** Its signal comes from the "No passengers" answer (3% injury rate). Belted (15%) and not belted (12%) barely differ. In Matthew's feature experiments it helped a lot compared with feature sets that didn't have occupancy, but it's the same signal as my Occupied feature, so it doesn't add anything new.
- **Time of day.** This looked great on 2026 (0.39), but it was worse on both validation years. Injury rates are also flat across the day (9–11%), so I think it just got lucky on the test set.
- **Narrative text.** The crash narratives are tricky because they often describe the injuries. Crashes whose narrative mentions injury words have a 34% injury rate, compared to 2% for the rest, so using the raw text would basically give the model the answer. To avoid this, I only kept the sentences before the first "made contact" sentence, and removed any sentence with outcome words like injury, police, towed or airbag. After filtering, no outcome words were left. With Crash With it passed my rule, but only by about 0.01, and the words it relied on most were company names like "zoox" and "cruise". That means it was mostly learning which company wrote the report, which won't hold up as fleets change (Cruise stopped operating in 2023). So I didn't use it.

## Struggles / Limitations

- **Small test set.** There are only 79 injuries in the 2026 test set, so the 95% ranges are wide. A difference of a few points between models is within noise.
- **When are these features known?** Contact areas and occupancy are filled out after the crash, but they describe the crash and the vehicle at the moment it happened, not what happened to the people. I think that makes them fair to use, but it's worth being upfront about.
- **What occupancy really means.** The injury label counts people in both vehicles, so occupancy works partly because an empty robotaxi has fewer people who can get hurt. That's a real pattern, but it doesn't say anything about how safely the car drove.
- **XGBoost results need a rerun.** `train_models.py` now uses the new features automatically, but it needs to be rerun on a computer with XGBoost installed to update `results/models/model_results.csv` and `docs/models.md`.

## File Locations

Code: `scripts/prepare_ads_model.py`, `scripts/model_features.py` (shared features), `scripts/ensemble_injury_model.py` (models), `scripts/compare_model_ideas.py` (other ideas), `scripts/eda_injury_correlations.py` (EDA)  
Results: `results/models/ensemble_model_results.csv`, `results/models/ensemble_feature_importance.csv`, `results/models/model_idea_comparison.csv`, `results/injury_rates/injury_correlations.csv`, `results/injury_rates/injury_by_partner_and_occupancy.csv`  
Charts: `docs/figures/ensemble_pr_curves.png`, `docs/figures/ensemble_confusion_matrix.png`, `docs/figures/ensemble_feature_importance.png`
