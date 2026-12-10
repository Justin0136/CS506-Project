# What Makes Automated-Vehicle Crashes Severe?
### Predicting injury outcomes in automated driving system (ADS) crashes, and comparing ADS vs. Level 2 ADAS crash conditions, using NHTSA Standing General Order data

**Team:** Emily Xu (emilyxu@bu.edu), Justin Shi (shij@bu.edu), Yangkai Zhou (kkzhou27@bu.edu), Matthew Chen (mdc260@bu.edu)  
**Course:** CS 506, Fall 2026  
**Presentation video:** https://youtu.be/E_jrQdx1AEk  
**Interactive results site:** https://logan-yk.github.io/cs506-crash-visualization/

---

## 1. How to Build and Run

Makefile:
```
make help        - View available commands
make install     - Install Python dependencies
make clean-data  - Clean and combine raw ADS datasets (current + archive)
make prepare     - Create train/validation/test splits
make build       - Run cleaning and data preparation
make train       - Build data and train the main models
make test        - Run automated tests (using pytest)
make level2      - Run level 2 workflow (cleaning and modeling)
make all         - Run the complete project workflow (including scripts used to generate graphs in the readme)
```
- From the repository root, run `make all` with GNU Make and Python 3.12. The four source CSVs are bundled in `data/raw/`. For just the ADS ensemble workflow, run `make install` and `make train`.
- The archived comparison charts in Section 7.3 were made with the earlier 600-row Level 2 dataset. The current workflow regenerates the overall crash-partner charts using 4,669 Level 2 reports. Plots grouped by injury outcome use reports with a known label.

- **Supported environment:** The GitHub Actions continuous integration environment uses Python 3.12 on a GitHub-hosted Ubuntu runner, using the dependencies listed in requirements.txt. For historical experiment scores, use the Python and package versions in that experiment's `run_info.json` where available.
- **Tests:** Run `make test` from the repository root after `make install`. To run one test file, use `python -m pytest tests/test_injury_models.py -v`.
  - `tests/test_model_features.py` checks preprocessing with missing data and unseen categories, the Crash With ablation, and exclusion of labels and identifiers from model inputs.
  - `tests/test_prepare_ads_model_integration.py` checks the latest report version, occupancy and impact features, speed and crash-partner bins, and temporal splits using synthetic data.
  - `tests/test_injury_models.py` checks the feature configurations and raw-report joins used in the injury experiments, cutoff behavior for tied scores, and counts and injury totals for the bundled ADS splits.
- **GitHub Actions**
  - GitHub Actions automatically runs the test suite whenever code is pushed or a pull request is opened. Tests can also be started manually through the GitHub Actions tab.
  - The workflow installs dependencies from requirements.txt and executes make test.
  - To view automated test results and execution logs, navigate to the Actions tab in this GitHub repository.
  - The CI workflow validates the automated tests; it does not automatically run the full data preparation and model-training pipeline.


### Repository structure

| Folder | Contents |
|---|---|
| `data/raw/` | NHTSA SGO CSV files (ADS and Level 2, archive and current) |
| `data/processed/` | Cleaned crash tables and the train / validate / test splits |
| `scripts/` | Cleaning, feature, EDA and modeling scripts |
| `results/` | Result tables (CSV) written by the scripts |
| `docs/figures/` | Charts used in this report |
| `docs/` | NHTSA data dictionaries and detailed notes for each part of the project |

### How to contribute

1. Create a branch from `main` for your change.
2. Run `make all` and `make test` before pushing, so results and tests stay up to date.
3. Open a pull request and ask a teammate to review it before merging.

---

## 2. Project Description

Robotaxi fleets, such as Waymo and Zoox, now operate commercially in several U.S. cities, and driver-assistance systems like Tesla Autopilot, GM Super Cruise and Ford BlueCruise are standard on millions of cars. Since 2021, NHTSA's **Standing General Order (SGO) 2021-01** has required manufacturers and operators to report crashes involving:

- **Automated Driving Systems (ADS):** SAE Levels 3-5, where the vehicle drives itself.
- **Level 2 Advanced Driver Assistance Systems (ADAS):** the system steers and controls speed, but a human must supervise.

This project uses these reports to study **what conditions are associated with injury when a driverless (ADS) vehicle crashes**, and whether crash patterns differ between driverless systems and human-supervised driver assistance.

**Framing note.** The SGO data contains *only crashes*. It does not include miles driven, so it cannot tell us whether one company or system is "safer" than another, or than human drivers. All results are **conditional on a crash having occurred**.

## 3. Goals and Outcome

| Goal | Measure | Outcome |
|---|---|---|
| **Primary:** predict whether a reported ADS crash resulted in an injury, using only conditions known before or at the moment of the crash | PR-AUC at least **0.10 above the baseline**, in the version **without** the crash-partner feature (Crash With) | **Met.** See Sections 8 and 9 |
| **Secondary:** determine whether crash conditions differ between ADS and Level 2 vehicles | A classifier predicting ADS vs. Level 2 from crash conditions, well above chance | **Met.** see Section 8.7 |

- **ADS crashes only for the injury model.** A Level 2 crash is only reportable if it involves a vulnerable road user, a fatality, an airbag deployment or a hospital transport, so its injury label is largely set by the reporting rules. About 78-88% of Level 2 reports also list injury severity as "Unknown," compared with under 4% of ADS reports.
- **Target:** 1 if the highest alleged injury severity is minor, moderate, serious or fatal; 0 if no injury or property damage only. Reports with unknown severity are excluded. About 10% of ADS crashes are injuries.
- **Crash-partner ablation.** Hitting a pedestrian or cyclist is both a reporting trigger and an obvious predictor of injury, so every injury model is reported **with and without** Crash With.

---

## 4. Data Collection

| Source | What it provides |
|---|---|
| **NHTSA SGO 2021-01 incident reports** ([nhtsa.gov](https://www.nhtsa.gov/laws-regulations/standing-general-order-crash-reporting)) | One row per crash report: date (month and year), city and state, operator, roadway, weather, pre-crash movement and speed, crash partner, contact areas, injury severity |
| **NHTSA SGO data element definitions** (`docs/data_dictionary_archive.pdf`, `docs/data_dictionary_current.pdf`) | Field definitions and the schema change in June 2025 |

- **Files used:** `ADS_archive.csv`, `ADS_current.csv`, `ADAS_archive.csv`, `ADAS_current.csv`. NHTSA splits reports into an archive (before June 16, 2025) and a current release, with different columns.
- **Snapshot:** reports from July 2021 to August 2026, frozen so results are reproducible.
- **Scale:** about 3,800 ADS and 6,300 Level 2 reports before deduplication; 2,878 distinct ADS crashes after cleaning.
- Data acquisition: The raw datasets are downloaded manually from the NHTSA Standing General Order Crash Reporting page. Place the downloaded CSV files in data/raw/ using their original filenames:
  - ADS_archive.csv
  - ADS_current.csv
  - ADAS_archive.csv
  - ADAS_current.csv
- The Makefile does not automate data downloads. Once the raw files are in place, make clean-data runs the ADS data cleaning script.

## 5. Data Cleaning

**ADS crashes** (`scripts/clean_ads.py` → `data/processed/ads_model.csv`):
- Kept reports where the engaged system was ADS, and the latest version of each Report ID.
- Collapsed reports of the same crash using NHTSA's Same Incident ID, preferring reports with known injury and more complete fields. One crash with contradictory injury labels was removed.
- Mapped the archive and current schemas to common weather, road-surface and injury columns. The two files word some answers differently, for example the current file splits injury severity by whether the person went to the hospital, so we mapped both to the same values.
- **Injury label:** we turned injury severity into a yes/no label: 1 for minor, moderate, serious or fatal, and 0 for no injury or property damage only. We dropped reports with unknown severity, since there's no way to know which label they belong to.
- Excluded post-crash fields (airbag deployment, towing) and the narrative text from the model inputs, since they encode the outcome.
- Result: 2,878 crashes, 281 with an injury (9.8%). Full notes: `docs/ads_cleaning.md`.

**Train / validate / test split** (`scripts/prepare_ads_model.py`): train on 2021-2024 (1,017 crashes, 101 injuries), validate on 2025 (1,011 crashes, 101 injuries), test on 2026 Jan-Aug (850 crashes, 79 injuries). No crash appears in more than one split, and the injury rate is about 10% in each. We split by year instead of randomly so the models are always tested on crashes that happened after the ones they learned from. This is closer to how the model would actually be used, which is predicting future crashes. The same script also joins extra columns from the raw files by Report ID and builds the engineered features in Section 6. Full notes: `docs/model_input_prep.md`.

**Level 2 crashes:** (`scripts/lv2cleaning.py` → `data/processed/level2_model.csv`)
- Level 2 cleans similarly to ADS, with deduplication, collapsed weather data, and yes/no injury labels. See ADS crashes section for information.
- Additional level 2 cleaning:
  - Some Level 2 reports have a blank Same Incident ID. Grouping by incident ID would wrongly merge them into one crash, so these reports were kept separately.
  - Removed incidents whose reports gave contradictory injury labels, and checked that Level 2 values are valid.

## 6. Feature Extraction

All features come from columns in the SGO reports. SV = subject vehicle (the automated vehicle); CP = crash partner (what it hit).

| Feature | Built from | Notes |
|---|---|---|
| Crash With, grouped Crash With | `Crash With` | Grouped into person, motorcycle, car, big vehicle, object, other |
| SV pre-crash movement, speed, speed group, stopped flag | `SV Pre-Crash Movement`, `SV Precrash Speed (MPH)` | Most ADS crashes happen at 0 mph |
| **Direction of impact** | `SV Contact Area - …`, `CP Contact Area - …` | Front, rear and side flags for each vehicle, plus head-on (both fronts hit), side impact and rear-ended while stopped |
| **Other vehicle's movement** | `CP Pre-Crash Movement` | What the crash partner was doing just before the crash (going straight, backing, parked, …) |
| **Occupancy** | `SV Were All Passengers Belted?` (archive), `Were All Passengers Belted?` (current) | 1 if anyone was inside the ADS vehicle, 0 if the report says there were no passengers. Both files have a "no passengers" answer, just worded differently |
| Time of day, seat-belt status | `Incident Time (24:00)`, passengers-belted field | Time of day binned into morning rush(7am-9:59am), midday (10am-3:59pm), evening rush (4pm-7:59pm), and night (8pm-6:59am); Categorized seatbelt status as all seatbelts on, 1 or more seatbelts off, or no passengers |

- **Dropped:** weather, wet surface, model year and vehicle age showed little or no link to injury and did not improve predictions.
- **Final feature list** (`scripts/model_features.py`, used by all injury models):
  - *Categorical:* grouped Crash With, SV pre-crash movement, other vehicle's movement, speed group
  - *Numeric:* occupancy, stopped flag, front/rear/side hit for each vehicle, head-on, side impact, rear-ended while stopped
- We fill missing categories with "Unknown" and group categories with fewer than 10 crashes, so the model can't build rules around just a handful of crashes. The encoding is fitted inside each model's pipeline, so it only ever learns from training data. We left incident year out as a feature, since every 2026 crash would have a year the model never saw during training.

---

## 7. Data Visualization

### 7.1 Injury rate by crash condition

![ADS injury rate by condition](docs/figures/injury_rates.png)

Share of ADS crashes with an injury, by condition (2,878 crashes; groups under 30 crashes left out). The dashed line is the overall rate, 9.8%.

- **Crash partner is the strongest signal:** cyclist 41% and motorcycle 26%, compared with about 10-11% for cars, SUVs and vans, and 1-3% for buses and heavy trucks.
- **Road type:** intersection 12%, street 10%, parking lot 2%.
- **Speed:** 55% of crashes happen at 0 mph (the ADS vehicle was stopped), with a 9% injury rate. The rate peaks at 11-25 mph (13%).
- **Weather barely matters:** clear 10%, cloudy 8%, rain 7%. Most crashes are in California, Arizona and Texas, where weather varies little.
- Apart from crash partner, these conditions vary by only a few points, which suggested that predicting injury without Crash With would be hard (Section 8.2).

Code: `scripts/eda_injury_rates.py` · Table: `results/injury_rates/injury_rates.csv`

### 7.2 Time trends

We counted monthly SGO crash reports and distinct crashes for ADS and Level 2 ADAS from July 2021 through August 2026. We kept the latest version of each Report ID after filtering for the engaged system, then grouped reports sharing a Same Incident ID within each release file.

![Monthly unique ADS and Level 2 ADAS crashes](docs/figures/monthly_crash_counts.png)

- Comparing January-July 2025 with the same months in 2026, distinct reported crashes rose from **575 to 853 for ADS** and from **615 to 1,294 for Level 2 ADAS**. August 2026 is shaded because additional reports can arrive later.
- Multiple reports per crash were common for early ADS data. In July-December 2021, **122 ADS reports represented 69 crashes**. Level 2 report and crash counts were much closer throughout the snapshot.
- The June 2025 reporting-rule change coincides with a dip in ADS counts. Reporting rules and fleet exposure affect these counts, and the data provide no mileage denominator for comparing safety over time.

[Monthly report chart](docs/figures/monthly_report_counts.png) · [Report counts](results/time_trends/monthly_report_counts.csv) · [Crash counts](results/time_trends/monthly_crash_counts.csv) · [Methods and checks](docs/time_trends.md) · [Code](scripts/eda_time_trends.py)

### 7.3 ADS vs. Level 2 crash conditions

After data cleaning, we counted and compared features for ADS and Level 2, and also served to help understand which features may be the most useful for our model later in the project's timeline. To illustrate this, we will look at the Crash With feature, which turned out to be a crucial feature for our initial model. For each feature there is a "counts" graph which is the raw counts, and a "normalized" graph which normalizes each value to account for data size (ADS n = 2878 vs Level 2 n = 600). We then also split each feature by injury label to see if that feature is useful at predicting injury.

![normalized CW](results/lvl2-plots/crashed_with_normalized.png)
- This is the normalized graph comparing ADS and level 2 on the Crash With feature. The x axis is the labels, and the y axis are the percentages of each dataset containing that label.
- Large visual differences in reporting rates for labels such as "Animal", "Other fixed object", "Passenger Car", and "SUV" suggest that we are able to understand reporting differences between ADS and level 2. See section 8.7 for more information.

![Injury normalized CW](results/lvl2-plots/normalized_injury_crash_with_comparison.png)
![No injury normalized CW](results/lvl2-plots/normalized_no_injury_crash_with_comparison.png)
- These are the normalized graphs, but with each dataset split by injury label. 
- We again see that ADS and level 2 have distinct Crash With patterns, but by splitting on injury label (injury = 1, no injury = 0) we now see that Crash With is also an informative feature for predicting injury label. 
- Looking at the ADS side, reports involving a non-motorist or another passenger car were much more likely to result in an injury, while reports involving larger vehicles such as a bus or heavy truck resulted in a greater amount of no-injury labels.
- For graphs on other features such as roadway type (informative feature) and weather (uninformative feature) take a look at results/lvl2-plots.

Code: `scripts/crash_with_comparisons.py`, `scripts/crash_with_injury.py`

### 7.4 ADS injury rate over time

Among **2,928 distinct reported ADS crashes**, **2,878** had a known, consistent injury outcome, and **281 of those involved an alleged injury (9.8%)**. We excluded 49 crashes with unknown outcomes and one with conflicting reports from the injury-rate denominator. The figures show Wilson 95% confidence intervals.

![ADS injury proportion by incident year with Wilson 95% confidence intervals](docs/figures/injury_rate_by_incident_year.png)

- **Incident year.** The injury proportion was **13.2% in 2022** and **8.8-10.0% in 2024-2026**. The intervals overlap, and we did not run a formal trend test. The 2021 and 2026 observations cover partial years.
- **Vehicle model year.** The two largest groups, model years **2021 and 2024**, had similar proportions (**8.4% and 9.1%**). Model year describes the vehicle, and the reports do not identify the ADS software version.
- **Operator.** The pooled proportions were **8.9% for Waymo** and **13.0% for other known operators**. Waymo accounted for 83-88% of reported ADS crashes in each year from 2024 onward. These proportions describe reported crashes, and differences in deployment and reporting limit comparisons of fleet safety.

[Vehicle model year chart](docs/figures/injury_rate_by_model_year.png) · [Operator chart](docs/figures/injury_rate_waymo_vs_all.png) · [Results CSVs](results/time_trends/) · [Methods and checks](docs/injury_rate_trends.md) · [Code](scripts/eda_time_trends.py)

### 7.5 Interactive visualization

**Site:** https://logan-yk.github.io/cs506-crash-visualization/

The interactive site lets readers explore the project results in the browser ("crash partner" on the site means Crash With):
- **Final results:** the final ensemble and each model's 2026 PR-AUC, with and without Crash With.
- **Feature catalog:** the inputs and scores for every feature set tested.
- **Thresholds:** move the cutoff to see how many injuries are caught and how many crashes are flagged.
- **Crash data:** injury rates by crash partner, roadway type, speed, weather, occupancy, year and operator.
- **ADS vs. Level 2:** the report-source classifier results.

---

## 8. Modeling

### 8.1 Setup

- **Temporal split:** settings are picked on 2025 (the ensemble also checks 2024, Section 8.6), then each model is retrained on 2021-2025 and scored **once** on 2026. This mimics predicting future crashes as fleets and reporting rules change.
- **Class imbalance:** about 10% of crashes are injuries, so models use class weighting.
- **Metrics:**
  - **PR-AUC (main metric):** the area under the precision-recall curve. It measures how well the model ranks injury crashes above non-injury ones. Guessing scores the injury rate (0.09 on 2026).
  - **95% range:** the 2026 test set has only 79 injuries, so PR-AUC is reported with a range from resampling the test crashes.
  - **ROC-AUC:** the chance that a random injury crash is ranked above a random non-injury crash (0.5 = guessing).
  - **Recall and precision at a cutoff:** a cutoff is picked on 2025 to catch about 75% of injuries, then applied to 2026. Recall = share of injuries caught; precision = share of flagged crashes that were injuries. Missing an injury is worse than a false alarm, so recall matters most.
  - Plain accuracy is not used: always predicting "no injury" would be 90% accurate while learning nothing.

### 8.2 First models and the Crash With ablation

Baseline (always "no injury"), logistic regression, random forest and XGBoost, using crash partner, roadway type, pre-crash movement, speed, weather, wet surface, model year and vehicle age.

| Model (2026 test set) | Crash With | PR-AUC (95% range) | ROC-AUC |
|---|---|---|---|
| Baseline | either | 0.09 | 0.50 |
| Logistic regression | with | 0.18 (0.12-0.26) | 0.65 |
| Random forest | with | 0.16 (0.12-0.23) | 0.66 |
| XGBoost | with | 0.17 (0.12-0.26) | 0.66 |
| Logistic regression | without | 0.11 (0.09-0.15) | 0.57 |
| Random forest | without | 0.11 (0.09-0.15) | 0.59 |
| XGBoost | without | 0.11 (0.08-0.17) | 0.55 |

- **With Crash With,** the models roughly double the baseline (0.18 vs. 0.09). The three models are tied within their ranges; with about 200 injury crashes to learn from, extra model flexibility didn't help.
- **Without Crash With,** no model was reliably better than the baseline, so the +0.10 goal was **not met** with these features. Permutation importance showed Crash With dominating, while speed, model year and vehicle age didn't help.
- This matched the EDA (Section 7.1) and showed that better features, not more complex models, were needed.

![Precision-recall curves, original vs. new features](results/injury_models/figures/pr_curves_2026.png)

- **Original, no Crash With:** all three curves sit on the guessing line (dashed), so the original conditions alone carry almost no signal.
- **New features** (Section 8.3) lift the curves well above guessing, with and without Crash With.
- Dots mark the cutoff picked on 2025 to catch about 75% of injuries.

Code: `scripts/train_injury_models.py` ("Original" configurations) · Results: `results/injury_models/model_results.csv`

### 8.3 Feature engineering

New features were built from report columns the first models didn't use, and each set was tested with logistic regression and random forest (settings picked on 2025, retrained on 2021-2025, tested once on 2026).

![Feature experiments](docs/figures/feature_experiments.png)

| Feature set (no Crash With unless noted) | PR-AUC (95% range) |
|---|---|
| First models' features | 0.11 (0.09-0.15) |
| Simplified (speed groups, stopped flag, one bad-weather flag) | 0.12 (0.09-0.17) |
| + direction of impact | 0.18 (0.14-0.25) |
| + other vehicle's movement | 0.19 (0.14-0.26) |
| + context (Waymo, driverless, state) | 0.13 (0.10-0.18) |
| Direction of impact + other vehicle's movement | 0.20 (0.15-0.27) |
| Direction + movement + number of impact points | 0.24 (0.18-0.33) |
| Crash With only | 0.15 (0.11-0.22) |
| Direction + movement + Crash With | 0.25 (0.18-0.35) |

- **Direction of impact and the other vehicle's movement met the goal.** Without Crash With, PR-AUC rose from 0.11 to 0.20, which is +0.11 over the baseline. The low end of the new range (0.15) is above the old score.
- **How the crash happened predicts injury better than what was hit:** 0.20, compared with 0.15 for Crash With alone.
- **Why they work:** injury rates range from about 2-3% when the other vehicle was backing up or passing, to about 15% when it was going straight. Head-on crashes have a 17% injury rate, compared with about 9% for other crashes.
- **What didn't help:** simplified speed and weather features, Waymo, driverless and state.
- **Number of impact points** scores higher (0.24), but more areas hit partly means a more violent crash, so it is borderline as a pre-crash feature.
- **Recall check:** with the 2025 cutoff, direction + movement catches 91% of 2026 injuries while flagging 57% of crashes (precision 15%). The first models' features had to flag 71% of crashes to catch about 90% (precision 12%).
- The time-of-day and seat-belt rows in the chart are covered in Section 8.4.

Code: `scripts/feature_experiments.py` · Results: `results/feature_experiments/feature_set_results.csv`

### 8.4 Time of day, seat belts and XGBoost

To continue improving on our model, we went back to the original reports and added information about two more columns which encode for the time of day and whether or not all passengers had their seatbelt on (including if there were no passengers).

| Feature set (no Crash With unless noted) | PR-AUC (95% range) |
|---|---|
| Time of day | 0.12 (0.10-0.16) |
| Seat-belt status | 0.14 (0.11-0.17) |
| Time of day + seat-belt status | 0.18 (0.14-0.24) |
| Direction + movement + time + belt status | 0.29 (0.21-0.40) |
| Direction + movement + Crash With + time + belt status | 0.32 (0.23-0.42)|

- These two features were both important additions, as individually, they performed better than our initial model features (without Crash With), almost performed as well as Crash With only, and adding both with our best features so far (direction, movement, and crash with) created the best performing model so far at 0.32 (and 0.23 up from baseline).
- Since we grouped time of day into rush hour times and down times, we expected to see an improvement in predicting injury label due to higher rates of crashes during rush hour than at night. 
- We expected seatbelts to help our model perform better, since seatbelts are known to help prevent injuries during car crashes. Seatbelt status also encoded information about if anyone was in the car, and helps account for this feature here. 
- These predictions were done on our initial LR, RF, and XGB models. See more information in section 8.6.

Code: `scripts/feature_experiments.py` · Results: `results/feature_experiments/feature_set_results.csv`

**XGBoost**
- We tried XGBoost before, but it did not perform outstandingly well even with the addition of scaled class weight (since we have less injury positive labels than negative).
- We again ran XGBoost yielding the following results. 
  - Note: these curves were run again on our final feature set, but the structure is similar to what it was using the features at this time

![pr curves](docs/figures/pr_curves.png)

- XGBoost did not perform much better than logistic regression, but does have a distinctly different PR curve.
- Some internal tests showed that XGB had much better results on the training data vs the validation data:

![train vs valid](docs/figures/training_vs_validation_pr_auc.png)

- This suggests that XGB may be overfitting on the training data, and we tried changing some parameters such as reg_lambda and gamma, and testing more initialization options for learning rate, max_depth, and min_child_weight, but none helped the model perform better.
- Still very limited by the size of our dataset, especially the number of injuries, even with the scaled weighting for XGBoost.

Code: `scripts/train_models.py` · Results: `results/models/model_results.csv`

### 8.5 City and driver/operator type experiment

We added local time of day and seat-belt status to the direction-of-impact and crash-partner-movement feature set from Section 8.3. We then tested **City**, the full **Driver / Operator Type** field, and both together, each with and without **Crash With**. Logistic regression, random forest and XGBoost were fit for each of the six configurations (18 combinations).

Time of day was encoded as a cyclic hour and four six-hour periods. Seat-belt answers from the two reporting forms were mapped to four common categories. The design reused the team's ADS splits and Emily's preprocessing, and built the additional features from the latest raw report for each Report ID. We selected settings and the approximately 75% recall cutoff on 2025, then refit on 2021-2025 and evaluated on 2026.

| Model | Configuration selected by 2025 AP, in addition to the common features | 2026 PR-AUC (95% bootstrap interval) | Precision | Recall |
|---|---|---:|---:|---:|
| Logistic regression | City + Crash With | 0.329 (0.239-0.437) | 0.158 | 0.937 |
| Random forest | City + Crash With | 0.286 (0.219-0.382) | 0.163 | 0.924 |
| XGBoost | City + Driver + Crash With | 0.304 (0.229-0.415) | 0.151 | 0.937 |

![2026 average precision for the model selected on 2025 within each configuration](results/city_driver_experiments/ap_2026_best_model_per_config.png)

The best configuration **without Crash With** by 2025 AP was City with XGBoost. It scored **0.248** on 2026, compared with **0.093** for the constant-score baseline. Across all 18 combinations, the frozen cutoff caught **87-98%** of 2026 injuries while flagging **48-61%** of crashes, giving **14-18% precision**. The intervals overlap, and the experiment compares feature combinations on a 2026 set the team had already examined.

[Full experiment](results/city_driver_experiments/city_driver_experiments.md) · [All configurations chart](results/city_driver_experiments/ap_2026_all_models.png) · [Results CSV](results/city_driver_experiments/model_results.csv) · [Training script](scripts/city_driver_experiments.py)

### 8.6 Occupancy and the ensemble model

Building on Section 8.3, we added occupancy, removed the features that didn't help, and combined three models into an ensemble.

We made every choice (features, models, settings and the cutoff) using only the validation years, never the 2026 test set. We did this because if we tried a bunch of ideas and kept whatever scored best on 2026, the score would look better than the model really is. We also didn't want our choices to depend on just one year, since 2025 only has 101 injury crashes. So we checked every option on two years: training on 2021-2023 and checking on 2024, and training on 2021-2024 and checking on 2025. Once everything was chosen, we retrained the final models on 2021-2025 and scored them on 2026 one time.

**Occupancy.** We found that the passengers-belted field also tells us whether anyone was inside the ADS vehicle. In 2021-2025, crashes with no one inside had a 3% injury rate, compared to 15% when the vehicle was occupied, and about 40% of crashes had no one inside. It matters most in car crashes: when the ADS vehicle hit a car, the injury rate was 2.5% if it was empty and 15.5% if someone was inside. This makes sense, because if nobody is in the robotaxi, the only people who can get hurt are in the other vehicle. Crashes with pedestrians or cyclists are high either way (38-49%), since the person outside is the one at risk.

**What is linked to injury.** Before adding features, we wanted to know which ones are actually linked to injury, so we ran a chi-square test on 2021-2025 for each one. The strongest links were grouped Crash With, occupancy and the other vehicle's movement. Rain and wet surface had no significant link (p = 0.48 and 0.83). Most of our crashes happen in California, Arizona and Texas, where the weather is pretty stable, so each weather column has the same value in about 95% of crashes and can't tell crashes apart. That's why we dropped weather.

**Ensemble.** We used logistic regression, random forest and gradient boosting (scikit-learn's histogram-based version), each with class weighting, since only about 10% of crashes have an injury. The ensemble averages each model's ranking of the crashes. We averaged rankings instead of probabilities because the three models put their probabilities on different scales, and this way each model counts equally.

| Model (2026 test set) | Crash With | PR-AUC (95% range) | ROC-AUC |
|---|---|---|---|
| Baseline | either | 0.09 | 0.50 |
| Logistic regression | with | 0.27 (0.20-0.35) | 0.81 |
| Random forest | with | 0.37 (0.28-0.48) | 0.85 |
| Gradient boosting | with | 0.33 (0.25-0.42) | 0.84 |
| **Ensemble (average of 3)** | with | **0.35 (0.26-0.46)** | 0.84 |
| Logistic regression | without | 0.21 (0.16-0.28) | 0.77 |
| Random forest | without | 0.27 (0.20-0.37) | 0.81 |
| Gradient boosting | without | 0.24 (0.18-0.32) | 0.79 |
| **Ensemble (average of 3)** | without | **0.27 (0.20-0.36)** | 0.80 |

![Precision-recall curves](docs/figures/ensemble_pr_curves.png)

- **PR-AUC roughly doubled** compared to the first models in Section 8.2: 0.18 to 0.35 with Crash With, and 0.11 to 0.27 without it. The new ranges don't overlap with the old ones, so this isn't just noise from the small test set.
- **Why the ensemble and not random forest?** Random forest actually scored highest on 2026 (0.37), but it wasn't the best on either validation year. If we switched to it, we'd be picking the model based on the test score, which is exactly what we were trying to avoid. The ensemble was close to the best single model every year, so it's the safer choice.
- **Feature importance.** We shuffled one feature at a time and measured how much PR-AUC dropped, using gradient boosting trained on 2021-2024 and measured on 2025. The model relies most on whether the other vehicle's front was hit (meaning it drove into the ADS vehicle), grouped Crash With, and occupancy.

**Other ideas we tried.** We compared each one against the ensemble on both validation years. Before running anything, we set a rule: we would only use an idea if it beat the ensemble on both years. None of them did by a meaningful margin:
- **Stacking.** Instead of averaging, stacking trains another model on top to learn how to combine them. A random forest on top of logistic and linear regression actually did worse. Logistic and linear regression rank crashes almost the same way, so the random forest was basically combining the same opinion twice, and it overfit with so few injury crashes.
- **Weighting recent years.** We expected this to help, since Waymo went from under half of crashes in 2021-2023 to 83-88% from 2024 on. But it made things slightly worse, which suggests the older crashes still teach the model something useful.
- **Monotonic constraints and separate models for empty and occupied vehicles.** Neither improved on both validation years.
- **Time of day and seat-belt status** (Matthew's features). Time of day looked great on 2026 but was worse on both validation years, so it likely just got lucky on the test set. Seat-belt status carries the same signal as occupancy (belted 15% vs. not belted 12%), so it doesn't add anything new.
- **Narrative text.** The narratives often describe the injuries, so using the raw text would basically give the model the answer. We only kept the text from before the crash and removed any sentence with outcome words (injury, police, towed, airbag, …). Even then, it mostly learned company names instead of crash conditions, so we didn't use it.

Code: `scripts/ensemble_injury_model.py` (models), `scripts/compare_model_ideas.py` (other ideas), `scripts/eda_injury_correlations.py` (chi-square tests) · Results: `results/models/ensemble_model_results.csv`, `results/models/model_idea_comparison.csv`, `results/injury_rates/injury_correlations.csv` · Details: `docs/ensemble_model.md`

### 8.7 ADS vs. Level 2 classifier

As a secondary goal, we wanted to build a model to distinguish between ADS and level 2 reports. This would allow us to further understand reporting biases between the two systems. Since these models are not dependent on injury label, we also added back in unknown injury label valued rows from the level 2 raw data (injury was not used as a feature). These additions took us from n = 600 to n = 4669 rows for level 2, to become more comparable with ADS where n = 2878.

| Model | Validation Macro-F1 (with Crash With) | Validation Macro-F1 (without Crash With) |
|---|---|---|
| Majority baseline | 0.3820 | 0.3820 |
| Logistic Regression | 0.9253 |0.9191 |
| Random Forest | **0.9339** | **0.9260** |
| Extra Trees | 0.9200 | 0.9117 |

- We tested logistic regression, random forest, and extra trees against a majority baseline, evaluating which model to use based on the Macro-F1 of the validation set. Random forest performed the best both with and without Crash With.
- Data on the test set:

| Model | Crash With | PR-AUC (95% range) | ROC-AUC | Macro-F1 |
|---|---|---|---|---|
| Random Forest | with | 0.992 (0.990-0.995) | 0.987 | 0.936 |
| Random Forest | without | 0.991 (0.988-0.994) | 0.985 | 0.933 |

- To ensure that we had relevant features we also looked at each feature's importance by shuffling them out individually:

![feature importance](docs/figures/lv2_ads_rf_feature_importance.png)

- From the feature importance figure, the model is learning from the roadway type, the crash with partner, the type of pre-crash movement, and the pre-crash speed.
- These results match with our initial data exploration in section 7.3, where we were able to see differences in label frequencies between ADS and level 2.
- With a PR-AUC of 0.991, we can conclude that we were able to distinguish between ADS and level 2 crash reports.

Code: `scripts/lv2_ads_classifier.py` · Results: `results/models/lv2_ads_model_results.csv`, `results/models/lv2_ads_validation_comparison.csv`, `lv2_ads_rf_feature_importance.csv`, `lv2_ads_test_classification_reports.csv`

---

## 9. Results

**Final injury model:** the ensemble from Section 8.6 (average of logistic regression, random forest and gradient boosting), scored once on the 2026 test set (850 crashes, 79 injuries).

| | With Crash With | Without Crash With |
|---|---|---|
| PR-AUC (95% range) | 0.35 (0.26-0.46) | 0.27 (0.20-0.36) |
| ROC-AUC | 0.84 | 0.80 |
| Injuries caught (recall) | 71 of 79 (90%) | 69 of 79 (87%) |
| Crashes flagged | 37% | 43% |
| Precision | 22% | 19% |

![Confusion matrix](docs/figures/ensemble_confusion_matrix.png)

Since only about 10% of crashes involve an injury, a cutoff of 0.5 doesn't make sense, and missing an injury crash is worse than flagging one that turns out fine. So we picked the cutoff on 2025 that catches about 75% of injuries, then used that same cutoff on 2026. To catch about 90% of injuries, the first models' features had to flag 71% of all crashes, which isn't very useful. The final model catches the same share while flagging only 37%.

The model is a useful risk ranking, not a precise predictor: at the 90% catch rate, about 1 in 5 flagged crashes actually had an injury. It also only describes reported crashes, so it doesn't say which vehicles or companies are safer.

- **Primary goal met:** engineered features raised PR-AUC without Crash With from 0.11 to 0.20 (Section 8.3). The final ensemble reaches 0.27 without Crash With, +0.17 over the 0.09 baseline, and 0.35 with it (Section 8.6).
- **Secondary goal met:** our original features resulted in a model with a PR-AUC of 0.991 in predicting the source of a report between ADS and level 2. This indicates that there are reporting biases between the two datasets, and confirms our decision to focus primarily on ADS.

### Key findings

- **How a crash happens matters more than what is hit.** Adding the direction of impact and the other vehicle's movement raised PR-AUC to 0.20, higher than Crash With on its own (0.15, Section 8.3). The most important feature in the final model was whether the other vehicle's front was hit, meaning it drove into the ADS vehicle. Head-on crashes also stood out, with a 17% injury rate compared with about 9% for all other crashes.
- **Crashes with an empty vehicle rarely involve an injury.** About 40% of crashes happened with no one inside the ADS vehicle, and only 3% of those involved an injury, compared with 15% when the vehicle was occupied. The gap is largest in car-vs-car crashes (2.5% vs. 15.5%), which make up most of the data and are exactly where Crash With cannot separate crashes. This is expected: with no passengers, only the people in the other vehicle can be hurt.
- **Vulnerable road users face the highest risk.** 41% of crashes with cyclists and 26% of crashes with motorcycles involved an injury, while crashes with buses and heavy trucks rarely did (1-3%, Section 7.1). In our chi-square tests, no other feature had as strong a link to injury.
- **The model doesn't rely mainly on the crash-partner feature.** A natural concern was that the model would simply learn a reporting rule, since hitting a pedestrian or cyclist is itself a reason a crash is reported. Without Crash With, however, PR-AUC fell only from 0.35 to 0.27, ROC-AUC dropped only from 0.84 to 0.80, and recall stayed at 87%, so most of what the model learned comes from how the crash unfolded.
- **New information mattered more than model complexity.** Our first logistic regression, random forest and XGBoost models all scored between 0.16 and 0.18 (Section 8.2), so changing the model type did not help. PR-AUC doubled only after we added new features, and none of the later methods we tried (stacking, weighting recent years, narrative text) outperformed a simple average of three models. With about 200 injury crashes to learn from, this is consistent with what we would expect.
- **The improvement is consistent across years.** Every modeling decision was checked on both 2024 and 2025 before the model was scored on 2026, and the model improved in both years. On 2026, the version without Crash With scored 0.20-0.36 (95% range), entirely above the first models' 0.09-0.15.
- **Driving conditions have little effect on injury risk.** More than half of crashes happen while the ADS vehicle is stopped, and about 95% happen without rain or a wet road, so speed, weather and vehicle age shift injury rates by only a few points (Sections 7.1 and 8.6). In these crashes, who is involved and how they collide matter far more than the surrounding conditions.
- **Injury rates have remained stable as fleets have grown.** Although the number of reported crashes increased, the share involving an injury stayed between 8.8% and 10.0% from 2024 to 2026 (13.2% in 2022), and the two most common vehicle model years had nearly identical rates (8.4% and 9.1%). Waymo's reported crashes involved an injury less often than those of other operators (8.9% vs. 13.0%), although without mileage data this is not a safety ranking (Section 7.4).
- **ADS and Level 2 crashes occur under different conditions.** Our classifier distinguished the two almost perfectly (PR-AUC 0.99), mainly using road type, crash partner, pre-crash movement and speed (Section 8.7). This supports our decision to keep Level 2 crashes out of the injury model.

**Overall:** we can identify which reported ADS crashes are likely to involve an injury, and explain why. How the crash happened and whether anyone was on board matter much more than weather, speed or vehicle age, and a model built on these conditions catches 90% of injury crashes while flagging just over a third of all crashes.

## 10. Limitations

- **No exposure data.** Crash counts can't be turned into crash rates, so no conclusions are drawn about which system or company is safest.
- **Reporting bias.** ADS crashes are reportable even for property damage, while Level 2 crashes are reportable only if severe, so Level 2 results are always kept separate. Hitting a vulnerable road user is a reporting trigger for both, so Crash With is partly a selection effect.
- **Small test set.** Only 79 injuries in 2026 (January-August), so ranges are wide and differences of a few points are within noise.
- **When features are known.** Contact areas are filled in after the crash, but they describe how the crash happened, not what happened to the people. Number of impact points partly measures crash severity, so it is borderline.
- **Self-reported data.** Injury severity is *alleged* by the reporting company and may be incomplete or later revised. Some fields are redacted as confidential business information.
- **Narrow scope.** Findings apply to reported ADS crashes, which are mostly robotaxis on city streets, and don't generalize to Level 2 driver assistance.
- **Association, not cause.** Every finding is a pattern among reported crashes. For example, crashes where the other vehicle's front was hit have more injuries, but the model can't say that this *causes* injuries, and it can't say what would have prevented them.
- **Not a pre-crash warning system.** Contact areas and occupancy come from the crash report, so the model can only score a crash after it has been reported. It explains which reported crashes tend to involve injuries; it can't predict injuries before a crash happens.
- **Occupancy is not about driving safety.** An empty robotaxi has fewer people who can be hurt, so occupancy works partly for that simple reason. It says nothing about how safely the vehicle drove.
- **Who was hurt and how badly.** The injury label counts people in either vehicle, so we can't tell whether the passenger, the other driver or a pedestrian was hurt. Minor and fatal injuries share the same label, so the model doesn't predict severity.
- **Many false alarms.** The final model works as a risk ranking, not a precise predictor. Of the 850 crashes in 2026, it flagged 316 and caught 71 of the 79 injuries (90%), but the other 245 flagged crashes had no injury. That is still a large improvement over our first features, which had to flag about 600 crashes to catch the same share.
- **One company dominates the data.** Waymo is 83-88% of ADS crashes from 2024 on, and most crashes are in California, Arizona and Texas. The model may not carry over to other operators, to new cities, or to places with snow and heavy rain. Weather showed no link to injury here, but that may only be because there was so little bad weather in the data.
- **The 2026 test set was looked at more than once.** The final model was chosen using only 2024 and 2025, but several team experiments (Sections 8.3-8.5) also compared feature sets on 2026. The 2026 scores of those experiments may be slightly optimistic, which is why the final choice did not use them.
- **ADS vs. Level 2 classifier.** It uses a random split rather than a split by year, and Level 2 reports have far more "Unknown" values than ADS reports. Its high accuracy shows the two groups of *reports* look different, partly because of how each is filled in, not only because the vehicles crash in different conditions.

**What this project cannot tell us:** whether ADS vehicles are safer than human drivers or Level 2 systems, which company is safest, whether newer technology is safer, what causes injuries, or how to predict injuries before a crash.

---

## Changes Based on Feedback

- **Proposal:** made the injury model ADS-only and added the with/without Crash With comparison, because Level 2 injury labels are largely set by the reporting rules.
- **October check-in:** added time trends (incident year, model year, Waymo vs. others) to the secondary analysis.
- **November check-in:** the first features barely beat guessing without Crash With, so we engineered new features, tried ensembling, and picked a cutoff focused on catching injuries (recall).

---

## AI Use Disclosure

This project used Claude (Anthropic) as an assistant for:
- editing the proposal and this README, including checking that sections align with the project requirements;
- reviewing the NHTSA data dictionaries to identify relevant fields and schema differences.

All AI-assisted content was checked against primary sources (NHTSA documentation and data files) and by running the code.