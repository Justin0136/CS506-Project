# What Makes Automated-Vehicle Crashes Severe?
### Predicting injury outcomes in automated driving system (ADS) crashes, and comparing ADS vs. Level 2 ADAS crash conditions, using NHTSA Standing General Order data

**Team:** Emily Xu (emilyxu@bu.edu), Justin Shi (shij@bu.edu), Yangkai Zhou (kkzhou27@bu.edu), Matthew Chen (mdc260@bu.edu)  
**Course:** CS 506, Fall 2026  
**Presentation video:** *[YouTube link]*

---

## 1. How to Build and Run

> **TODO (Matthew):** Makefile commands, supported environment, and how to run the tests.

```
make install   # install dependencies from requirements.txt
make data      # get the raw NHTSA SGO files
make all       # clean the data, build features, train models, make all charts
make test      # run the tests
```

- **Supported environment:** *[e.g. Python 3.10+ on macOS and Linux - to confirm]*
- **Tests:** *[what the tests check, and the GitHub Actions workflow that runs them on every push]*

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
| **Secondary:** determine whether crash conditions differ between ADS and Level 2 vehicles | A classifier predicting ADS vs. Level 2 from crash conditions, well above chance | *[Matthew - see Section 8.6]* |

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
- *[TODO (Matthew): how `make data` gets the files]*

## 5. Data Cleaning

> **TODO (Justin, Matthew):** review and add details. Full notes: `docs/ads_cleaning.md`, `docs/Lv2Cleaning+Comparisons.md`.

**ADS crashes** (`scripts/clean_ads.py` → `data/processed/ads_model.csv`):
- Kept reports where the engaged system was ADS, and the latest version of each Report ID.
- Collapsed reports of the same crash using NHTSA's Same Incident ID, preferring reports with known injury and more complete fields. One crash with contradictory injury labels was removed.
- Mapped the archive and current schemas to common weather, road-surface and injury columns.
- Excluded post-crash fields (airbag deployment, towing) and the narrative text from the model inputs, since they encode the outcome.
- Result: 2,878 crashes, 281 with an injury (9.8%).

**Train / validate / test split** (`scripts/prepare_ads_model.py`): train on 2021-2024 (1,017 crashes, 101 injuries), validate on 2025 (1,011 crashes, 101 injuries), test on 2026 Jan-Aug (850 crashes, 79 injuries). No crash appears in more than one split.

**Level 2 crashes:** *[Matthew]*

## 6. Feature Extraction

All features come from columns in the SGO reports. SV = subject vehicle (the automated vehicle); CP = crash partner (what it hit).

| Feature | Built from | Notes |
|---|---|---|
| Crash With, grouped Crash With | `Crash With` | Grouped into person, motorcycle, car, big vehicle, object, other |
| SV pre-crash movement, speed, speed group, stopped flag | `SV Pre-Crash Movement`, `SV Precrash Speed (MPH)` | Most ADS crashes happen at 0 mph |
| **Direction of impact** | `SV Contact Area - …`, `CP Contact Area - …` | Front, rear and side flags for each vehicle, plus head-on (both fronts hit), side impact and rear-ended while stopped |
| **Other vehicle's movement** | `CP Pre-Crash Movement` | What the crash partner was doing just before the crash (going straight, backing, parked, …) |
| Occupancy | Passengers-belted field | *[Justin]* |
| Time of day, seat-belt status | `Incident Time (24:00)`, passengers-belted field | *[Matthew]* |

- **Dropped:** weather, wet surface, model year and vehicle age showed little or no link to injury and did not improve predictions.
- *[TODO (Justin, Matthew): confirm the final feature list in `scripts/model_features.py`]*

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

- Comparing January–July 2025 with the same months in 2026, distinct reported crashes rose from **575 to 853 for ADS** and from **615 to 1,294 for Level 2 ADAS**. August 2026 is shaded because additional reports can arrive later.
- Multiple reports per crash were common for early ADS data. In July–December 2021, **122 ADS reports represented 69 crashes**. Level 2 report and crash counts were much closer throughout the snapshot.
- The June 2025 reporting-rule change coincides with a dip in ADS counts. Reporting rules and fleet exposure affect these counts, and the data provide no mileage denominator for comparing safety over time.

[Monthly report chart](docs/figures/monthly_report_counts.png) · [Report counts](results/time_trends/monthly_report_counts.csv) · [Crash counts](results/time_trends/monthly_crash_counts.csv) · [Methods and checks](docs/time_trends.md) · [Code](scripts/eda_time_trends.py)

### 7.3 ADS vs. Level 2 crash conditions

*[Matthew]*

### 7.4 ADS injury rate over time

Among **2,928 distinct reported ADS crashes**, **2,878** had a known, consistent injury outcome, and **281 of those involved an alleged injury (9.8%)**. We excluded 49 crashes with unknown outcomes and one with conflicting reports from the injury-rate denominator. The figures show Wilson 95% confidence intervals.

![ADS injury proportion by incident year with Wilson 95% confidence intervals](docs/figures/injury_rate_by_incident_year.png)

- **Incident year.** The injury proportion was **13.2% in 2022** and **8.8–10.0% in 2024–2026**. The intervals overlap, and we did not run a formal trend test. The 2021 and 2026 observations cover partial years.
- **Vehicle model year.** The two largest groups, model years **2021 and 2024**, had similar proportions (**8.4% and 9.1%**). Model year describes the vehicle, and the reports do not identify the ADS software version.
- **Operator.** The pooled proportions were **8.9% for Waymo** and **13.0% for other known operators**. Waymo accounted for 83–88% of reported ADS crashes in each year from 2024 onward. These proportions describe reported crashes, and differences in deployment and reporting limit comparisons of fleet safety.

[Vehicle model year chart](docs/figures/injury_rate_by_model_year.png) · [Operator chart](docs/figures/injury_rate_waymo_vs_all.png) · [Results CSVs](results/time_trends/) · [Methods and checks](docs/injury_rate_trends.md) · [Code](scripts/eda_time_trends.py)

### 7.5 Interactive visualization

*[Logan]*

---

## 8. Modeling

### 8.1 Setup

- **Temporal split:** settings are picked on 2025, then each model is retrained on 2021-2025 and scored **once** on 2026. This mimics predicting future crashes as fleets and reporting rules change.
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
| XGBoost | with | 0.18 (0.13-0.26) | 0.66 |
| Logistic regression | without | 0.11 (0.09-0.15) | 0.57 |
| Random forest | without | 0.11 (0.09-0.15) | 0.59 |
| XGBoost | without | 0.10 (0.08-0.15) | 0.54 |

- **With Crash With,** the models roughly double the baseline (0.18 vs. 0.09). The three models are tied within their ranges; with about 200 injury crashes to learn from, extra model flexibility didn't help.
- **Without Crash With,** no model was reliably better than the baseline, so the +0.10 goal was **not met** with these features. Permutation importance showed Crash With dominating, while speed, model year and vehicle age didn't help.
- This matched the EDA (Section 7.1) and showed that better features, not more complex models, were needed.

Code: `scripts/train_models.py` (since updated to the final features)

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

#### City and driver/operator type experiment

We added local time of day and seat-belt status to the direction-of-impact and crash-partner-movement feature set from Section 8.3. We then tested **City**, the full **Driver / Operator Type** field, and both together, each with and without **Crash With**. Logistic regression, random forest and XGBoost were fit for each of the six configurations (18 combinations).

Time of day was encoded as a cyclic hour and four six-hour periods. Seat-belt answers from the two reporting forms were mapped to four common categories. The design reused the team's ADS splits and Emily's preprocessing, and built the additional features from the latest raw report for each Report ID. We selected settings and the approximately 75% recall cutoff on 2025, then refit on 2021–2025 and evaluated on 2026.

| Model | Configuration selected by 2025 AP, in addition to the common features | 2026 PR-AUC (95% bootstrap interval) | Precision | Recall |
|---|---|---:|---:|---:|
| Logistic regression | City + Crash With | 0.329 (0.239–0.437) | 0.158 | 0.937 |
| Random forest | City + Crash With | 0.286 (0.219–0.382) | 0.163 | 0.924 |
| XGBoost | City + Driver + Crash With | 0.304 (0.229–0.415) | 0.151 | 0.937 |

![2026 average precision for the model selected on 2025 within each configuration](results/city_driver_experiments/ap_2026_best_model_per_config.png)

The best configuration **without Crash With** by 2025 AP was City with XGBoost. It scored **0.248** on 2026, compared with **0.093** for the constant-score baseline. Across all 18 combinations, the frozen cutoff caught **87–98%** of 2026 injuries while flagging **48–61%** of crashes, giving **14–18% precision**. The intervals overlap, and the experiment compares feature combinations on a 2026 set the team had already examined.

[Full experiment](results/city_driver_experiments/city_driver_experiments.md) · [All configurations chart](results/city_driver_experiments/ap_2026_all_models.png) · [Results CSV](results/city_driver_experiments/model_results.csv) · [Training script](scripts/city_driver_experiments.py)

### 8.5 Occupancy and the ensemble model

*[Justin]*

### 8.6 ADS vs. Level 2 classifier

*[Matthew]*

---

## 9. Results

*[Justin, Matthew: final model results and confusion matrix]*

- **Primary goal met:** engineered features raised PR-AUC without Crash With from 0.11 to 0.20 (Section 8.3). *[Final model numbers]*
- **Secondary goal:** *[Matthew]*

## 10. Limitations

- **No exposure data.** Crash counts can't be turned into crash rates, so no conclusions are drawn about which system or company is safest.
- **Reporting bias.** ADS crashes are reportable even for property damage, while Level 2 crashes are reportable only if severe, so Level 2 results are always kept separate. Hitting a vulnerable road user is a reporting trigger for both, so Crash With is partly a selection effect.
- **Small test set.** Only 79 injuries in 2026 (January-August), so ranges are wide and differences of a few points are within noise.
- **When features are known.** Contact areas are filled in after the crash, but they describe how the crash happened, not what happened to the people. Number of impact points partly measures crash severity, so it is borderline.
- **Self-reported data.** Injury severity is *alleged* by the reporting company and may be incomplete or later revised. Some fields are redacted as confidential business information.
- **Narrow scope.** Findings apply to reported ADS crashes, which are mostly robotaxis on city streets, and don't generalize to Level 2 driver assistance.

---

## Changes Based on Feedback

- **Proposal:** made the injury model ADS-only and added the with/without Crash With comparison, because Level 2 injury labels are largely set by the reporting rules.
- **October check-in:** added time trends (incident year, model year, Waymo vs. others) to the secondary analysis.
- **November check-in:** the first features barely beat guessing without Crash With, so we engineered new features, tried ensembling, and picked a cutoff focused on catching injuries (recall).

---

## AI Use Disclosure

This project used Claude (Anthropic) as an assistant for:
- editing the proposal and this README, including checking that sections align with the project requirements;
- reviewing the NHTSA data dictionaries to identify relevant fields and schema differences;

All AI-assisted content was checked against primary sources (NHTSA documentation and data files) and by running the code.
