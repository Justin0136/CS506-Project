# Feature experiment: direction + movement + time of day + seat belt, plus City and Driver / Operator Type
# 1. read time, belt, City and Driver / Operator Type from the latest version of each raw report
# 2. six feature configurations (with / without City, Driver, Crash With), each with LR, RF and XGBoost
# 3. train on 2021-2024, pick settings by average precision (PR-AUC) on 2025, pick a ~75% recall cutoff on 2025
# 4. retrain on 2021-2025 with the same settings, score 2026 once with the frozen cutoff
# 5. save results, tuning, per-crash predictions, run info and PR-AUC interval charts
#
# Run: python scripts/city_driver_experiments.py
# Quick check: python scripts/city_driver_experiments.py --models "Logistic regression" --out <folder>

import argparse
import json
import platform
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from injury_features import (DIR_MOVE, TARGET, raw_folder, split_folder, load_raw_latest, build_raw_extras,
                             add_features, check_inputs)
import train_injury_models as tim
from train_injury_models import SEED, TARGET_RECALL, N_BOOT, pick_cutoff, at_cutoff, bootstrap, split_checks

root = Path(__file__).resolve().parent.parent

# time of day: four fixed periods by local hour, [start, end)
TIME_PERIODS = ["00-06", "06-12", "12-18", "18-24"]

# old schema (ADS_archive) and new schema (ADS_current) seat belt answers -> four shared groups
BELT_COLUMNS = ["SV Were All Passengers Belted?", "Were All Passengers Belted?"]
BELT_GROUP = {
    "Yes": "Passengers, all belted",
    "Subject Vehicle - All Belted": "Passengers, all belted",
    "No, see Narrative": "Passengers, not all belted",
    "Subject Vehicle - Not Belted - see Narrative": "Passengers, not all belted",
    "No Passengers in Vehicle": "No passengers",
    "Subject Vehicle - No Passenger In Vehicle": "No passengers",
    "Unknown": "Unknown",
    "": "Unknown",
}

# feature configurations: name -> (categorical columns, numeric columns)
BASE = (DIR_MOVE[0] + ["Time of day", "Belt status"], DIR_MOVE[1] + ["Hour sin", "Hour cos"])
CONFIGS = {}
for extra_name, extra_cats in [("City", ["City"]), ("Driver", ["Driver / Operator Type"]),
                               ("City + Driver", ["City", "Driver / Operator Type"])]:
    CONFIGS[f"Dir + move + time + belt + {extra_name}"] = (BASE[0] + extra_cats, BASE[1])
for extra_name, extra_cats in [("City", ["City"]), ("Driver", ["Driver / Operator Type"]),
                               ("City + Driver", ["City", "Driver / Operator Type"])]:
    CONFIGS[f"Dir + move + time + belt + {extra_name} + Crash With"] = (
        BASE[0] + extra_cats + ["Crash With"], BASE[1])

# LR and RF start from Emily's feature_experiments.py settings, with a slightly wider grid;
# XGBoost uses the implementation and grid of train_injury_models.py
MODELS = {
    "Logistic regression": (
        lambda **p: LogisticRegression(class_weight="balanced", max_iter=5000, **p),
        [{"C": c} for c in [0.001, 0.01, 0.1, 1, 10]],
    ),
    "Random forest": (
        lambda **p: RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                           random_state=SEED, n_jobs=-1, **p),
        [{"min_samples_leaf": m, "max_depth": d} for m in [1, 5, 10, 20] for d in [5, 10, None]],
    ),
    "XGBoost": tim.MODELS["XGBoost"],
}
SHORT = {"Logistic regression": "LR", "Random forest": "RF", "XGBoost": "XGB"}


def make_model(name, settings, y_train):
    if name == "XGBoost":
        # scale_pos_weight = no-injury / injury ratio of the data this model is fit on
        return tim.make_model(name, settings, y_train)
    return MODELS[name][0](**settings)


# Emily's preprocessing: categorical blanks -> "Unknown", one-hot with categories under 10 training crashes
# grouped (unseen values go to that group); numeric blanks -> training median, then scaled
def make_pipeline(cats, nums, model):
    parts = []
    if cats:
        parts.append(("cat", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
                                       ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                                min_frequency=10))]), cats))
    if nums:
        parts.append(("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), nums))
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", model)])


def load_raw_text(folder=raw_folder):
    """Latest version of each report, every column read as text so the string "None" stays a category."""
    raw = pd.concat([pd.read_csv(folder / f"{f}.csv", low_memory=False, encoding_errors="replace",
                                 dtype=str, keep_default_na=False) for f in ["ADS_archive", "ADS_current"]])
    for col in BELT_COLUMNS:
        if col not in raw:
            raw[col] = ""
        raw[col] = raw[col].fillna("")
    raw["_version"] = pd.to_numeric(raw["Report Version"], errors="raise")
    return (raw.sort_values(["Report ID", "_version"], kind="stable")
               .drop_duplicates("Report ID", keep="last").set_index("Report ID"))


def parse_hour(time_text, unknown_flag):
    """Decimal local hour (0 <= hour < 24) from "HH:MM" or "H:MM"; NaN if blank, unparsable or marked unknown."""
    parts = time_text.str.strip().str.extract(r"^(\d{1,2}):(\d{2})$")
    h, m = pd.to_numeric(parts[0]), pd.to_numeric(parts[1])
    h = h.mask((h == 24) & (m == 0), 0)
    valid = h.between(0, 23) & m.between(0, 59) & unknown_flag.str.strip().ne("Y")
    return (h + m / 60).where(valid).astype(float)


def belt_status(raw):
    old, new = (raw[c].str.strip() for c in BELT_COLUMNS)
    if (old.ne("") & new.ne("")).any():
        raise ValueError("a report has both the old and the new seat belt field filled")
    answer = old.where(old.ne(""), new)
    unmapped = sorted(set(answer) - set(BELT_GROUP))
    if unmapped:
        raise ValueError(f"unmapped seat belt answers: {unmapped}")
    return answer.map(BELT_GROUP)


def build_new_extras(raw_text):
    """Time, belt, City and Driver / Operator Type, one row per Report ID. Nothing here uses the label."""
    hour = parse_hour(raw_text["Incident Time (24:00)"], raw_text["Incident Time - Unknown"])
    angle = 2 * np.pi * hour / 24
    out = pd.DataFrame(index=raw_text.index)
    # unknown time sits at the centre of the hour circle (sin = cos = 0) and gets its own period
    out["Hour sin"] = np.sin(angle).fillna(0.0)
    out["Hour cos"] = np.cos(angle).fillna(0.0)
    period = pd.cut(hour, [0, 6, 12, 18, 24], right=False, labels=TIME_PERIODS)
    out["Time of day"] = period.astype(object).where(hour.notna(), "Unknown")
    out["Belt status"] = belt_status(raw_text)
    # City: whitespace collapsed and title case; blank or flagged unknown -> missing ("Unknown" in the pipeline)
    city = raw_text["City"].str.split().str.join(" ").str.title()
    out["City"] = city.where(city.ne("") & raw_text["City - Unknown"].str.strip().ne("Y"))
    # Driver / Operator Type: full categories, the text "None" kept as its own category
    driver = raw_text["Driver / Operator Type"].str.strip()
    out["Driver / Operator Type"] = driver.where(driver.ne("") & driver.ne("Unknown"))
    out["_hour"] = hour
    out["_version"] = raw_text["_version"]
    return out


def load_data():
    raw_latest = load_raw_latest()
    extra = build_raw_extras(raw_latest)
    new = build_new_extras(load_raw_text())
    splits = []
    for f in ["train.csv", "validate.csv", "test.csv"]:
        df = add_features(pd.read_csv(split_folder / f), extra)
        ids = df["Report ID"]
        if not ids.isin(new.index).all():
            raise ValueError(f"{f}: crashes without a raw report")
        # both raw readers must pick the same latest report version
        if not np.array_equal(new.loc[ids, "_version"].to_numpy(),
                              raw_latest.loc[ids, "Report Version"].astype(float).to_numpy()):
            raise ValueError(f"{f}: latest report version differs between raw readers")
        n = len(df)
        df = df.join(new.drop(columns="_version"), on="Report ID")
        assert len(df) == n
        splits.append(df)
    return splits


def self_checks():
    t = pd.Series(["08:50", "8:50", "0:05", "23:59", "24:00", "", "25:10", "8:5", "12:30"])
    flag = pd.Series(["", "", "", "", "", "Y", "", "", "Y"])
    h = parse_hour(t, flag)
    assert np.allclose(h[:5], [8 + 50 / 60, 8 + 50 / 60, 5 / 60, 23 + 59 / 60, 0])
    assert h[5:].isna().all()
    raw = pd.DataFrame({BELT_COLUMNS[0]: ["Yes", "No, see Narrative", "", "", "Unknown", ""],
                        BELT_COLUMNS[1]: ["", "", "Subject Vehicle - No Passenger In Vehicle",
                                          "Subject Vehicle - Not Belted - see Narrative", "", ""]})
    assert belt_status(raw).tolist() == ["Passengers, all belted", "Passengers, not all belted", "No passengers",
                                         "Passengers, not all belted", "Unknown", "Unknown"]
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    assert pick_cutoff(y, np.array([0.9, 0.8, 0.5, 0.5, 0.5, 0.2, 0.1, 0.1]), 0.75) == 0.5


def value_counts_table(splits):
    rows = []
    for split, df in zip(["train", "validate", "test"], splits):
        for col in ["Time of day", "Belt status", "City", "Driver / Operator Type"]:
            vc = df[col].fillna("Unknown (blank)").value_counts()
            inj = df.groupby(df[col].fillna("Unknown (blank)"))[TARGET].sum()
            rows += [{"split": split, "feature": col, "value": v, "crashes": int(c), "injuries": int(inj[v])}
                     for v, c in vc.items()]
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--out", type=Path, default=root / "results" / "city_driver_experiments")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now().isoformat(timespec="seconds")

    self_checks()
    train, validate, test = load_data()
    train_val = pd.concat([train, validate], ignore_index=True)
    checks = split_checks(train, validate, test)
    assert [len(train), len(validate), len(test)] == [1017, 1011, 850]
    assert [int(d[TARGET].sum()) for d in (train, validate, test)] == [101, 101, 79]
    print(json.dumps(checks, indent=1))

    results, tuning, predictions, encoded = [], [], [], []
    for config in args.configs:
        cats, nums = CONFIGS[config]
        cols = check_inputs(cats, nums)
        X_train, X_val, X_train_val, X_test = train[cols], validate[cols], train_val[cols], test[cols]
        for name in args.models:
            # 1. settings with the best 2025 average precision, each candidate fit on 2021-2024 only
            best = None
            for i, s in enumerate(MODELS[name][1]):
                pipe = make_pipeline(cats, nums, make_model(name, s, train[TARGET])).fit(X_train, train[TARGET])
                val_prob = pipe.predict_proba(X_val)[:, 1]
                val_ap = average_precision_score(validate[TARGET], val_prob)
                tuning.append({"config": config, "model": name, "candidate": i, "setting": json.dumps(s),
                               "val AP (2025)": val_ap, "selected": False})
                if best is None or val_ap > best[1]:
                    best = (s, val_ap, val_prob, i)
            settings, val_ap, val_prob, best_i = best
            tuning[-len(MODELS[name][1]) + best_i]["selected"] = True

            # 2. cutoff from the 2025 scores of the 2021-2024 model
            cutoff = pick_cutoff(validate[TARGET], val_prob)
            val_m = at_cutoff(validate[TARGET], val_prob, cutoff)

            # 3. refit on 2021-2025 with the chosen settings, score 2026 with the frozen cutoff
            pipe = make_pipeline(cats, nums, make_model(name, settings, train_val[TARGET])).fit(
                X_train_val, train_val[TARGET])
            test_prob = pipe.predict_proba(X_test)[:, 1]
            test_m = at_cutoff(test[TARGET], test_prob, cutoff)
            ranges = bootstrap(test[TARGET], test_prob, cutoff)

            results.append({
                "config": config, "model": name, "selected setting": json.dumps(settings),
                "val AP (2025)": val_ap, "test AP (2026)": average_precision_score(test[TARGET], test_prob),
                "test AP 95% low": ranges["PR-AUC"][0], "test AP 95% high": ranges["PR-AUC"][1],
                "cutoff": cutoff, "val recall at cutoff (2025)": val_m["recall"],
                "val precision at cutoff (2025)": val_m["precision"],
                "val share flagged (2025)": val_m["share flagged"],
                "test precision": test_m["precision"], "test recall": test_m["recall"],
                "test TP": test_m["TP"], "test FP": test_m["FP"], "test FN": test_m["FN"], "test TN": test_m["TN"],
                "test share flagged": test_m["share flagged"],
                "test recall 95% low": ranges["recall"][0], "test recall 95% high": ranges["recall"][1],
                "test precision 95% low": ranges["precision"][0], "test precision 95% high": ranges["precision"][1],
                "test ROC-AUC": roc_auc_score(test[TARGET], test_prob),
            })
            for split, df, prob, fit in [("validate", validate, val_prob, "2021-2024"),
                                         ("test", test, test_prob, "2021-2025")]:
                predictions.append(pd.DataFrame({
                    "config": config, "model": name, "split": split, "trained on": fit,
                    "Report ID": df["Report ID"].to_numpy(), "Incident Year": df["Incident Year"].to_numpy(),
                    TARGET: df[TARGET].to_numpy(), "score": prob, "cutoff": cutoff,
                    "flagged": (prob >= cutoff).astype(int)}))
            if name == args.models[0]:
                names = pipe.named_steps["prep"].get_feature_names_out()
                encoded += [{"config": config, "encoded column (2021-2025 fit)": n} for n in names]
            r = results[-1]
            print(f"{config:50s} {SHORT[name]:4s} {settings}  val AP {val_ap:.4f}  cutoff {cutoff:.4f} "
                  f"(val recall {val_m['recall']:.3f})  test AP {r['test AP (2026)']:.4f} "
                  f"[{r['test AP 95% low']:.3f}, {r['test AP 95% high']:.3f}]  "
                  f"test P {test_m['precision']:.3f} R {test_m['recall']:.3f}", flush=True)

    results = pd.DataFrame(results)
    results["best model for config (by 2025 AP)"] = (
        results["val AP (2025)"] == results.groupby("config")["val AP (2025)"].transform("max"))
    results.to_csv(out / "model_results.csv", index=False)
    pd.DataFrame(tuning).to_csv(out / "tuning_results.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(encoded).to_csv(out / "model_input_columns.csv", index=False)
    value_counts_table([train, validate, test]).to_csv(out / "feature_value_counts.csv", index=False)

    base_rate = test[TARGET].mean()
    best = results[results["best model for config (by 2025 AP)"]]
    plot_intervals(best, base_rate, out / "ap_2026_best_model_per_config.png",
                   "Best model per configuration (picked on 2025 AP)")
    plot_intervals(results, base_rate, out / "ap_2026_all_models.png", "All configurations and models")

    import sklearn, xgboost, scipy
    run_info = {
        "command": "python " + " ".join(sys.argv), "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "purpose": "Independent experiment: direction + movement + time + belt base with City and full "
                   "Driver / Operator Type, with and without Crash With. Matthew's time / belt code was not "
                   "available locally; time and belt are implemented here from the raw fields.",
        "data": {"splits": "data/processed/model_input train.csv (2021-2024), validate.csv (2025), "
                           "test.csv (2026), unchanged",
                 "raw join": "ADS_archive + ADS_current, latest Report Version per Report ID; the text columns "
                             "are read with keep_default_na=False and the chosen version is checked against "
                             "injury_features.load_raw_latest"},
        "selection": {"settings": "highest 2025 average precision, models fit on 2021-2024; ties keep the "
                                  "earlier candidate",
                      "cutoff": f"highest observed 2025 score whose flagged set (score >= cutoff) reaches "
                                f"recall >= {TARGET_RECALL}; tied scores are flagged together, so the actual "
                                f"2025 recall can exceed the target",
                      "final": "refit on 2021-2025 with the chosen settings, score 2026 once with the frozen "
                               "cutoff",
                      "best model per config": "highest 2025 AP among LR / RF / XGB"},
        "2026 note": "Selection used 2025 only. The 2026 test set had already been looked at by the team in "
                     "earlier experiments, so it is not a fully untouched hold-out.",
        "seed": SEED, "target recall": TARGET_RECALL,
        "bootstrap": f"{N_BOOT} resamples of the 2026 crashes with the fitted model fixed, numpy "
                     f"default_rng({SEED}), resamples without injuries skipped, 2.5 / 97.5 percentiles",
        "AP": "average precision, sklearn average_precision_score (plotted as PR-AUC on 2026)",
        "baseline": f"constant score for every crash; AP = 2026 injury rate = {base_rate:.6f} "
                    f"({int(test[TARGET].sum())}/{len(test)})",
        "features": {
            "direction + movement": "injury_features.DIR_MOVE, unchanged",
            "time": "decimal local hour h = HH + MM/60 from Incident Time (24:00) (HH:MM or H:MM; 24:00 -> 0); "
                    "Hour sin = sin(2*pi*h/24), Hour cos = cos(2*pi*h/24); Time of day = 00-06 / 06-12 / "
                    "12-18 / 18-24 ([start, end)). Blank, unparsable, out of range or Incident Time - Unknown = Y "
                    "-> sin = cos = 0 and Time of day = Unknown",
            "belt": {"columns": BELT_COLUMNS, "mapping": BELT_GROUP,
                     "rule": "old field for archive rows, new field for current rows (never both filled); "
                             "any other answer raises an error"},
            "city": "City with whitespace collapsed and title case; blank or City - Unknown = Y -> Unknown. "
                    "Rare cities (< 10 training crashes) and unseen cities are grouped by the one-hot encoder, "
                    "learned on each fit's training data",
            "driver": "Driver / Operator Type, all raw categories kept as text (the string 'None' is a "
                      "category); blank or 'Unknown' -> Unknown; categories under 10 training crashes are "
                      "grouped by the one-hot encoder",
        },
        "preprocessing": "Emily's feature_experiments.py pipeline: categorical SimpleImputer('Unknown') + "
                         "OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=10); numeric "
                         "SimpleImputer(median) + StandardScaler; refit inside every candidate's pipeline",
        "models": {
            "Logistic regression": "LogisticRegression(class_weight='balanced', max_iter=5000)",
            "Random forest": f"RandomForestClassifier(n_estimators=500, class_weight='balanced', "
                             f"random_state={SEED}, n_jobs=-1)",
            "XGBoost": f"XGBClassifier(objective='binary:logistic', eval_metric='aucpr', n_estimators=500, "
                       f"tree_method='hist', random_state={SEED}); scale_pos_weight = no-injury / injury "
                       f"ratio of the data each model is fit on (train_injury_models.py)",
        },
        "candidate settings": {m: MODELS[m][1] for m in args.models},
        "feature columns": {c: CONFIGS[c] for c in args.configs},
        "split checks": checks,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2))
    print(f"\nsaved {out}")


def plot_intervals(rows, base_rate, path, subtitle):
    rows = rows.reset_index(drop=True)
    labels = rows["config"] + "  (" + rows["model"].map(SHORT) + ")"
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.42 * len(rows)))
    ax.errorbar(rows["test AP (2026)"], y,
                xerr=[rows["test AP (2026)"] - rows["test AP 95% low"],
                      rows["test AP 95% high"] - rows["test AP (2026)"]],
                fmt="o", capsize=4)
    ax.axvline(base_rate, color="gray", linestyle="--", label=f"Guessing (2026 injury rate {base_rate:.3f})")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("PR-AUC on 2026 (average precision; dot = score, line = 95% bootstrap range)")
    ax.set_title(f"Direction + movement + time + belt with City / Driver\n{subtitle}")
    below_axis = offset_copy(ax.transAxes, fig=fig, y=-30, units="points")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0), bbox_transform=below_axis, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
