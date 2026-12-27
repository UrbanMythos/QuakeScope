"""
QuakeScope: leakage-aware walk-forward validation + probability calibration.

Run from the project folder:
    python validate_quakescope.py

Uses quakes.csv and does NOT overwrite quake_risk.py, globe.html, or risk_2027.csv.
The validation target is whether each 2° x 2° cell records at least one M5.5+
earthquake in a held-out calendar year.

Calibration protocol for each test year Y:
  - Fit the base model on 2000..Y-3.
  - Fit a logistic (Platt-style) calibrator on predictions for Y-2 and Y-1.
  - Evaluate once on Y.
This keeps both model fitting and calibration strictly before the test year.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

START_YEAR = 1990
FIRST_FEATURE_YEAR = 2000
TEST_YEARS = list(range(2018, 2026))
NLAT, NLON = 90, 180
NCELL = NLAT * NLON
EARTH_RADIUS_KM = 6371.0
DATA_FILE = Path("quakes.csv")
OUTPUT_FILE = Path("walk_forward_results.csv")
CALIBRATION_FILE = Path("calibration_bins.csv")


def make_unit_xyz(lat, lon):
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    return np.column_stack(
        (
            np.cos(lat_r) * np.cos(lon_r),
            np.cos(lat_r) * np.sin(lon_r),
            np.sin(lat_r),
        )
    )


def make_smoother(xyz, sigma_km):
    """Gaussian neighbour averaging using chord distance on the unit sphere."""
    sigma = sigma_km / EARTH_RADIUS_KM
    tree = cKDTree(xyz)
    distances = tree.sparse_distance_matrix(
        tree, 3 * sigma, output_type="ndarray"
    )
    weights = sparse.csr_matrix(
        (
            np.exp(-0.5 * (distances["v"] / sigma) ** 2),
            (distances["i"], distances["j"]),
        ),
        shape=(NCELL, NCELL),
    )
    row_sums = np.asarray(weights.sum(axis=1)).ravel()
    return sparse.diags(1.0 / row_sums) @ weights


def build_yearly_counts(df):
    years = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.year
    clean = df.copy()
    clean["year"] = years
    clean = clean.dropna(subset=["year", "latitude", "longitude"])
    clean["year"] = clean["year"].astype(int)
    clean = clean[clean["year"].between(START_YEAR, max(TEST_YEARS))]

    lat_idx = np.clip(
        np.floor((clean["latitude"].to_numpy() + 90) / 2).astype(int),
        0,
        NLAT - 1,
    )
    lon_idx = (
        np.floor((clean["longitude"].to_numpy() + 180) / 2).astype(int)
        % NLON
    )
    cell_idx = lat_idx * NLON + lon_idx

    all_years = np.arange(START_YEAR, max(TEST_YEARS) + 1)
    counts = np.zeros((len(all_years), NCELL), dtype=np.float32)
    np.add.at(
        counts,
        (clean["year"].to_numpy() - START_YEAR, cell_idx),
        1,
    )
    return counts


def make_features(counts, target_year, smoothers):
    """Features for target_year use only catalogue years strictly before it."""
    idx = target_year - START_YEAR
    past = counts[:idx]
    if len(past) < 5:
        raise ValueError(f"Not enough history to build features for {target_year}")

    base = [past.mean(axis=0), past[-1], past[-5:].mean(axis=0)]
    blocks = list(base)
    for smoother in smoothers:
        blocks.extend(smoother @ values for values in base)
    return np.column_stack(blocks).astype(np.float32)


def make_model():
    return HistGradientBoostingClassifier(
        max_iter=90,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=200,
        early_stopping=False,
        random_state=0,
    )


def logit(p):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(raw_probabilities, labels):
    # Logistic regression on the base model's logits is Platt-style calibration.
    calibrator = LogisticRegression(solver="lbfgs", max_iter=1000)
    calibrator.fit(logit(raw_probabilities), labels)
    return calibrator


def top_five_percent_recall(scores, labels):
    k = max(1, int(np.ceil(0.05 * len(scores))))
    chosen = np.argpartition(scores, -k)[-k:]
    positives = int(np.sum(labels))
    return float(np.sum(labels[chosen]) / positives) if positives else np.nan


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan


def metric_row(name, y, p, yearly_rows):
    return {
        "method": name,
        "ROC_AUC": safe_auc(y, p),
        "PR_AUC": float(average_precision_score(y, p)),
        "Brier": float(brier_score_loss(y, p)),
        "Log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "Top_5pct_recall": float(np.nanmean(yearly_rows)),
        "positive_rate": float(np.mean(y)),
    }


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "quakes.csv was not found. Run this script from your QuakeScope project folder."
        )

    print("Loading earthquake catalogue...")
    df = pd.read_csv(DATA_FILE)
    required = {"time", "latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"quakes.csv is missing required columns: {sorted(missing)}")

    counts = build_yearly_counts(df)
    lat = np.repeat(np.arange(-89, 90, 2), NLON)
    lon = np.tile(np.arange(-179, 180, 2), NLAT)
    xyz = make_unit_xyz(lat, lon)
    smoothers = [make_smoother(xyz, 250), make_smoother(xyz, 700)]

    features = {
        year: make_features(counts, year, smoothers)
        for year in range(FIRST_FEATURE_YEAR, max(TEST_YEARS) + 1)
    }
    labels = {
        year: (counts[year - START_YEAR] > 0).astype(np.uint8)
        for year in range(FIRST_FEATURE_YEAR, max(TEST_YEARS) + 1)
    }

    yearly = []
    all_y = []
    all_raw = []
    all_calibrated = []
    all_baseline = []
    raw_top5 = []
    calibrated_top5 = []
    baseline_top5 = []

    print("\nWalk-forward protocol:")
    print("Each test year gets a fresh model; calibration uses only the two preceding years.")
    print("\nYear  Train years       Calibrate years   Positives  ROC-AUC raw  ROC-AUC cal")

    for test_year in TEST_YEARS:
        train_years = list(range(FIRST_FEATURE_YEAR, test_year - 2))
        calibration_years = [test_year - 2, test_year - 1]

        if not train_years:
            raise ValueError(f"No training years available for test year {test_year}")

        X_train = np.vstack([features[y] for y in train_years])
        y_train = np.concatenate([labels[y] for y in train_years])

        model = make_model()
        model.fit(X_train, y_train)

        X_cal = np.vstack([features[y] for y in calibration_years])
        y_cal = np.concatenate([labels[y] for y in calibration_years])
        p_cal = model.predict_proba(X_cal)[:, 1]
        calibrator = fit_calibrator(p_cal, y_cal)

        X_test = features[test_year]
        y_test = labels[test_year]
        p_raw = model.predict_proba(X_test)[:, 1]
        p_calibrated = calibrator.predict_proba(logit(p_raw))[:, 1]

        # Stationary Poisson baseline: P(at least one event) = 1 - exp(-mean count).
        past_counts = counts[: test_year - START_YEAR]
        mean_count = past_counts.mean(axis=0)
        p_baseline = 1.0 - np.exp(-mean_count)

        raw_hit = top_five_percent_recall(p_raw, y_test)
        cal_hit = top_five_percent_recall(p_calibrated, y_test)
        base_hit = top_five_percent_recall(p_baseline, y_test)

        yearly.append(
            {
                "year": test_year,
                "train_start": train_years[0],
                "train_end": train_years[-1],
                "calibration_start": calibration_years[0],
                "calibration_end": calibration_years[-1],
                "positive_cells": int(y_test.sum()),
                "ROC_AUC_raw": safe_auc(y_test, p_raw),
                "ROC_AUC_calibrated": safe_auc(y_test, p_calibrated),
                "Brier_raw": brier_score_loss(y_test, p_raw),
                "Brier_calibrated": brier_score_loss(y_test, p_calibrated),
                "Brier_baseline": brier_score_loss(y_test, p_baseline),
                "Top5_recall_raw": raw_hit,
                "Top5_recall_calibrated": cal_hit,
                "Top5_recall_baseline": base_hit,
            }
        )

        all_y.append(y_test)
        all_raw.append(p_raw)
        all_calibrated.append(p_calibrated)
        all_baseline.append(p_baseline)
        raw_top5.append(raw_hit)
        calibrated_top5.append(cal_hit)
        baseline_top5.append(base_hit)

        print(
            f"{test_year}  {train_years[0]}-{train_years[-1]:<10} "
            f"{calibration_years[0]}-{calibration_years[-1]:<10} "
            f"{int(y_test.sum()):>9}  {safe_auc(y_test, p_raw):>11.3f} "
            f"{safe_auc(y_test, p_calibrated):>12.3f}"
        )

    y_all = np.concatenate(all_y)
    p_raw_all = np.concatenate(all_raw)
    p_cal_all = np.concatenate(all_calibrated)
    p_base_all = np.concatenate(all_baseline)

    rows = [
        metric_row("ML raw", y_all, p_raw_all, raw_top5),
        metric_row("ML calibrated", y_all, p_cal_all, calibrated_top5),
        metric_row("Historical Poisson baseline", y_all, p_base_all, baseline_top5),
    ]
    summary = pd.DataFrame(rows)
    yearly_df = pd.DataFrame(yearly)
    yearly_df.to_csv(OUTPUT_FILE, index=False)

    # Quantile reliability bins make calibration visible rather than relying
    # on a single score. Equal-frequency bins are useful for this rare outcome.
    calibration_frames = []
    for method_name, probabilities in (
        ("ML raw", p_raw_all),
        ("ML calibrated", p_cal_all),
    ):
        reliability = pd.DataFrame(
            {"predicted_probability": probabilities, "observed": y_all}
        )
        reliability["bin"] = pd.qcut(
            reliability["predicted_probability"],
            q=10,
            labels=False,
            duplicates="drop",
        )
        grouped = reliability.groupby("bin", observed=True).agg(
            samples=("observed", "size"),
            mean_predicted=("predicted_probability", "mean"),
            observed_rate=("observed", "mean"),
        ).reset_index()
        grouped.insert(0, "method", method_name)
        calibration_frames.append(grouped)
    calibration_df = pd.concat(calibration_frames, ignore_index=True)
    calibration_df.to_csv(CALIBRATION_FILE, index=False)

    print("\nPooled out-of-time metrics (all held-out years):")
    print(summary.to_string(index=False, formatters={
        "ROC_AUC": "{:.3f}".format,
        "PR_AUC": "{:.3f}".format,
        "Brier": "{:.5f}".format,
        "Log_loss": "{:.5f}".format,
        "Top_5pct_recall": "{:.1%}".format,
        "positive_rate": "{:.2%}".format,
    }))
    print(f"\nSaved year-by-year results to {OUTPUT_FILE}")
    print(f"Saved probability reliability bins to {CALIBRATION_FILE}")
    print("\nCalibration reliability (mean predicted vs observed frequency):")
    print(calibration_df.to_string(index=False, formatters={
        "mean_predicted": "{:.3%}".format,
        "observed_rate": "{:.3%}".format,
    }))
    print("Interpretation: calibration changes probability quality, not necessarily ranking.")
    print("This is a retrospective research test, not an operational earthquake forecast.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
