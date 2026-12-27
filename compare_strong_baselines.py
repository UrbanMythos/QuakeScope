"""
QuakeScope: stronger-baseline comparison (2018-2025).

Run from the QuakeScope project folder:
    python compare_strong_baselines.py

Uses the same walk-forward split as validate_quakescope.py:
- Train on 2000..Y-3
- Calibrate on Y-2 and Y-1
- Test on Y
- Target: at least one catalogue event in a 2° x 2° cell in the test year.

Compares:
1. HistGradientBoosting on all 9 features (raw + calibrated)
2. LogisticRegression on all 9 features (raw + calibrated)
3. Historical cell-rate Poisson baseline
4. 250 km-smoothed historical-rate Poisson baseline
5. 700 km-smoothed historical-rate Poisson baseline

All features and baselines use only information available before the test year.
Outputs:
- strong_baseline_by_year.csv
- strong_baseline_summary.csv

Research evaluation only; not an operational earthquake forecast.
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

START_YEAR = 1990
FIRST_FEATURE_YEAR = 2000
TEST_YEARS = list(range(2018, 2026))
NLAT, NLON = 90, 180
NCELL = NLAT * NLON
EARTH_RADIUS_KM = 6371.0
DATA_FILE = Path("quakes.csv")
YEAR_OUTPUT = Path("strong_baseline_by_year.csv")
SUMMARY_OUTPUT = Path("strong_baseline_summary.csv")


def make_unit_xyz(lat, lon):
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    return np.column_stack((
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r),
    ))


def make_smoother(xyz, sigma_km):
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
        0, NLAT - 1,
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
    idx = target_year - START_YEAR
    past = counts[:idx]
    if len(past) < 5:
        raise ValueError(f"Not enough history for {target_year}")
    base = [past.mean(axis=0), past[-1], past[-5:].mean(axis=0)]
    blocks = list(base)
    for smoother in smoothers:
        blocks.extend(smoother @ values for values in base)
    return np.column_stack(blocks).astype(np.float32)


def make_hgb():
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


def fit_calibrator(raw_p, y):
    if np.unique(y).size < 2:
        raise ValueError("Calibration split contains only one class.")
    return LogisticRegression(solver="lbfgs", max_iter=1000).fit(logit(raw_p), y)


def apply_calibrator(calibrator, raw_p):
    return calibrator.predict_proba(logit(raw_p))[:, 1]


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan


def top5_recall(scores, y):
    k = max(1, int(np.ceil(0.05 * len(scores))))
    chosen = np.argpartition(scores, -k)[-k:]
    positives = int(y.sum())
    return float(y[chosen].sum() / positives) if positives else np.nan


def metric_row(name, y, p, annual_top5):
    return {
        "method": name,
        "ROC_AUC": safe_auc(y, p),
        "PR_AUC": float(average_precision_score(y, p)),
        "Brier": float(brier_score_loss(y, p)),
        "Log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "Mean_annual_Top5_recall": float(np.nanmean(annual_top5)),
        "positive_rate": float(y.mean()),
    }


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "quakes.csv not found. Run this script from your QuakeScope project folder."
        )

    print("Loading catalogue...")
    df = pd.read_csv(DATA_FILE)
    required = {"time", "latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"quakes.csv is missing columns: {sorted(missing)}")

    counts = build_yearly_counts(df)
    lat = np.repeat(np.arange(-89, 90, 2), NLON)
    lon = np.tile(np.arange(-179, 180, 2), NLAT)
    xyz = make_unit_xyz(lat, lon)
    smoothers = [make_smoother(xyz, 250), make_smoother(xyz, 700)]

    print("Building leakage-safe features...")
    features = {
        year: make_features(counts, year, smoothers)
        for year in range(FIRST_FEATURE_YEAR, max(TEST_YEARS) + 1)
    }
    labels = {
        year: (counts[year - START_YEAR] > 0).astype(np.uint8)
        for year in range(FIRST_FEATURE_YEAR, max(TEST_YEARS) + 1)
    }

    methods = [
        "HistGradientBoosting raw",
        "HistGradientBoosting calibrated",
        "LogisticRegression raw",
        "LogisticRegression calibrated",
        "Historical cell Poisson",
        "250 km smoothed Poisson",
        "700 km smoothed Poisson",
    ]
    all_y = []
    predictions = {name: [] for name in methods}
    annual_hits = {name: [] for name in methods}
    yearly_rows = []

    print("\nWalk-forward comparison: train Y-3 and earlier | calibrate Y-2/Y-1 | test Y")
    for year in TEST_YEARS:
        train_years = list(range(FIRST_FEATURE_YEAR, year - 2))
        cal_years = [year - 2, year - 1]
        X_train = np.vstack([features[y] for y in train_years])
        y_train = np.concatenate([labels[y] for y in train_years])
        X_cal = np.vstack([features[y] for y in cal_years])
        y_cal = np.concatenate([labels[y] for y in cal_years])
        X_test = features[year]
        y_test = labels[year]

        if np.unique(y_train).size < 2 or np.unique(y_cal).size < 2:
            raise ValueError(f"One-class train/calibration split for {year}.")

        # HistGradientBoosting model
        hgb = make_hgb().fit(X_train, y_train)
        hgb_cal_raw = hgb.predict_proba(X_cal)[:, 1]
        hgb_calibrator = fit_calibrator(hgb_cal_raw, y_cal)
        hgb_raw = hgb.predict_proba(X_test)[:, 1]
        hgb_cal = apply_calibrator(hgb_calibrator, hgb_raw)

        # Standardization is fitted only on the training split via Pipeline.
        logistic = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="lbfgs", max_iter=1000, random_state=0),
        )
        logistic.fit(X_train, y_train)
        log_cal_raw = logistic.predict_proba(X_cal)[:, 1]
        log_calibrator = fit_calibrator(log_cal_raw, y_cal)
        log_raw = logistic.predict_proba(X_test)[:, 1]
        log_cal = apply_calibrator(log_calibrator, log_raw)

        # Baselines use only counts from years strictly before this test year.
        past_counts = counts[:year - START_YEAR]
        mean_cell_rate = past_counts.mean(axis=0)
        mean_250_rate = smoothers[0] @ mean_cell_rate
        mean_700_rate = smoothers[1] @ mean_cell_rate
        base_predictions = {
            "Historical cell Poisson": 1.0 - np.exp(-mean_cell_rate),
            "250 km smoothed Poisson": 1.0 - np.exp(-mean_250_rate),
            "700 km smoothed Poisson": 1.0 - np.exp(-mean_700_rate),
        }
        year_predictions = {
            "HistGradientBoosting raw": hgb_raw,
            "HistGradientBoosting calibrated": hgb_cal,
            "LogisticRegression raw": log_raw,
            "LogisticRegression calibrated": log_cal,
            **base_predictions,
        }

        all_y.append(y_test)
        row = {"year": year, "train_start": train_years[0],
               "train_end": train_years[-1], "calibration_start": cal_years[0],
               "calibration_end": cal_years[-1], "positive_cells": int(y_test.sum())}
        for name, pred in year_predictions.items():
            predictions[name].append(pred)
            hit = top5_recall(pred, y_test)
            annual_hits[name].append(hit)
            row[f"{name}_ROC_AUC"] = safe_auc(y_test, pred)
            row[f"{name}_PR_AUC"] = average_precision_score(y_test, pred)
            row[f"{name}_Brier"] = brier_score_loss(y_test, pred)
            row[f"{name}_Top5_recall"] = hit
        yearly_rows.append(row)
        print(
            f"{year}: positives={int(y_test.sum())}, "
            f"HGB AUC={safe_auc(y_test, hgb_raw):.3f}, "
            f"Logistic AUC={safe_auc(y_test, log_raw):.3f}, "
            f"250km baseline AUC={safe_auc(y_test, base_predictions['250 km smoothed Poisson']):.3f}"
        )

    y_all = np.concatenate(all_y)
    summary = []
    for name in methods:
        p_all = np.concatenate(predictions[name])
        summary.append(metric_row(name, y_all, p_all, annual_hits[name]))

    summary_df = pd.DataFrame(summary)
    yearly_df = pd.DataFrame(yearly_rows)
    yearly_df.to_csv(YEAR_OUTPUT, index=False)
    summary_df.to_csv(SUMMARY_OUTPUT, index=False)

    print("\nPooled out-of-time summary (all held-out cells concatenated):")
    print(summary_df.to_string(index=False, formatters={
        "ROC_AUC": "{:.3f}".format,
        "PR_AUC": "{:.3f}".format,
        "Brier": "{:.5f}".format,
        "Log_loss": "{:.5f}".format,
        "Mean_annual_Top5_recall": "{:.1%}".format,
        "positive_rate": "{:.2%}".format,
    }))
    print(f"\nSaved: {YEAR_OUTPUT}")
    print(f"Saved: {SUMMARY_OUTPUT}")
    print("Note: classifier outputs are scores, not calibrated earthquake probabilities.")
    print("This is retrospective research, not an operational warning or forecast system.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
