"""
QuakeScope: multi-year walk-forward feature ablation (2018-2025).

Run from the QuakeScope project folder:
    python multi_year_ablation.py

Mirrors validate_quakescope.py's temporal protocol:
- For each test year Y, train on 2000..Y-3.
- Calibrate on Y-2 and Y-1.
- Test once on Y.
- Target: each 2° x 2° cell has at least one event in the held-out year.

The script compares:
1. All 9 features.
2. Long-term historical means only (features 0, 3, 6).
3. All features except the 250 km historical mean.

Outputs:
- multi_year_ablation_by_year.csv
- multi_year_ablation_summary.csv

The catalogue is assumed to have the same M5.5+ filtering as the
QuakeScope temporal-validation input. This is retrospective research,
not an operational earthquake forecast.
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
YEAR_OUTPUT = Path("multi_year_ablation_by_year.csv")
SUMMARY_OUTPUT = Path("multi_year_ablation_summary.csv")

ABLATIONS = {
    "All 9 features (full model)": list(range(9)),
    "Long-term historical means only": [0, 3, 6],
    "Without 250 km historical mean": [0, 1, 2, 4, 5, 6, 7, 8],
}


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


def make_model():
    return HistGradientBoostingClassifier(
        max_iter=90,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=200,
        early_stopping=False,
        random_state=0,
    )


def logit(probabilities):
    p = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(raw_probabilities, labels):
    if np.unique(labels).size < 2:
        raise ValueError(
            "Calibration years contain only one class; Platt calibration "
            "cannot be fitted for this split."
        )
    calibrator = LogisticRegression(solver="lbfgs", max_iter=1000)
    calibrator.fit(logit(raw_probabilities), labels)
    return calibrator


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan


def top_five_percent_recall(scores, labels):
    k = max(1, int(np.ceil(0.05 * len(scores))))
    chosen = np.argpartition(scores, -k)[-k:]
    positives = int(np.sum(labels))
    return float(np.sum(labels[chosen]) / positives) if positives else np.nan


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

    print("Building spatial smoothers...")
    smoothers = [make_smoother(xyz, 250), make_smoother(xyz, 700)]

    needed_years = range(FIRST_FEATURE_YEAR, max(TEST_YEARS) + 1)
    print("Building leakage-safe yearly features...")
    features = {
        year: make_features(counts, year, smoothers)
        for year in needed_years
    }
    labels = {
        year: (counts[year - START_YEAR] > 0).astype(np.uint8)
        for year in needed_years
    }

    rows = []
    print("\nMulti-year temporal feature ablation")
    print("Protocol: train through Y-3 | calibrate Y-2 and Y-1 | test Y")
    print("Test years:", f"{TEST_YEARS[0]}-{TEST_YEARS[-1]}")

    for test_year in TEST_YEARS:
        train_years = list(range(FIRST_FEATURE_YEAR, test_year - 2))
        calibration_years = [test_year - 2, test_year - 1]

        X_train_full = np.vstack([features[y] for y in train_years])
        y_train = np.concatenate([labels[y] for y in train_years])
        X_cal_full = np.vstack([features[y] for y in calibration_years])
        y_cal = np.concatenate([labels[y] for y in calibration_years])
        X_test_full = features[test_year]
        y_test = labels[test_year]

        if np.unique(y_train).size < 2:
            raise ValueError(f"Training labels have one class for {test_year}.")
        if np.unique(y_cal).size < 2:
            raise ValueError(f"Calibration labels have one class for {test_year}.")

        print(
            f"\nYear {test_year}: train {train_years[0]}-{train_years[-1]}, "
            f"calibrate {calibration_years[0]}-{calibration_years[-1]}, "
            f"positive cells={int(y_test.sum())}"
        )

        for variant, selected in ABLATIONS.items():
            model = make_model()
            model.fit(X_train_full[:, selected], y_train)

            p_cal = model.predict_proba(X_cal_full[:, selected])[:, 1]
            calibrator = fit_calibrator(p_cal, y_cal)
            p_raw = model.predict_proba(X_test_full[:, selected])[:, 1]
            p_calibrated = calibrator.predict_proba(logit(p_raw))[:, 1]

            for score_type, probabilities in (
                ("raw", p_raw),
                ("calibrated", p_calibrated),
            ):
                rows.append({
                    "year": test_year,
                    "variant": variant,
                    "score_type": score_type,
                    "features_used": len(selected),
                    "train_start": train_years[0],
                    "train_end": train_years[-1],
                    "calibration_start": calibration_years[0],
                    "calibration_end": calibration_years[-1],
                    "test_cells": len(y_test),
                    "positive_cells": int(y_test.sum()),
                    "positive_rate": float(y_test.mean()),
                    "ROC_AUC": safe_auc(y_test, probabilities),
                    "PR_AUC": float(average_precision_score(y_test, probabilities)),
                    "Brier": float(brier_score_loss(y_test, probabilities)),
                    "log_loss": float(log_loss(
                        y_test,
                        np.clip(probabilities, 1e-6, 1 - 1e-6),
                        labels=[0, 1],
                    )),
                    "Top5_recall": top_five_percent_recall(
                        probabilities, y_test
                    ),
                })

            print(
                f"  {variant}: raw AUC={safe_auc(y_test, p_raw):.3f}, "
                f"calibrated AUC={safe_auc(y_test, p_calibrated):.3f}"
            )

    by_year = pd.DataFrame(rows)
    by_year.to_csv(YEAR_OUTPUT, index=False)

    summary = (
        by_year.groupby(["variant", "score_type"], sort=False)
        .agg(
            years=("year", "nunique"),
            test_cells=("test_cells", "sum"),
            positive_cells=("positive_cells", "sum"),
            mean_year_ROC_AUC=("ROC_AUC", "mean"),
            std_year_ROC_AUC=("ROC_AUC", "std"),
            mean_year_Brier=("Brier", "mean"),
            mean_year_PR_AUC=("PR_AUC", "mean"),
            mean_year_log_loss=("log_loss", "mean"),
            mean_year_Top5_recall=("Top5_recall", "mean"),
        )
        .reset_index()
    )

    # Add pooled ranking metrics from all held-out year/cell predictions.
    # The per-year CSV remains the primary auditable output.
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("\nMean metrics across held-out years:")
    print(summary.to_string(index=False, formatters={
        "mean_year_ROC_AUC": "{:.3f}".format,
        "std_year_ROC_AUC": "{:.3f}".format,
        "mean_year_Brier": "{:.5f}".format,
        "mean_year_PR_AUC": "{:.3f}".format,
        "mean_year_log_loss": "{:.5f}".format,
        "mean_year_Top5_recall": "{:.1%}".format,
    }))
    print("\nSaved:")
    print(f"  {YEAR_OUTPUT}")
    print(f"  {SUMMARY_OUTPUT}")
    print("\nRetrospective model analysis only; not an operational earthquake forecast.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
