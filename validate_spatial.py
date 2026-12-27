"""
QuakeScope: spatial holdout validation for the 2025 earthquake-cell target.

Run from the QuakeScope project folder:
    python validate_spatial.py

This is separate from quake_risk.py and validate_quakescope.py.
It does not overwrite the dashboard, risk CSV, or temporal-validation outputs.

Protocol
--------
- Target year: 2025.
- Model training years: 2000-2022.
- Calibration years: 2023-2024.
- Split the globe into 18 contiguous 60° x 60° geographic core regions:
  3 latitude bands x 6 longitude sectors.
- For each fold, test only the core region.
- Exclude the core region plus an 8° geographic buffer from both model
  training and calibration. This reduces leakage from immediately adjacent
  training labels.
- Features are built exactly as in validate_quakescope.py. They use only
  earthquake counts from years strictly before each feature's target year.

Historical earthquake counts in the feature engineering remain available
globally because they would be known at prediction time. Thus this measures
generalization to held-out regions, not prediction in places with no historical
information whatsoever.

Outputs
-------
- spatial_validation_by_region.csv
- spatial_validation_summary.csv
- spatial_validation_predictions_2025.csv

Interpretation
--------------
This is a retrospective spatial generalization test, not an operational
earthquake forecast or an exact time/location prediction system.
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
TRAIN_YEARS = list(range(2000, 2023))
CALIBRATION_YEARS = [2023, 2024]
TEST_YEAR = 2025

NLAT, NLON = 90, 180
NCELL = NLAT * NLON
EARTH_RADIUS_KM = 6371.0
BUFFER_DEGREES = 8.0

DATA_FILE = Path("quakes.csv")
REGION_OUTPUT = Path("spatial_validation_by_region.csv")
SUMMARY_OUTPUT = Path("spatial_validation_summary.csv")
PREDICTIONS_OUTPUT = Path("spatial_validation_predictions_2025.csv")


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
    clean = clean[clean["year"].between(START_YEAR, TEST_YEAR)]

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

    all_years = np.arange(START_YEAR, TEST_YEAR + 1)
    counts = np.zeros((len(all_years), NCELL), dtype=np.float32)
    np.add.at(
        counts,
        (clean["year"].to_numpy() - START_YEAR, cell_idx),
        1,
    )
    return counts


def make_features(counts, target_year, smoothers):
    """Same nine historical/spatially-smoothed features as temporal validation."""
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
    calibrator = LogisticRegression(solver="lbfgs", max_iter=1000)
    calibrator.fit(logit(raw_probabilities), labels)
    return calibrator


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan


def safe_ap(y, p):
    return float(average_precision_score(y, p)) if np.sum(y) else np.nan


def top_five_percent_recall(scores, labels):
    k = max(1, int(np.ceil(0.05 * len(scores))))
    chosen = np.argpartition(scores, -k)[-k:]
    positives = int(np.sum(labels))
    return float(np.sum(labels[chosen]) / positives) if positives else np.nan


def make_region_masks(lat, lon, lat_min, lat_max, lon_start):
    """
    Return core and buffered masks for a 60° x 60° region.
    Longitude arithmetic wraps cleanly across the date line.
    """
    lon_offset = (lon - (lon_start - BUFFER_DEGREES)) % 360.0
    lon_in_buffer = lon_offset < (60.0 + 2.0 * BUFFER_DEGREES)

    core = (
        (lat >= lat_min)
        & (lat < lat_max)
        & (((lon - lon_start) % 360.0) < 60.0)
    )

    expanded = (
        (lat >= max(-90.0, lat_min - BUFFER_DEGREES))
        & (lat < min(90.0, lat_max + BUFFER_DEGREES))
        & lon_in_buffer
    )
    return core, expanded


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

    lat = np.repeat(np.arange(-89, 90, 2), NLON).astype(float)
    lon = np.tile(np.arange(-179, 180, 2), NLAT).astype(float)
    xyz = make_unit_xyz(lat, lon)
    smoothers = [make_smoother(xyz, 250), make_smoother(xyz, 700)]

    needed_years = sorted(set(TRAIN_YEARS + CALIBRATION_YEARS + [TEST_YEAR]))
    print("Building historical features...")
    features = {
        year: make_features(counts, year, smoothers)
        for year in needed_years
    }
    labels = {
        year: (counts[year - START_YEAR] > 0).astype(np.uint8)
        for year in needed_years
    }

    region_rows = []
    prediction_frames = []

    lat_edges = [-90, -30, 30, 90]
    lon_starts = [-180, -120, -60, 0, 60, 120]

    print("\nSpatial holdout protocol:")
    print(f"Training years: {TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]}")
    print(f"Calibration years: {CALIBRATION_YEARS[0]}-{CALIBRATION_YEARS[-1]}")
    print(f"Test year: {TEST_YEAR}")
    print(f"Regions: {(len(lat_edges) - 1) * len(lon_starts)}")
    print(f"Buffer: {BUFFER_DEGREES} degrees around each held-out region")
    print("\nFold  Region                  Test cells  Positives  ROC-AUC raw  ROC-AUC cal")

    fold_number = 0
    for lat_band in range(len(lat_edges) - 1):
        lat_min, lat_max = lat_edges[lat_band], lat_edges[lat_band + 1]

        for lon_start in lon_starts:
            fold_number += 1
            core_mask, expanded_mask = make_region_masks(
                lat, lon, lat_min, lat_max, lon_start
            )
            train_mask = ~expanded_mask

            n_test = int(core_mask.sum())
            if n_test == 0:
                continue

            X_train = np.vstack(
                [features[y][train_mask] for y in TRAIN_YEARS]
            )
            y_train = np.concatenate(
                [labels[y][train_mask] for y in TRAIN_YEARS]
            )

            if np.unique(y_train).size < 2:
                print(f"Skipping fold {fold_number}: training data has one class.")
                continue

            model = make_model()
            model.fit(X_train, y_train)

            X_cal = np.vstack(
                [features[y][train_mask] for y in CALIBRATION_YEARS]
            )
            y_cal = np.concatenate(
                [labels[y][train_mask] for y in CALIBRATION_YEARS]
            )
            p_cal = model.predict_proba(X_cal)[:, 1]

            if np.unique(y_cal).size < 2:
                print(f"Skipping fold {fold_number}: calibration data has one class.")
                continue

            calibrator = fit_calibrator(p_cal, y_cal)

            X_test = features[TEST_YEAR][core_mask]
            y_test = labels[TEST_YEAR][core_mask]
            p_raw = model.predict_proba(X_test)[:, 1]
            p_calibrated = calibrator.predict_proba(logit(p_raw))[:, 1]

            # Stationary historical-rate baseline; all inputs precede 2025.
            past_counts = counts[: TEST_YEAR - START_YEAR]
            mean_count = past_counts.mean(axis=0)
            p_baseline = 1.0 - np.exp(-mean_count[core_mask])

            region_name = (
                f"lat_{lat_min}_to_{lat_max}_"
                f"lon_{lon_start}_to_{lon_start + 60}"
            )

            region_rows.append(
                {
                    "fold": fold_number,
                    "region": region_name,
                    "latitude_min": lat_min,
                    "latitude_max": lat_max,
                    "longitude_start": lon_start,
                    "longitude_end": lon_start + 60,
                    "buffer_degrees": BUFFER_DEGREES,
                    "test_cells": n_test,
                    "positive_cells": int(y_test.sum()),
                    "positive_rate": float(y_test.mean()),
                    "ROC_AUC_raw": safe_auc(y_test, p_raw),
                    "ROC_AUC_calibrated": safe_auc(y_test, p_calibrated),
                    "ROC_AUC_baseline": safe_auc(y_test, p_baseline),
                    "PR_AUC_raw": safe_ap(y_test, p_raw),
                    "PR_AUC_calibrated": safe_ap(y_test, p_calibrated),
                    "PR_AUC_baseline": safe_ap(y_test, p_baseline),
                    "Brier_raw": float(brier_score_loss(y_test, p_raw)),
                    "Brier_calibrated": float(
                        brier_score_loss(y_test, p_calibrated)
                    ),
                    "Brier_baseline": float(
                        brier_score_loss(y_test, p_baseline)
                    ),
                    "Top5_recall_raw": top_five_percent_recall(p_raw, y_test),
                    "Top5_recall_calibrated": top_five_percent_recall(
                        p_calibrated, y_test
                    ),
                    "Top5_recall_baseline": top_five_percent_recall(
                        p_baseline, y_test
                    ),
                }
            )

            prediction_frames.append(
                pd.DataFrame(
                    {
                        "fold": fold_number,
                        "region": region_name,
                        "lat": lat[core_mask],
                        "lon": lon[core_mask],
                        "observed_2025": y_test,
                        "ml_raw": p_raw,
                        "ml_calibrated": p_calibrated,
                        "historical_baseline": p_baseline,
                    }
                )
            )

            auc_raw = safe_auc(y_test, p_raw)
            auc_cal = safe_auc(y_test, p_calibrated)
            print(
                f"{fold_number:>4}  {region_name:<24}"
                f"{n_test:>7}  {int(y_test.sum()):>9}"
                f"  {auc_raw:>11.3f}  {auc_cal:>11.3f}"
            )

    if not region_rows:
        raise RuntimeError("No spatial folds completed. Check the catalogue and settings.")

    regions = pd.DataFrame(region_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)

    regions.to_csv(REGION_OUTPUT, index=False)
    predictions.to_csv(PREDICTIONS_OUTPUT, index=False)

    summary_rows = []
    for method, score_col in (
        ("ML raw", "ml_raw"),
        ("ML calibrated", "ml_calibrated"),
        ("Historical Poisson baseline", "historical_baseline"),
    ):
        y = predictions["observed_2025"].to_numpy()
        p = predictions[score_col].to_numpy()

        summary_rows.append(
            {
                "method": method,
                "regions_completed": len(regions),
                "test_cells": len(predictions),
                "positive_cells": int(y.sum()),
                "positive_rate": float(y.mean()),
                "pooled_ROC_AUC": safe_auc(y, p),
                "pooled_PR_AUC": safe_ap(y, p),
                "pooled_Brier": float(brier_score_loss(y, p)),
                "pooled_log_loss": float(
                    log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))
                ),
                "mean_region_ROC_AUC": float(regions[
                    {
                        "ML raw": "ROC_AUC_raw",
                        "ML calibrated": "ROC_AUC_calibrated",
                        "Historical Poisson baseline": "ROC_AUC_baseline",
                    }[method]
                ].mean()),
                "mean_region_top5_recall": float(regions[
                    {
                        "ML raw": "Top5_recall_raw",
                        "ML calibrated": "Top5_recall_calibrated",
                        "Historical Poisson baseline": "Top5_recall_baseline",
                    }[method]
                ].mean()),
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("\nSpatial validation summary (held-out 2025 regions):")
    print(summary.to_string(index=False, formatters={
        "positive_rate": "{:.2%}".format,
        "pooled_ROC_AUC": "{:.3f}".format,
        "pooled_PR_AUC": "{:.3f}".format,
        "pooled_Brier": "{:.5f}".format,
        "pooled_log_loss": "{:.5f}".format,
        "mean_region_ROC_AUC": "{:.3f}".format,
        "mean_region_top5_recall": "{:.1%}".format,
    }))

    print("\nSaved:")
    print(f"  {REGION_OUTPUT}")
    print(f"  {SUMMARY_OUTPUT}")
    print(f"  {PREDICTIONS_OUTPUT}")
    print("\nImportant: this is retrospective spatial validation, not an operational forecast.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
