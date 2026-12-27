"""
QuakeScope: spatial feature-ablation experiment for the 2025 earthquake-cell target.

Run from the QuakeScope project folder:
    python feature_ablation.py

Uses the same spatial holdout protocol and HistGradientBoosting settings as
validate_spatial.py. It compares feature groups on identical geographic folds.

Outputs:
    feature_ablation_summary.csv
    feature_ablation_by_region.csv

This is retrospective model analysis, not an operational earthquake forecast.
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
SUMMARY_OUTPUT = Path("feature_ablation_summary.csv")
REGION_OUTPUT = Path("feature_ablation_by_region.csv")

FEATURE_NAMES = [
    "Cell historical mean",
    "Cell previous-year count",
    "Cell previous-5-year mean",
    "250 km historical mean",
    "250 km previous-year count",
    "250 km previous-5-year mean",
    "700 km historical mean",
    "700 km previous-year count",
    "700 km previous-5-year mean",
]

# Indices follow the exact column order in validate_spatial.py's make_features().
ABLATIONS = {
    "All 9 features (full model)": list(range(9)),
    "Cell-only (3 features)": [0, 1, 2],
    "250 km-only (3 features)": [3, 4, 5],
    "700 km-only (3 features)": [6, 7, 8],
    "Long-term historical means only": [0, 3, 6],
    "Recent-window features only": [1, 2, 4, 5, 7, 8],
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
    clean = clean[clean["year"].between(START_YEAR, TEST_YEAR)]

    lat_idx = np.clip(
        np.floor((clean["latitude"].to_numpy() + 90) / 2).astype(int),
        0, NLAT - 1,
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
            "quakes.csv not found. Run this script from your QuakeScope project folder."
        )

    print("Loading earthquake catalogue...")
    df = pd.read_csv(DATA_FILE)
    required = {"time", "latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"quakes.csv is missing columns: {sorted(missing)}")

    counts = build_yearly_counts(df)

    lat = np.repeat(np.arange(-89, 90, 2), NLON).astype(float)
    lon = np.tile(np.arange(-179, 180, 2), NLAT).astype(float)
    xyz = make_unit_xyz(lat, lon)

    print("Building spatial smoothers and historical features...")
    smoothers = [make_smoother(xyz, 250), make_smoother(xyz, 700)]
    needed_years = sorted(set(TRAIN_YEARS + CALIBRATION_YEARS + [TEST_YEAR]))
    features = {
        year: make_features(counts, year, smoothers)
        for year in needed_years
    }
    labels = {
        year: (counts[year - START_YEAR] > 0).astype(np.uint8)
        for year in needed_years
    }

    lat_edges = [-90, -30, 30, 90]
    lon_starts = [-180, -120, -60, 0, 60, 120]
    region_rows = []
    prediction_frames = []

    print("\nFeature ablation: same 18-region spatial holdout, 8-degree buffer")
    print(f"Training: {TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} | "
          f"Calibration: {CALIBRATION_YEARS[0]}-{CALIBRATION_YEARS[-1]} | "
          f"Test: {TEST_YEAR}")
    print("Each model variant is evaluated on the same eligible folds.")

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

            y_train = np.concatenate([labels[y][train_mask] for y in TRAIN_YEARS])
            y_cal = np.concatenate([labels[y][train_mask] for y in CALIBRATION_YEARS])
            y_test = labels[TEST_YEAR][core_mask]

            if np.unique(y_train).size < 2 or np.unique(y_cal).size < 2:
                print(f"Fold {fold_number:2d} skipped: one class in train/calibration.")
                continue

            region_name = (
                f"lat_{lat_min}_to_{lat_max}_"
                f"lon_{lon_start}_to_{lon_start + 60}"
            )
            print(f"\nFold {fold_number:2d}: {region_name} "
                  f"({int(y_test.sum())} positive test cells)")

            for variant, selected in ABLATIONS.items():
                X_train_full = np.vstack(
                    [features[y][train_mask] for y in TRAIN_YEARS]
                )
                X_cal_full = np.vstack(
                    [features[y][train_mask] for y in CALIBRATION_YEARS]
                )
                X_test_full = features[TEST_YEAR][core_mask]

                X_train = X_train_full[:, selected]
                X_cal = X_cal_full[:, selected]
                X_test = X_test_full[:, selected]

                model = make_model()
                model.fit(X_train, y_train)

                p_cal = model.predict_proba(X_cal)[:, 1]
                calibrator = fit_calibrator(p_cal, y_cal)
                p_raw = model.predict_proba(X_test)[:, 1]
                p_calibrated = calibrator.predict_proba(logit(p_raw))[:, 1]

                region_rows.append({
                    "variant": variant,
                    "features_used": len(selected),
                    "feature_names": "; ".join(FEATURE_NAMES[i] for i in selected),
                    "fold": fold_number,
                    "region": region_name,
                    "test_cells": n_test,
                    "positive_cells": int(y_test.sum()),
                    "ROC_AUC_raw": safe_auc(y_test, p_raw),
                    "PR_AUC_raw": safe_ap(y_test, p_raw),
                    "Brier_raw": float(brier_score_loss(y_test, p_raw)),
                    "log_loss_raw": float(log_loss(
                        y_test, np.clip(p_raw, 1e-6, 1 - 1e-6), labels=[0, 1]
                    )),
                    "Top5_recall_raw": top_five_percent_recall(p_raw, y_test),
                    "ROC_AUC_calibrated": safe_auc(y_test, p_calibrated),
                    "PR_AUC_calibrated": safe_ap(y_test, p_calibrated),
                    "Brier_calibrated": float(brier_score_loss(y_test, p_calibrated)),
                    "log_loss_calibrated": float(log_loss(
                        y_test, np.clip(p_calibrated, 1e-6, 1 - 1e-6), labels=[0, 1]
                    )),
                    "Top5_recall_calibrated": top_five_percent_recall(
                        p_calibrated, y_test
                    ),
                })

                prediction_frames.append(pd.DataFrame({
                    "variant": variant,
                    "fold": fold_number,
                    "region": region_name,
                    "observed_2025": y_test,
                    "raw_score": p_raw,
                    "calibrated_score": p_calibrated,
                }))

                auc = safe_auc(y_test, p_raw)
                print(f"  {variant:<38} raw AUC={auc:.3f}")

    if not region_rows:
        raise RuntimeError("No spatial folds completed.")

    by_region = pd.DataFrame(region_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    by_region.to_csv(REGION_OUTPUT, index=False)

    summary_rows = []
    for variant, group in predictions.groupby("variant", sort=False):
        y = group["observed_2025"].to_numpy()
        for score_type, score_col in (
            ("raw", "raw_score"),
            ("calibrated", "calibrated_score"),
        ):
            p = group[score_col].to_numpy()
            region_subset = by_region[by_region["variant"] == variant]
            suffix = "raw" if score_type == "raw" else "calibrated"
            summary_rows.append({
                "variant": variant,
                "score_type": score_type,
                "features_used": int(region_subset["features_used"].iloc[0]),
                "regions_completed": int(region_subset["fold"].nunique()),
                "test_cells": len(y),
                "positive_cells": int(y.sum()),
                "positive_rate": float(y.mean()),
                "pooled_ROC_AUC": safe_auc(y, p),
                "pooled_PR_AUC": safe_ap(y, p),
                "pooled_Brier": float(brier_score_loss(y, p)),
                "pooled_log_loss": float(log_loss(
                    y, np.clip(p, 1e-6, 1 - 1e-6)
                )),
                "mean_region_ROC_AUC": float(
                    region_subset[f"ROC_AUC_{suffix}"].mean()
                ),
                "mean_region_Top5_recall": float(
                    region_subset[f"Top5_recall_{suffix}"].mean()
                ),
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    display_cols = [
        "variant", "score_type", "features_used", "regions_completed",
        "pooled_ROC_AUC", "pooled_PR_AUC", "pooled_Brier",
        "pooled_log_loss", "mean_region_Top5_recall",
    ]
    print("\nFeature-ablation summary (lower Brier/log loss is better; higher AUC/recall is better):")
    print(summary[display_cols].to_string(
        index=False,
        formatters={
            "pooled_ROC_AUC": "{:.3f}".format,
            "pooled_PR_AUC": "{:.3f}".format,
            "pooled_Brier": "{:.5f}".format,
            "pooled_log_loss": "{:.5f}".format,
            "mean_region_Top5_recall": "{:.1%}".format,
        },
    ))
    print("\nSaved:")
    print(f"  {SUMMARY_OUTPUT}")
    print(f"  {REGION_OUTPUT}")
    print("\nInterpretation: retrospective feature comparison only; not an operational forecast.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
