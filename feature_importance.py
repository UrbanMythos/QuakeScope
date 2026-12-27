"""
QuakeScope: permutation feature importance using the 2025 spatial holdout.
Run from the project folder: python feature_importance.py

Uses the same spatial folds, 8-degree buffer, features and model settings as
validate_spatial.py. Reports mean decrease in held-out ROC-AUC when each
feature is shuffled. This is model interpretation, not causal inference.
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

START_YEAR, TEST_YEAR = 1990, 2025
TRAIN_YEARS = list(range(2000, 2023))
NLAT, NLON = 90, 180
NCELL = NLAT * NLON
EARTH_RADIUS_KM = 6371.0
BUFFER_DEGREES = 8.0
N_REPEATS = 5
DATA_FILE = Path("quakes.csv")
OUTPUT_FILE = Path("feature_importance_2025.csv")

FEATURE_NAMES = [
    "Cell historical mean count",
    "Cell previous-year count",
    "Cell previous-5-year mean count",
    "250 km smoothed historical mean",
    "250 km smoothed previous-year count",
    "250 km smoothed previous-5-year mean",
    "700 km smoothed historical mean",
    "700 km smoothed previous-year count",
    "700 km smoothed previous-5-year mean",
]

def make_unit_xyz(lat, lon):
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    return np.column_stack((np.cos(lat_r)*np.cos(lon_r),
                            np.cos(lat_r)*np.sin(lon_r), np.sin(lat_r)))

def make_smoother(xyz, sigma_km):
    sigma = sigma_km / EARTH_RADIUS_KM
    tree = cKDTree(xyz)
    d = tree.sparse_distance_matrix(tree, 3*sigma, output_type="ndarray")
    weights = sparse.csr_matrix(
        (np.exp(-0.5*(d["v"]/sigma)**2), (d["i"], d["j"])),
        shape=(NCELL, NCELL))
    sums = np.asarray(weights.sum(axis=1)).ravel()
    return sparse.diags(1.0/sums) @ weights

def build_yearly_counts(df):
    years = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.year
    clean = df.copy()
    clean["year"] = years
    clean = clean.dropna(subset=["year", "latitude", "longitude"])
    clean["year"] = clean["year"].astype(int)
    clean = clean[clean["year"].between(START_YEAR, TEST_YEAR)]
    lat_idx = np.clip(np.floor((clean["latitude"].to_numpy()+90)/2).astype(int), 0, NLAT-1)
    lon_idx = np.floor((clean["longitude"].to_numpy()+180)/2).astype(int) % NLON
    cell_idx = lat_idx*NLON + lon_idx
    counts = np.zeros((TEST_YEAR-START_YEAR+1, NCELL), dtype=np.float32)
    np.add.at(counts, (clean["year"].to_numpy()-START_YEAR, cell_idx), 1)
    return counts

def make_features(counts, target_year, smoothers):
    past = counts[:target_year-START_YEAR]
    base = [past.mean(axis=0), past[-1], past[-5:].mean(axis=0)]
    blocks = list(base)
    for smoother in smoothers:
        blocks.extend(smoother @ values for values in base)
    return np.column_stack(blocks).astype(np.float32)

def make_model():
    return HistGradientBoostingClassifier(
        max_iter=90, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=200, early_stopping=False, random_state=0)

def make_region_masks(lat, lon, lat_min, lat_max, lon_start):
    lon_offset = (lon-(lon_start-BUFFER_DEGREES)) % 360.0
    lon_in_buffer = lon_offset < (60.0+2*BUFFER_DEGREES)
    core = ((lat >= lat_min) & (lat < lat_max) &
            (((lon-lon_start) % 360.0) < 60.0))
    expanded = ((lat >= max(-90.0, lat_min-BUFFER_DEGREES)) &
                (lat < min(90.0, lat_max+BUFFER_DEGREES)) & lon_in_buffer)
    return core, expanded

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError("quakes.csv not found. Run from the QuakeScope project folder.")
    print("Loading earthquake catalogue...")
    df = pd.read_csv(DATA_FILE)
    required = {"time", "latitude", "longitude"}
    missing = required-set(df.columns)
    if missing:
        raise ValueError(f"quakes.csv is missing columns: {sorted(missing)}")
    counts = build_yearly_counts(df)

    lat = np.repeat(np.arange(-89, 90, 2), NLON).astype(float)
    lon = np.tile(np.arange(-179, 180, 2), NLAT).astype(float)
    xyz = make_unit_xyz(lat, lon)
    print("Building spatial smoothers and historical features...")
    smoothers = [make_smoother(xyz, 250), make_smoother(xyz, 700)]
    years_needed = TRAIN_YEARS + [2025]
    features = {y: make_features(counts, y, smoothers) for y in years_needed}
    labels = {y: (counts[y-START_YEAR] > 0).astype(np.uint8) for y in years_needed}

    rng = np.random.default_rng(42)
    importance = {name: [] for name in FEATURE_NAMES}
    lat_edges, lon_starts = [-90, -30, 30, 90], [-180, -120, -60, 0, 60, 120]
    fold = 0
    print("\\nRunning spatial holdout permutation importance...")
    for band in range(3):
        for lon_start in lon_starts:
            fold += 1
            lat_min, lat_max = lat_edges[band], lat_edges[band+1]
            core, expanded = make_region_masks(lat, lon, lat_min, lat_max, lon_start)
            train_mask = ~expanded
            X_train = np.vstack([features[y][train_mask] for y in TRAIN_YEARS])
            y_train = np.concatenate([labels[y][train_mask] for y in TRAIN_YEARS])
            X_test, y_test = features[2025][core], labels[2025][core]
            if np.unique(y_train).size < 2 or np.unique(y_test).size < 2:
                print(f"Fold {fold}/18 skipped: only one class in train or test.")
                continue
            model = make_model()
            model.fit(X_train, y_train)
            baseline = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            fold_drops = []
            for j, name in enumerate(FEATURE_NAMES):
                drops = []
                for _ in range(N_REPEATS):
                    X_perm = X_test.copy()
                    X_perm[:, j] = rng.permutation(X_perm[:, j])
                    score = roc_auc_score(y_test, model.predict_proba(X_perm)[:, 1])
                    drops.append(float(baseline-score))
                mean_drop = float(np.mean(drops))
                importance[name].append(mean_drop)
                fold_drops.append(mean_drop)
            print(f"Fold {fold:>2}/18 | {lat_min}..{lat_max} lat, "
                  f"{lon_start}..{lon_start+60} lon | AUC {baseline:.3f} "
                  f"| avg drop {np.mean(fold_drops):.5f}")

    rows = []
    for name, vals in importance.items():
        if vals:
            rows.append({
                "feature": name,
                "mean_ROC_AUC_drop": float(np.mean(vals)),
                "std_ROC_AUC_drop": float(np.std(vals, ddof=1)) if len(vals)>1 else 0.0,
                "folds_used": len(vals),
            })
    if not rows:
        raise RuntimeError("No valid spatial folds completed.")
    result = pd.DataFrame(rows).sort_values("mean_ROC_AUC_drop", ascending=False)
    result.to_csv(OUTPUT_FILE, index=False)
    print("\\nFeature importance: larger positive ROC-AUC drops indicate greater model reliance.")
    print(result.to_string(index=False, formatters={
        "mean_ROC_AUC_drop": "{:.5f}".format,
        "std_ROC_AUC_drop": "{:.5f}".format}))
    print(f"\\nSaved: {OUTPUT_FILE}")
    print("Caution: correlated features can share importance; this is not causation.")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
