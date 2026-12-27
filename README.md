# QuakeScope — Global Earthquake Risk Explorer

An educational geospatial machine-learning project that scores 2° × 2° grid cells using historical M5.5+ earthquake activity and displays the results on an interactive 3D globe.

## Project files

- `quake_risk.py` — downloads/caches USGS catalogue data, builds spatial-temporal features, trains the model, evaluates it against baselines, and writes the next-year score CSV and interactive dashboard.
- `globe.html` — interactive QuakeScope dashboard generated from the current model output.
- `quakes.csv` — cached historical USGS earthquake catalogue used by the script.
- `risk_2027.csv` — current model output for the 2027 target year.

## Run locally

1. Install Python 3.10+.
2. Create and activate a virtual environment (recommended).
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the model:

   ```bash
   python quake_risk.py
   ```

5. Open `globe.html` in a modern browser.

The script reuses `quakes.csv` if it exists. Delete that cache only if you intentionally want to fetch the catalogue again. The dashboard loads Globe.gl and country boundaries from public CDNs, so an internet connection is needed for the interactive globe and borders.

## Dashboard features

- 3D interactive globe with a 2° × 2° model-score layer
- Click-to-inspect grid cells
- Ranked top-10 areas with fly-to navigation
- Historical earthquake markers with year selection
- Risk-layer toggle, region search, rotation control, and reset view
- Responsive dark dashboard layout

## Method and interpretation

The model uses historical annual event counts and spatially smoothed features, then trains a `HistGradientBoostingClassifier`. The script also compares model ranking performance with simple historical-average baselines using ROC AUC and top-5% hit concentration.

**Important:** the classifier scores are not calibrated probabilities. A displayed score of 80/100 does **not** mean an 80% chance of an earthquake. This is a research/education visualization, not an operational forecast, warning system, or basis for emergency decisions. Earthquakes cannot currently be predicted at an exact place and time.

## Data

The source script queries the USGS FDSN earthquake event service for events of magnitude 5.5 and above. Review the USGS catalogue and its metadata before using the data in formal research.
