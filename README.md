# 🌍 QuakeScope — Global Earthquake Risk Explorer

**A geospatial machine-learning project for exploring global earthquake activity and historical seismic risk patterns through an interactive 3D globe.**

QuakeScope analyzes historical **M5.5+ earthquakes** and uses geospatial machine learning to score the globe on a 2° × 2° grid. It combines historical seismic activity, spatial smoothing, and temporal features to explore patterns in earthquake occurrence.

> ⚠️ **Research Disclaimer:** QuakeScope is an educational and research visualization. Its scores are not calibrated earthquake probabilities, and it cannot predict the exact location or time of future earthquakes. It is not an operational warning system.

---

## ✨ Features

- 🌐 **Interactive 3D Globe** — Explore global seismic risk scores geographically.
- 📍 **Spatial Risk Grid** — View model scores across 2° × 2° grid cells.
- 🔎 **Cell Inspection** — Click grid cells to inspect their information.
- 🏆 **Top 10 Areas** — Explore the highest-scoring grid cells.
- 🌋 **Historical Earthquake Markers** — Explore earthquake activity by year.
- 🎛️ **Interactive Controls** — Search regions, toggle the risk layer, control rotation, and reset the globe.
- 📊 **Machine Learning Analysis** — Compare model performance against historical and logistic-regression baselines.

---

## 🧠 Machine Learning Architecture

QuakeScope uses a `HistGradientBoostingClassifier` trained on historical earthquake activity.

### Feature engineering

The model uses nine features organized into three groups:

| Feature group | Description |
|---|---|
| Cell-level features | Historical activity within the target grid cell |
| 250 km spatial features | Seismic activity smoothed over nearby areas |
| 700 km spatial features | Broader regional seismic activity |

Each group includes long-term historical activity and recent temporal windows.

### Model workflow

1. Retrieve and cache earthquake catalogue data from USGS.
2. Organize earthquake events into a global 2° × 2° grid.
3. Generate spatial and temporal features.
4. Train the HistGradientBoosting classifier.
5. Evaluate against historical and logistic-regression baselines.
6. Generate risk scores for the target year.
7. Visualize the results using an interactive 3D globe.

---

## 📊 Model Evaluation

QuakeScope was evaluated using multiple validation experiments rather than relying only on training accuracy.

### 1. Temporal validation

A walk-forward validation strategy tested eight held-out years (2018–2025).

| Metric | HistGradientBoosting | Historical Poisson |
|---|---:|---:|
| ROC-AUC | **0.972** | 0.946 |
| PR-AUC | **0.487** | 0.479 |
| Brier Score | **0.01091** | 0.01142 |
| Log Loss | **0.04013** | 0.05032 |
| Top-5% Recall | 79.7% | **79.8%** |

The model achieved stronger ROC-AUC, PR-AUC, Brier score, and log loss than the historical Poisson baseline. The baseline had a marginally higher Top-5% recall.

### 2. Spatial validation

A geographic holdout experiment evaluated the model across 18 regions using a geographic buffer around each held-out region.

| Metric | HistGradientBoosting | Historical Poisson |
|---|---:|---:|
| ROC-AUC | **0.972** | 0.939 |
| PR-AUC | 0.482 | **0.483** |
| Brier Score | **0.01077** | 0.01108 |
| Log Loss | **0.03985** | 0.05151 |
| Mean regional ROC-AUC | **0.956** | 0.906 |

The model improved most reported metrics, while the historical baseline had a marginally higher PR-AUC.

### 3. Strong baseline comparison

The model was also compared with Logistic Regression and spatially smoothed historical-rate baselines.

| Method | ROC-AUC | PR-AUC |
|---|---:|---:|
| HistGradientBoosting | **0.972** | **0.487** |
| Logistic Regression | 0.956 | 0.441 |
| Historical cell Poisson | 0.946 | 0.479 |
| 250 km Poisson | 0.955 | 0.352 |
| 700 km Poisson | 0.904 | 0.217 |

### 4. Feature ablation

Feature ablation experiments examined the contribution of different feature groups.

The full nine-feature model achieved a mean annual ROC-AUC of 0.972 across eight temporal test years. The long-term historical-means-only model achieved 0.973, while removing the 250 km historical mean reduced ROC-AUC to 0.970.

These results suggest that long-term seismic history provides a strong predictive signal in this dataset.

---

## 🛠️ Technology Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Scientific Computing:** SciPy
- **Visualization:** Globe.gl, HTML, JavaScript
- **Data Source:** USGS FDSN Earthquake API
- **Version Control:** Git and GitHub

---

## 📁 Project Structure

```text
QuakeScope/
│
├── quake_risk.py
├── globe.html
├── quakes.csv
├── risk_2027.csv
├── requirements.txt
├── README.md
├── .gitignore
│
├── validate_quakescope.py
├── validate_spatial.py
├── feature_importance.py
├── feature_ablation.py
├── multi_year_ablation.py
├── compare_strong_baselines.py
│
├── feature_importance_2025.csv
├── feature_ablation_summary.csv
├── feature_ablation_by_region.csv
├── multi_year_ablation_summary.csv
├── multi_year_ablation_by_year.csv
├── strong_baseline_summary.csv
├── strong_baseline_by_year.csv
├── spatial_validation_summary.csv
├── spatial_validation_by_region.csv
├── spatial_validation_predictions_2025.csv
│
└── report/
    └── QuakeScope_Research_Report.md
```

---

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or newer
- Git
- Modern web browser

### 1. Clone the repository

```bash
git clone https://github.com/UrbanMythos/QuakeScope.git
cd QuakeScope
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux/macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

```bash
python quake_risk.py
```

### 5. Explore the dashboard

Open `globe.html` in a modern browser.

An internet connection is required because the dashboard loads Globe.gl and geographic boundary data from public CDNs.

---

## 🔬 Research and Validation

The repository includes additional scripts for reproducible experiments:

| Script | Purpose |
|---|---|
| `validate_quakescope.py` | Walk-forward temporal validation |
| `validate_spatial.py` | Geographic holdout validation |
| `feature_importance.py` | Permutation feature importance |
| `feature_ablation.py` | Spatial feature ablation |
| `multi_year_ablation.py` | Multi-year temporal ablation |
| `compare_strong_baselines.py` | Comparison with stronger baselines |

Detailed methodology and experimental findings are available in:

`report/QuakeScope_Research_Report.md`

---

## 📡 Data Source

Earthquake catalogue data is obtained from the **USGS FDSN Earthquake Event Service**.

- Source: https://earthquake.usgs.gov/fdsnws/event/1/
- Minimum magnitude: 5.5
- Event type: Earthquake

The project caches the downloaded catalogue in `quakes.csv` to avoid unnecessary repeated downloads.

---

## ⚠️ Limitations

- Earthquakes cannot currently be predicted at an exact location and time.
- Model scores are not calibrated probabilities.
- Historical seismic activity does not fully represent all physical processes involved in earthquakes.
- Temporal and spatial validation results are retrospective and do not establish operational forecasting ability.
- Geographic holdout validation still uses historical observations from held-out regions when constructing historical features, because those observations would be available at prediction time.

**QuakeScope should never be used for emergency decisions or public earthquake warnings.**

---

## 👨‍💻 Author

**Shivang Dwivedi**

GitHub: https://github.com/UrbanMythos

---

⭐ If you find this project interesting, consider giving the repository a star!