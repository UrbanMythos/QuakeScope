# QuakeScope --- Global Earthquake Risk Explorer

## Retrospective Geospatial Machine-Learning Research Report

**Project type:** Educational geospatial machine-learning and
visualization project\
**Primary model:** Histogram-based Gradient Boosting Classifier\
**Catalogue:** USGS earthquake event catalogue, magnitude 5.5 and above\
**Spatial unit:** 2° × 2° latitude--longitude grid cell\
**Temporal evaluation:** Walk-forward tests for 2018--2025\
**Spatial evaluation:** Geographic holdout test for 2025

------------------------------------------------------------------------

## Abstract

QuakeScope is an educational geospatial machine-learning project that
uses historical M5.5+ earthquake activity to score 2° × 2° grid cells
and display the resulting scores on an interactive 3D globe. The
modelling task is deliberately limited: for each grid cell and target
calendar year, the model classifies whether the cell records at least
one catalogue earthquake during that year. It does not attempt to
predict an earthquake's exact time, magnitude, or location.

The project evaluates a `HistGradientBoostingClassifier` using nine
historical and spatially smoothed count features. Evaluation includes an
eight-year walk-forward experiment, a separate 2025 geographic holdout
experiment, permutation feature importance, feature ablation, and
comparisons against logistic regression and historical-rate baselines.

In the walk-forward experiment, the full model achieved a pooled ROC-AUC
of 0.972 and PR-AUC of 0.487 across the 2018--2025 test years. It
outperformed the tested logistic-regression and smoothed historical-rate
alternatives on ROC-AUC, PR-AUC, Brier score, and log loss. The
historical cell-rate baseline had a marginally higher mean annual top-5%
recall (79.8% versus 79.7%). In the spatial holdout experiment for 2025,
the model achieved pooled ROC-AUC 0.972 and PR-AUC 0.482 across 18
geographic regions.

The results indicate that historical seismicity contains substantial
information for this specific retrospective grid-cell classification
task. They do not establish reliable earthquake prediction, operational
warning capability, or calibrated real-world probabilities. The
dashboard is intended for research communication and education only.

## 1. Project Overview

### 1.1 Objective

QuakeScope explores how historical earthquake activity and spatial
context can be used to rank global grid cells by their
historical-pattern-based score for a future calendar-year event label.

The project combines: - Historical earthquake catalogue processing. -
Spatial aggregation on a global grid. - Spatial smoothing of historical
activity. - Supervised classification. - Time-aware and geography-aware
validation. - Model interpretation and feature ablation. - An
interactive 3D globe dashboard.

### 1.2 Prediction target

The globe is divided into 2° × 2° cells. For each cell and target year,
the binary label is:

-   **Positive (1):** at least one catalogue event occurs in that cell
    during the target calendar year.
-   **Negative (0):** no catalogue event occurs in that cell during the
    target calendar year.

The event catalogue is intended to contain earthquakes of magnitude M5.5
or greater. This is a cell-year classification target, not an exact
earthquake prediction task.

### 1.3 Scope and intended use

QuakeScope is a retrospective research and educational visualization. It
is not an operational earthquake forecast, warning system,
emergency-management product, or basis for safety decisions.

## 2. Data and Preprocessing

### 2.1 Data source

The project obtains its earthquake event catalogue from the USGS FDSN
earthquake event service. The project query specifies a minimum
magnitude of 5.5.

The local catalogue audit reported: - **18,158 events** - Minimum
magnitude: **5.5** - Mean magnitude: **5.874** - Standard deviation:
**0.423** - Maximum magnitude: **9.1** - Events below M5.5: **0**

This confirms that the inspected local `quakes.csv` cache contains no
events below the intended magnitude threshold.

### 2.2 Temporal and spatial aggregation

Events are assigned to calendar years using their event timestamps.
Latitude and longitude are mapped to a global 2° × 2° grid. The grid
contains:

-   90 latitude bands.
-   180 longitude sectors.
-   16,200 cells in total.

For each year and cell, the pipeline counts the number of catalogue
events assigned to that cell. These annual counts form the historical
input from which features and labels are constructed.

### 2.3 Data caveat

The validation scripts rely on the local catalogue already satisfying
the M5.5+ filter; they do not independently apply a magnitude filter
when constructing yearly counts. The separate cache audit is therefore
an important provenance check. If the catalogue is replaced or
refreshed, the magnitude filter should be checked again before reusing
the validation results.

## 3. Feature Engineering

The full model uses nine features. They are built from earthquake counts
strictly before the target year.

  -----------------------------------------------------------------------
  Feature group           Feature                 Description
  ----------------------- ----------------------- -----------------------
  Cell-level              Cell historical mean    Mean annual event count
                                                  in the same grid cell
                                                  across available prior
                                                  years

  Cell-level              Cell previous-year      Event count in the cell
                          count                   in the immediately
                                                  preceding year

  Cell-level              Cell previous-5-year    Mean annual event count
                          mean                    in the cell across the
                                                  preceding five years

  250 km spatial          250 km historical mean  Spatially smoothed
                                                  historical mean count

  250 km spatial          250 km previous-year    Spatially smoothed
                          count                   previous-year count

  250 km spatial          250 km previous-5-year  Spatially smoothed
                          mean                    five-year mean count

  700 km spatial          700 km historical mean  Broad-scale spatially
                                                  smoothed historical
                                                  mean

  700 km spatial          700 km previous-year    Broad-scale spatially
                          count                   smoothed previous-year
                                                  count

  700 km spatial          700 km previous-5-year  Broad-scale spatially
                          mean                    smoothed five-year mean
  -----------------------------------------------------------------------

Spatial smoothing uses Gaussian distance weights on the sphere. The two
smoothing scales represent more local context (250 km) and broader
regional context (700 km).

The feature design captures three kinds of historical information: 1.
Long-run activity within the cell. 2. More recent activity within the
cell. 3. Historical activity in the surrounding region at two spatial
scales.

All feature values for a target year are computed from earlier years,
not from the target year's labels.

## 4. Modelling Approach

### 4.1 Primary classifier

The primary model is `HistGradientBoostingClassifier` from scikit-learn.
The validation and ablation scripts use the following settings:

``` text
max_iter=90
learning_rate=0.05
max_leaf_nodes=15
min_samples_leaf=200
early_stopping=False
random_state=0
```

The classifier is trained on the nine features. Its purpose is to
produce a ranking score for the binary cell-year target.

### 4.2 Calibration

The temporal and spatial validation workflows also fit a logistic
(Platt-style) calibration model using predictions from preceding
calibration years. Calibration is kept separate from the held-out test
year.

Calibration did not materially change ROC-AUC or top-5% recall in the
reported experiments. Reliability-bin analysis showed that calibration
was not uniformly accurate across all score ranges. Consequently, this
report does not treat the displayed scores as dependable real-world
probabilities.

### 4.3 Evaluation metrics

-   **ROC-AUC:** measures ranking/discrimination between positive and
    negative cell-year examples.
-   **PR-AUC / average precision:** summarizes precision--recall
    performance and is especially informative under class imbalance.
-   **Brier score:** mean squared error of probabilistic predictions;
    lower is better.
-   **Log loss:** penalizes inaccurate probability estimates; lower is
    better.
-   **Top-5% recall:** fraction of positive cells captured among the
    highest-scoring 5% of cells, as defined by the evaluation scripts.

The positive rate in the pooled temporal evaluation was approximately
1.63%, so the task is strongly imbalanced. Metrics should be interpreted
together rather than relying on ROC-AUC alone.

## 5. Temporal Validation: Walk-Forward Evaluation

### 5.1 Protocol

The walk-forward experiment evaluates eight held-out calendar years,
2018 through 2025. For each test year Y:

-   Train a fresh model using years 2000 through Y−3.
-   Fit the calibrator using years Y−2 and Y−1.
-   Evaluate once on year Y.

Each test year contains 16,200 grid cells. This protocol ensures that
the model and calibration stage use information from before the held-out
year.

### 5.2 Year-by-year ROC-AUC

    Test year   ROC-AUC
  ----------- ---------
         2018     0.966
         2019     0.975
         2020     0.968
         2021     0.974
         2022     0.967
         2023     0.977
         2024     0.979
         2025     0.973

The yearly ROC-AUC values range from approximately 0.966 to 0.979. This
indicates relatively consistent retrospective ranking performance across
the eight tested years.

### 5.3 Pooled temporal results

  ---------------------------------------------------------------------------------------
  Method                      ROC-AUC       PR-AUC        Brier     Log loss  Mean annual
                                                                                   top-5%
                                                                                   recall
  ---------------------- ------------ ------------ ------------ ------------ ------------
  HistGradientBoosting          0.972        0.487      0.01091      0.04013        79.7%
  --- raw                                                                    

  HistGradientBoosting          0.972        0.484      0.01091      0.04007        79.7%
  --- calibrated                                                             

  Historical cell-rate          0.946        0.479      0.01142      0.05032        79.8%
  Poisson                                                                    
  ---------------------------------------------------------------------------------------

The full model improves ROC-AUC, PR-AUC, Brier score, and log loss
relative to the historical cell-rate baseline. The baseline has a very
slightly higher mean annual top-5% recall (79.8% versus 79.7%). The
model should therefore not be described as winning every metric.

The raw model has a higher PR-AUC than the calibrated version in this
run. Calibration changes the probability-scale metrics only slightly and
does not change ranking metrics such as ROC-AUC.

## 6. Spatial Holdout Validation

### 6.1 Protocol

A separate spatial validation experiment tests the 2025 target year:

-   Training years: 2000--2022.
-   Calibration years: 2023--2024.
-   Test year: 2025.
-   The globe is divided into 18 contiguous geographic core regions:
    three latitude bands by six longitude sectors.
-   Each core region is held out in turn.
-   The core region and an 8° geographic buffer are excluded from model
    training and calibration.

Historical earthquake-count features remain available globally,
including for held-out regions, because those observations would be
known before the prediction year. This experiment tests generalization
to geographically held-out labels; it does not test prediction in
regions with no historical information.

### 6.2 Summary

  ----------------------------------------------------------------------------------------------------------------
  Method                   Regions     Test   Positives   Positive    Pooled   Pooled     Brier  Log loss     Mean
                                      cells                   rate   ROC-AUC   PR-AUC                       region
                                                                                                            top-5%
                                                                                                            recall
  ---------------------- --------- -------- ----------- ---------- --------- -------- --------- --------- --------
  HistGradientBoosting          18   16,200         257      1.59%     0.972    0.482   0.01077   0.03985    71.1%
  --- raw                                                                                                 

  HistGradientBoosting          18   16,200         257      1.59%     0.972    0.481   0.01074   0.03973    71.1%
  --- calibrated                                                                                          

  Historical Poisson            18   16,200         257      1.59%     0.939    0.483   0.01108   0.05151    70.4%
  baseline                                                                                                
  ----------------------------------------------------------------------------------------------------------------

The model has higher ROC-AUC, Brier score performance, log-loss
performance, and mean regional ROC-AUC than the historical Poisson
baseline. The baseline has a marginally higher pooled PR-AUC (0.483
versus 0.482). The model's mean regional top-5% recall is 71.1%,
compared with 70.4% for the baseline.

One geographic region contained no positive test cells, so ROC-AUC was
undefined for that region. The spatial test covers one held-out year
only and should not be treated as evidence of stable geographic
generalization across all future years.

## 7. Feature Importance

Permutation feature importance was evaluated using the 2025 spatial
holdout folds. For each feature, the analysis measured the average
decrease in held-out ROC-AUC after shuffling that feature.

  Feature                                  Mean ROC-AUC decrease   Standard deviation
  -------------------------------------- ----------------------- --------------------
  250 km smoothed historical mean                        0.12479              0.06682
  Cell historical mean count                             0.03694              0.03927
  250 km smoothed previous-5-year mean                   0.00426              0.01229
  700 km smoothed historical mean                        0.00257              0.00433
  700 km smoothed previous-5-year mean                   0.00154              0.00472
  700 km smoothed previous-year count                    0.00059              0.00158
  Cell previous-5-year mean count                        0.00019              0.00068
  Cell previous-year count                              −0.00001              0.00015
  250 km smoothed previous-year count                   −0.00012              0.00213

The 250 km smoothed historical mean is the leading feature in this
experiment, followed by the cell's historical mean count. Recent-window
features have small average importance in this particular spatial
holdout analysis.

These values are model-dependent and are not causal effects. Features
are correlated, and independently shuffling a spatial feature can
disrupt the spatial structure of the data. The leading feature's
standard deviation across folds is also substantial, indicating
variation by region.

## 8. Feature Ablation

### 8.1 Spatial feature ablation: 2025

The spatial ablation experiment compares feature groups using the same
18-region geographic holdout design.

  ---------------------------------------------------------------------------------
  Feature           Features     Pooled     Pooled      Brier   Log loss       Mean
  configuration                 ROC-AUC     PR-AUC                           region
                                                                             top-5%
                                                                             recall
  --------------- ---------- ---------- ---------- ---------- ---------- ----------
  All 9 features           9      0.972      0.482    0.01077    0.03985      71.1%

  Cell-only                3      0.934      0.458    0.01084    0.04213      69.5%

  250 km-only              3      0.955      0.324    0.01249    0.04759      56.9%

  700 km-only              3      0.895      0.159    0.01420    0.06062      24.0%

  Long-term                3      0.972      0.451    0.01092    0.04009      70.9%
  historical                                                             
  means only                                                             

  Recent-window            6      0.959      0.427    0.01144    0.04433      61.3%
  features only                                                          

  Without 250 km           8      0.968      0.481    0.01076    0.04050      72.7%
  historical mean                                                        
  ---------------------------------------------------------------------------------

The long-term historical means-only variant reaches the same rounded
ROC-AUC as the full model in this one-year spatial experiment, but its
PR-AUC and probability-error metrics are worse. The full feature set has
the strongest overall balance in this spatial comparison, although the
eight-feature variant has a slightly higher mean region top-5% recall.

### 8.2 Multi-year temporal feature ablation: 2018--2025

A second ablation experiment repeats the walk-forward protocol across
all eight temporal test years. The summary below reports averages of
annual metrics, not pooled metrics.

  ---------------------------------------------------------------------------------
  Feature               Mean       Std.       Mean       Mean       Mean       Mean
  configuration       annual     annual     annual     annual annual log     annual
                     ROC-AUC    ROC-AUC     PR-AUC      Brier       loss     top-5%
                                                                             recall
  --------------- ---------- ---------- ---------- ---------- ---------- ----------
  All 9 features       0.972      0.005      0.493    0.01091    0.04013      79.7%

  Long-term            0.973      0.005      0.484    0.01099    0.04026      79.7%
  historical                                                             
  means only                                                             

  Without 250 km       0.970      0.006      0.490    0.01094    0.04060      79.5%
  historical mean                                                        
  ---------------------------------------------------------------------------------

The long-term-only variant has a slightly higher mean annual ROC-AUC
after rounding, but the full model has better mean annual PR-AUC, Brier
score, and log loss. Removing the 250 km historical mean reduces mean
annual ROC-AUC and worsens mean annual log loss. The full nine-feature
model is therefore retained as the primary model, with the
long-term-only model serving as a useful simpler benchmark.

## 9. Stronger Baseline Comparison

The temporal baseline experiment uses the same walk-forward splits as
the primary temporal evaluation. It compares the full
HistGradientBoosting model with logistic regression and three
historical-rate baselines.

  ---------------------------------------------------------------------------------------
  Method                      ROC-AUC       PR-AUC        Brier     Log loss  Mean annual
                                                                                   top-5%
                                                                                   recall
  ---------------------- ------------ ------------ ------------ ------------ ------------
  HistGradientBoosting          0.972        0.487      0.01091      0.04013        79.7%
  --- raw                                                                    

  HistGradientBoosting          0.972        0.484      0.01091      0.04007        79.7%
  --- calibrated                                                             

  LogisticRegression ---        0.956        0.441      0.01237      0.05561        71.1%
  raw                                                                        

  LogisticRegression ---        0.950        0.439      0.01238      0.05571        71.1%
  calibrated                                                                 

  Historical cell               0.946        0.479      0.01142      0.05032        79.8%
  Poisson                                                                    

  250 km smoothed               0.955        0.352      0.01334      0.05081        66.0%
  Poisson                                                                    

  700 km smoothed               0.904        0.217      0.01491      0.06352        49.2%
  Poisson                                                                    
  ---------------------------------------------------------------------------------------

The HistGradientBoosting model achieves the highest ROC-AUC and PR-AUC
among the listed alternatives and the best Brier and log-loss values in
this comparison. The historical cell Poisson baseline has a slightly
higher mean annual top-5% recall (79.8% versus 79.7%).
HistGradientBoosting also achieves higher ROC-AUC than the tested
logistic regression in each of the eight held-out years.

These results support selecting HistGradientBoosting as the primary
model for this dataset and target definition. They do not establish that
it is universally superior to other modelling approaches.

## 10. Model Selection and Interpretation

The full nine-feature HistGradientBoosting model is retained as the
primary QuakeScope model because:

1.  It performs consistently across the eight temporal test years.
2.  It outperforms the tested logistic-regression and smoothed
    historical-rate baselines on the principal pooled discrimination and
    probability-error metrics.
3.  It performs competitively in the 2025 spatial holdout experiment.
4.  The multi-year ablation shows that the full model has better mean
    annual PR-AUC, Brier score, and log loss than the long-term-only
    variant.
5.  Removing the 250 km historical mean produces a small but measurable
    decline in several multi-year metrics.

The model's strong reliance on long-term historical seismicity is an
important interpretation. The results suggest that the model primarily
learns persistent spatial patterns in the historical catalogue, rather
than a reliable short-term precursor signal. This is an interpretation
of the experiments, not a claim about earthquake physics or causality.

## 11. Limitations

The following limitations are essential to interpreting the results:

-   **Not exact earthquake prediction:** the target is whether a 2° × 2°
    cell has at least one M5.5+ catalogue event in a calendar year. The
    model does not predict exact time, magnitude, or epicentre.
-   **Retrospective evaluation:** all reported metrics come from
    historical held-out years and regions. They do not guarantee future
    performance.
-   **Class imbalance:** only about 1.6% of cell-year examples are
    positive in the reported evaluations. PR-AUC and ranking metrics are
    important alongside ROC-AUC.
-   **Calibration uncertainty:** the calibration experiment uses only
    two preceding years per temporal fold. Reliability analysis was not
    uniformly accurate, so displayed scores should not be interpreted as
    trustworthy probabilities.
-   **Spatial holdout scope:** the 2025 geographic holdout excludes core
    regions and an 8° buffer from training and calibration labels, but
    historical feature information remains available globally. It is not
    a test of regions with no historical observations.
-   **One spatial test year:** the geographic holdout experiment
    evaluates 2025 only.
-   **Feature-importance caveats:** correlated features and spatial
    structure can affect permutation importance. Importance is not
    causal evidence.
-   **Catalogue dependence:** completeness, reporting practices,
    magnitude estimates, and future data revisions can affect the event
    catalogue and derived labels.
-   **Grid resolution:** 2° × 2° cells are broad geographic units and
    can combine areas with different tectonic settings and exposure.
-   **No operational validation:** the project has not been validated
    for emergency response, public warnings, or risk-management
    decisions.

## 12. Conclusion

QuakeScope demonstrates a complete educational geospatial
machine-learning workflow: USGS catalogue ingestion, global spatial
aggregation, temporal and spatial feature engineering, supervised
classification, leakage-aware retrospective evaluation, baseline
comparison, feature interpretation, and interactive visualization.

Across the 2018--2025 walk-forward evaluation, the HistGradientBoosting
model achieved pooled ROC-AUC 0.972 and PR-AUC 0.487. The 2025 spatial
holdout experiment produced pooled ROC-AUC 0.972 across 18 geographic
regions. Feature experiments indicate that long-term historical
seismicity is the dominant signal in the current feature set.

The most defensible conclusion is that historical seismicity patterns
can support retrospective ranking of grid cells for this narrowly
defined annual event-label task. The results do not show that
earthquakes can be predicted at an exact place and time, and the
dashboard scores must not be interpreted as calibrated probabilities or
warnings.

## 13. Reproducibility and Project Files

The project repository includes the dashboard and analysis scripts. The
principal experiment scripts are:

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `quake_risk.py`                     Main model workflow, score output,
                                      and dashboard generation

  `validate_quakescope.py`            Eight-year walk-forward temporal
                                      validation

  `validate_spatial.py`               2025 geographic holdout validation

  `feature_importance.py`             Permutation feature importance

  `feature_ablation.py`               2025 spatial feature ablation

  `multi_year_ablation.py`            2018--2025 temporal feature
                                      ablation

  `compare_strong_baselines.py`       Logistic regression and
                                      historical-rate baseline comparison

  `globe.html`                        Interactive 3D globe dashboard

  `quakes.csv`                        Cached USGS earthquake catalogue

  `risk_2027.csv`                     Current 2027 cell-score output
  -----------------------------------------------------------------------

Install the project dependencies from `requirements.txt`, run scripts
from the project directory, and retain the generated CSV outputs to make
the reported experiments auditable.

## Data Source

USGS Earthquake Hazards Program --- FDSN Event Web Service:\
https://earthquake.usgs.gov/fdsnws/event/1/

Consult the USGS catalogue metadata and service documentation when
refreshing or redistributing the dataset.

------------------------------------------------------------------------

**Research integrity note:** All numerical results in this report are
transcribed from the recorded QuakeScope experiment outputs available
during report preparation. Summary metrics are labelled as pooled or
mean annual according to the corresponding experiment. Values are
rounded for readability.
