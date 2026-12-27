# Hydrological Machine Learning Research

## Objective

Investigate more reliable hydrological classification using
documented datasets, observed measurements, chronological
evaluation and meaningful baseline comparisons.

These experiments are separate from the original deployed
educational flood classifier. They do not replace or independently
validate that classifier.

## Dataset Sources

| Dataset | Source | Purpose |
|---|---|---|
| IFI-Impacts | [Zenodo](https://zenodo.org/records/16994648) | Reported flood events |
| IMD Kerala and Mahe rainfall | [India Meteorological Department](https://imdpune.gov.in/cmpg/subdivrainfall/keralamahe.html) | Historical rainfall |
| INDOFLOODS | [Zenodo](https://zenodo.org/records/14584655) | Flood severity classification |
| CAMELS-IND v2.2 | [Zenodo](https://zenodo.org/records/14999580) | Observed daily streamflow and rainfall |

Raw and generated datasets are not redistributed in this repository.
Users must obtain data from the respective publishers and comply
with their attribution, licensing and usage requirements.

## Research Experiments

### Experiment 1: Monthly Reported Flood Onset

- 660 monthly records covering 1968-2022.
- Previous-month and cumulative historical rainfall features.
- Chronological training, validation and testing.
- 20 positive test months.
- Test accuracy: 63.54%.
- Test recall: 35.00%.

The labels represent explicitly reported flood onsets.
Absence of a report does not establish absence of flooding.
Reporting frequency changes over time.

Result: insufficient evidence for operational forecasting.

### Experiment 2: Flood Severity Classification

- INDOFLOODS dataset with 4,548 recorded events.
- 2,919 Flood and 1,629 Severe Flood records.
- Antecedent rainfall features.
- Temporal and held-out station evaluation.
- Held-out station test accuracy: 50.00%.
- Severe-flood recall: 52.63%.

The dataset contains reported flood events, not confirmed
non-flood observations.

Result: insufficient generalization from rainfall features alone.

### Experiment 3: Next-Day Observed High-Flow Classification

Source: CAMELS-IND version 2.2.

- 242 catchments available in the sufficient-streamflow archive.
- 2,746,844 valid streamflow observations before feature filtering.
- 2,686,938 usable catchment-day records.
- 235 eligible catchments after screening.
- Only observed streamflow is used.
- LSTM-generated streamflow is excluded.

High-flow is defined as observed streamflow exceeding the
catchment-specific 95th percentile calculated exclusively from
training-period observations.

Features use rainfall and streamflow available through the
previous day relative to the prediction target.

Missing values are excluded rather than fabricated.

## Chronological Evaluation

| Split | Period | Records | Positive cases |
|---|---|---:|---:|
| Training | 1980-2004 | 1,720,942 | 86,187 |
| Validation | 2005-2010 | 453,574 | 27,566 |
| Testing | 2011-2020 | 512,422 | 25,196 |

Logistic Regression and Histogram Gradient Boosting were
compared using validation average precision.

Decision thresholds were selected using validation F2-score.
The selected model was evaluated on the later test period.

## Test Performance

| Metric | Persistence | Optimized baseline | Gradient Boosting |
|---|---:|---:|---:|
| Precision | 74.31% | 59.99% | 58.20% |
| Recall | 74.42% | 82.00% | 87.36% |
| F1-score | 74.37% | 69.29% | 69.86% |
| F2-score | 74.40% | 76.39% | 79.40% |
| Balanced accuracy | 86.55% | 89.58% | 92.06% |
| Average precision | 77.22% | 77.22% | 81.60% |

Gradient Boosting test accuracy: 96.29%.
Gradient Boosting ROC-AUC: 0.9826.

The optimized baseline comparison was added as a supplementary
analysis after the initial experiment. Its decision threshold
was selected on validation data rather than test outcomes.

### New High-Flow Onset Detection

Among days where current streamflow is below or at the threshold:

| Metric | Optimized baseline | Gradient Boosting |
|---|---:|---:|
| Precision | 20.73% | 25.61% |
| Recall | 29.62% | 51.57% |
| F1-score | 24.39% | 34.22% |

The model improves sensitivity, but false positives and
missed onset events remain substantial.

## Reproduce the Experiments

Use Python 3.12 and install the recorded dependencies:

```bash
python -m venv .research-venv
source .research-venv/bin/activate
pip install -r research/requirements.txt
```

Place the following files in research/data or an external data directory:

- India_Flood_Inventory_v3.csv
- imd_kerala_rainfall.html
- floodevents_indofloods.csv
- precipitation_variables_indofloods.csv
- metadata_indofloods.csv
- CAMELS_IND_Catchments_Streamflow_Sufficient.zip

Configure an external data directory if needed:

    export RISING_WATERS_RESEARCH_DIR="/path/to/research-data"

Run these commands from the repository root:

    python research/build_monthly_dataset.py
    python research/train_monthly_model.py
    python research/train_severity_model.py
    python research/build_highflow_dataset.py
    python research/train_highflow_model.py
    python research/evaluate_highflow_baseline.py

Generated datasets and reports are written to the configured
data directory. Committed aggregate reports are in [results](results/).
Numerical differences may occur across platforms.

## Limitations

- High-flow exceedance is a proxy, not verified flood occurrence.
- Missing observations may introduce selection bias.
- Catchment-day records are not statistically independent.
- Independent geographical and prospective validation remain pending.
- Model scores are not calibrated flood probabilities.
- The original classifier's dataset provenance and flood recall
  limitations remain unresolved.
- This research is not an operational flood warning system.

The original deployed model remains unchanged.

## References

- [CAMELS-IND publication](https://essd.copernicus.org/articles/17/461/2025/)
- [CAMELS-IND v2.2 dataset](https://zenodo.org/records/14999580)
- [INDOFLOODS dataset](https://zenodo.org/records/14584655)
- [IFI-Impacts dataset](https://zenodo.org/records/16994648)
- [IMD historical rainfall](https://imdpune.gov.in/cmpg/subdivrainfall/keralamahe.html)
