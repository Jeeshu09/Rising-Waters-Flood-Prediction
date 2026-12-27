# Rising Waters - Flood Prediction

Educational machine learning application using historical rainfall
and weather data to classify flood-related patterns.

[Live Demo](https://rising-waters-flood-prediction-bmy4.onrender.com)

> Not a real-time forecast or emergency warning system.

## Features

- Random Forest classification
- Ten weather and rainfall inputs
- Sample data loading
- Dataset range validation
- Responsive interface
- Reproducible model training
- Automated backend testing

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, Flask |
| Machine Learning | Scikit-learn, Random Forest |
| Data Processing | Pandas, NumPy, StandardScaler |
| Testing | Python unittest |
| Deployment | Render, Gunicorn |

## Dataset

115 records, 10 features, 99 no-flood cases,
16 flood cases and no missing values.

Dataset provenance and external generalization have
not been independently verified.

## Model Evaluation

| Metric | Holdout test | 5-fold CV mean |
|---|---:|---:|
| Accuracy | 95.65% | 98.26% |
| Precision | 100% | 96% |
| Recall | 66.67% | 93.33% |
| F1-score | 80% | 93.78% |

### Confusion Matrix

| Actual / Predicted | No flood | Flood |
|---|---:|---:|
| No flood | 20 | 0 |
| Flood | 1 | 2 |

The stratified holdout contains 23 records.
One flood case was missed. These results do not establish
real-world forecasting reliability.

The deployment model is trained on the full dataset.
Demo samples are not unseen test examples.

## Architecture

Browser -> Flask -> Input validation ->
StandardScaler -> Random Forest -> Result

## Run Locally

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python train_model.py
    PORT=5050 python app.py

Open http://127.0.0.1:5050

## Automated Testing

    python -m unittest discover -s tests -v

12 automated tests passed.

## Project Structure

- Dataset/ - Historical dataset
- Model/ - Model, scaler and metrics
- Notebook/ - Original exploratory analysis
- train_model.py - Model training
- app.py - Flask backend
- templates/ - Web pages
- static/ - Website assets
- tests/ - Automated tests

## Limitations

- Small, imbalanced dataset
- No live weather API
- Limited training data ranges
- Not validated for emergency decisions

## Developed By

Jeeshitha Sai Vistamsetty
B.Tech CSE, SRM University AP

Internship Project


## Model Analytics

[Live Analytics Dashboard](https://rising-waters-flood-prediction-bmy4.onrender.com/analytics)

- Dataset class distribution
- Five ML models and majority baseline
- Repeated stratified five-fold cross-validation
- Accuracy, precision, recall and F1-score
- Balanced accuracy and average precision
- Random Forest feature importance
- Holdout confusion matrix

The class-weighted Random Forest achieved
98.96% mean accuracy and 95.66% mean F1-score
across 25 cross-validation evaluations.

Flood recall remained 93.67%, equal to the
standard Random Forest.

The deployed model remains unchanged.
These results are internal dataset evaluations,
not independent real-world validation.

### Regenerate Analytics

    python compare_models.py
    python analyze_features.py
