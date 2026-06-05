# Merlin Pass Churn Prediction & Footfall Analysis

An end-to-end Machine Learning pipeline to predict subscriber churn and analyze the decline in theater footfall for the **Merlin Pass** subscription program caused by competitive streaming services like **Netflix**.

This repository is structured as a production-grade, modular Python codebase to showcase skills in:
- **Feature Engineering** (aggregating behavioral logs, temporal trend velocity, competitor overlap)
- **Model Development** (XGBoost Classifier with grid-search hyperparameter tuning)
- **Model Evaluation** (ROC-AUC, Precision-Recall, Feature Importance)
- **Business Value Modeling** (cost-benefit optimization based on targeting thresholds)
- **Unit Testing** (automated verification using `pytest`)

---

## Business Problem & Scenario

"Merlin Pass" is a movie theater subscription service. Recently, subscriber theater visits (footfall) have been declining due to users spending more time on streaming platforms like Netflix.

### The Objective
Identify subscribers who are at risk of churning (canceling their subscription) in the upcoming month (December 2025) using behavioral data up to November 30, 2025. This allows the marketing team to deploy a targeted retention campaign (promotional offers) to save at-risk customers.

### The Dataset
The pipeline dynamically generates synthetic tables containing realistic customer behaviors:
1. **Subscribers (`subscribers.csv`)**: Demographics (age, gender, region), subscription tier, and signup date.
2. **Theater Visits (`theater_visits.csv`)**: Historical record of every theater visit (date, genre, ticket price saved) up to November 30, 2025.
3. **Netflix Engagement (`netflix_engagement.csv`)**: Monthly tracking logs of self-reported weekly streaming hours.

---

## Project Structure

```
Merlin/
├── data/                             # Created dynamically
│   ├── raw/                          # Raw CSV logs (Subscribers, Visits, Surveys)
│   └── processed/                    # Aggregated features and batch scoring outputs
├── src/                              # Modular Python package
│   ├── config.py                     # Path and hyperparameter configurations
│   ├── data_generator.py             # Scenario-based synthetic data generator
│   ├── features.py                   # Custom Feature Engineering pipeline
│   ├── train.py                      # Training wrapper, CV tuning, and serialization
│   ├── evaluate.py                   # Performance metrics and Business Value curve plots
│   └── inference.py                  # Batch scoring and ranking
├── tests/                            # Automated test suite
│   ├── test_features.py              # Unit tests for feature logic (including edge cases)
│   └── test_train.py                 # Unit tests for training mechanics
├── requirements.txt                  # Python dependencies
├── setup.py                          # Packages src for import
├── main.py                           # Orchestrator to run pipeline end-to-end
└── README.md                         # This file
```

---

## Pipeline Highlights & Methodology

### 1. Data Leakage Prevention (Temporal Splitting)
To prevent temporal data leakage, all features are extracted from the **Observation Window** (Jan 1, 2025 - Nov 30, 2025). The target label (`churn_label`) measures whether the subscriber cancels in the subsequent **Prediction Window** (Dec 1, 2025 - Dec 31, 2025).

### 2. Feature Engineering
We construct 24 distinct features across four core dimensions:
- **Demographics**: Subscriber Age, Monthly Fee, and Region.
- **Tenure**: Total subscription duration (`tenure_days`).
- **Recency, Frequency, Monetary (RFM)**:
  - `days_since_last_visit`: Recency of theater visits.
  - `total_visits`, `visits_last_30d`, `visits_last_90d`, `visits_last_180d`: Frequency.
  - `total_savings` / `savings_per_visit`: Value retrieved from the pass.
- **Activity Velocity (Behavioral Trends)**:
  - `visit_velocity`: Ratio of `visits_last_30d / (visits_last_90d / 3.0)`. A low velocity (< 1.0) captures a declining usage trend.
- **Competitor Overlap (Netflix)**:
  - `mean_netflix_hours`: Average weekly streaming hours.
  - `netflix_to_theater_ratio`: Ratio of Netflix weekly hours to weekly theater visits.

### 3. Model Development
- We train an **XGBoost Classifier** to handle nonlinear interactions (e.g. high Netflix usage + drop in visits = high risk).
- **Hyperparameter Tuning**: We perform a 3-fold cross-validated grid search over learning rate, tree depth, and estimators.
- **Imbalance Mitigation**: The model employs scale position weights based on target frequency to handle class imbalance.

### 4. Business Value Model (Lift Analysis)
Rather than evaluating the model solely on abstract metrics like ROC-AUC, we implement a **Business Value Curve**:
- **Baseline Cost**: Doing nothing results in losing `$25.00/month` for every subscriber who churns.
- **Intervention**: Targeting a subscriber with a promo costs `$5.00` (e.g., ticket/popcorn voucher). We assume a **40% success rate** in retaining targeted churners.
- **Optimization**: By plotting Net Savings against the classification probability threshold, we find the mathematically optimal cutoff that maximizes retained revenue and minimizes wasted promo spend.

---

## Getting Started

### Installation
1. Clone or download this project folder.
2. Open your terminal in the `Merlin` project root.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Install package in development mode:
   ```bash
   pip install -e .
   ```

### Execution
Run the end-to-end orchestrator:
```bash
python main.py
```
This single command executes the following steps:
1. Generates 6,000 synthetic subscribers with realistic behaviors.
2. Extracts and aggregates features, saving them to `data/processed/feature_matrix.csv`.
3. Conducts hyperparameter tuning and trains the best model, saving it to `models/churn_model.joblib`.
4. Saves evaluation reports and figures to the `reports/` folder.
5. Scores active subscribers and outputs a prioritized retention contact list in `data/processed/batch_predictions.csv` sorted by risk.

### Testing
Run the unit test suite:
```bash
pytest
```

---

## Sample Reports generated

Once run, look in `reports/` for:
- `classification_report.txt`: Precision, Recall, and F1-score details.
- `confusion_matrix.png`: Heatmap showing true/false predictions.
- `roc_pr_curves.png`: Standard performance evaluation charts.
- `feature_importances.png`: Chart demonstrating which behaviors (like Netflix hours and visit velocity) drove the model's predictions.
- `business_savings_curve.png`: Financial optimization chart demonstrating maximum net revenue saved.
