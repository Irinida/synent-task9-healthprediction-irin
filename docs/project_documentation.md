# Project Documentation
## AI-Based Blood & Urine Test Analyzer

---

### 1. Overview

This project builds an end-to-end healthcare analytics system that:

- Ingests blood/urine test CSV reports
- Flags abnormal medical parameters
- Predicts the risk of Chronic Kidney Disease, Diabetes, and Anemia using ML models
- Computes a composite Health Score (0–100)
- Provides personalised diet and lifestyle recommendations
- Presents everything in an interactive Streamlit dashboard

**Important:** For educational and internship purposes only.

---

### 2. Data Sources

| Dataset | Source | Rows | Target |
|---|---|---|---|
| Chronic Kidney Disease | Kaggle (mansoordaku) | ~400 | CKD / Not CKD |
| Diabetes Prediction | Kaggle (iammustafatz) | ~100k | Diabetic / Not |
| Anemia | Kaggle (biswaranjanrao) | ~1421 | Anaemic / Not |

---

### 3. Workflow

```
Raw Data → Data Cleaning → EDA → Risk Analysis → ML Training → Dashboard
```

#### 3.1 Data Cleaning (`src/data_preprocessing.py`)
- Replace `?` placeholders with `NaN`
- Median imputation for numerics, mode for categoricals
- Winsorisation of outliers (z-score > 3.5)
- Duplicate removal
- Categorical binary encoding

#### 3.2 EDA (`src/eda.py` + Notebook 02)
- Distribution histograms for all blood and urine parameters
- Correlation heatmap
- Box plots stratified by disease label
- Disease frequency charts

#### 3.3 Health Risk Analysis (`src/health_risk.py`)
- Rule-based abnormality detection using WHO/standard reference ranges
- Disease risk percentage calculation
- Composite Health Score

#### 3.4 Recommendation Engine (`src/recommendation_engine.py`)
- Condition-to-recommendation mapping
- Prioritised by urgency (high → moderate → general)
- Covers: diet, lifestyle, referral advice

#### 3.5 ML Models (`src/ml_models.py`)
- Feature engineering and selection
- Stratified 80/20 train-test split
- Pipeline: StandardScaler + Classifier
- Grid search for hyperparameter tuning
- Best model serialised via `joblib`

---

### 4. Health Score Formula

```
base_score = 100
deduction = base_score / total_flagged_parameters
score = max(0, 100 - abnormal_count × deduction)
```

| Score | Category |
|---|---|
| 80–100 | Healthy ✅ |
| 60–79 | Moderate Risk ⚠️ |
| 0–59 | High Risk 🚨 |

---

### 5. Streamlit Dashboard Features

- Manual parameter entry or CSV upload
- Disease risk gauges (Anemia, Diabetes, CKD)
- Parameter status table with normal ranges
- Interactive radar chart
- Downloadable health report (.txt)
- Expandable personalised recommendations

---

### 6. Running the Project

```bash
# Install dependencies
pip install -r requirements.txt

# Run notebooks in order
jupyter notebook notebooks/

# Launch dashboard
streamlit run app/streamlit_app.py
```

---

### 7. Future Enhancements

- PDF blood report ingestion (OCR pipeline)
- Real-time patient monitoring integration
- Doctor consultation recommendation module
- Mobile app (Flutter / React Native)
- Cloud patient history database
- Multi-language support

---

*Irin — Synent Internship Task 9*
