# 🩺 AI-Based Blood & Urine Test Analyzer for Disease Prediction

> **Disclaimer:** This project is intended solely for **educational and internship purposes** and must not be used as a substitute for professional medical diagnosis or treatment decisions.

---

## 📌 Project Overview

An AI-powered healthcare analytics system that analyzes blood and urine test reports to predict potential diseases and provide actionable health insights.

**Predicted Conditions:**
- 🔴 Chronic Kidney Disease (CKD)
- 🟠 Diabetes
- 🟡 Anemia

---

## 🗂️ Repository Structure

```
synent-task9-healthprediction/
├── data/
│   ├── raw/                   # Original datasets
│   └── processed/             # Cleaned datasets
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda_visualization.ipynb
│   ├── 03_health_risk_analysis.ipynb
│   ├── 04_recommendation_engine.ipynb
│   └── 05_ml_disease_prediction.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── health_risk.py
│   ├── recommendation_engine.py
│   └── ml_models.py
├── app/
│   └── streamlit_app.py       # Main dashboard
├── models/
│   └── saved_models/          # Trained .pkl model files
├── reports/
│   └── eda_report.html
├── docs/
│   └── project_documentation.md
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/synent-task9-healthprediction.git
cd synent-task9-healthprediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Datasets
Place the following datasets inside `data/raw/`:
- [Chronic Kidney Disease Dataset](https://www.kaggle.com/datasets/mansoordaku/ckdisease)
- [Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)
- [Anemia Dataset](https://www.kaggle.com/datasets/biswaranjanrao/anemia-dataset)

### 4. Run Notebooks (in order)
```bash
jupyter notebook notebooks/
```

### 5. Launch the Streamlit Dashboard
```bash
streamlit run app/streamlit_app.py
```

---

## 📊 Features

| Feature | Description |
|---|---|
| 🧹 Data Cleaning | Handles missing values, outliers, type conversion |
| 📈 EDA | Distributions, correlation heatmaps, disease patterns |
| ⚠️ Risk Detection | Flags abnormal hemoglobin, glucose, creatinine, etc. |
| 🤖 ML Prediction | Random Forest, Logistic Regression, Decision Tree, XGBoost |
| 💯 Health Score | 0–100 score with Healthy / Moderate / High Risk bands |
| 💊 Recommendations | Personalized diet and lifestyle suggestions |
| 📋 Dashboard | Interactive Streamlit app with CSV upload |

---

## 🧪 Datasets & Parameters

| Parameter | Description |
|---|---|
| Hemoglobin (Hb) | Oxygen-carrying protein in blood |
| RBC | Red Blood Cell count |
| WBC | White Blood Cell count |
| Platelets | Blood clotting cells |
| Glucose | Blood sugar level |
| Creatinine | Kidney function indicator |
| Blood Urea | Waste product level |
| Albumin | Protein level in urine |
| Specific Gravity | Urine concentration |

---

## 📉 Model Performance (Targets)

| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | ~85% | ~0.84 |
| Decision Tree | ~88% | ~0.87 |
| Random Forest | ~93% | ~0.92 |
| XGBoost | ~94% | ~0.93 |

---

## 🛠️ Technologies

| Category | Tools |
|---|---|
| Programming | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-Learn, XGBoost |
| Deployment | Streamlit |
| Notebooks | Jupyter / Google Colab |

---

## 👤 Author

**Irin** — Synent Internship Task 9

---

## 📄 License

This project is for educational purposes only. See [LICENSE](LICENSE) for details.
