"""
src/ml_models.py
-----------------
Machine learning disease prediction pipeline.
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "saved_models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ── Feature engineering ────────────────────────────────────────────────────────

CKD_FEATURES = [
    "age", "blood_pressure", "specific_gravity", "albumin", "sugar",
    "glucose", "blood_urea", "creatinine", "sodium", "potassium",
    "hemoglobin", "packed_cell_volume", "wbc", "rbc_count",
    "hypertension", "diabetes_mellitus", "anemia",
]

DIABETES_FEATURES = [
    "gender", "age", "hypertension", "heart_disease",
    "bmi", "HbA1c_level", "blood_glucose_level",
]

ANEMIA_FEATURES = ["gender", "hemoglobin", "mch", "mchc", "mcv"]


def prepare_features(df: pd.DataFrame, feature_cols: list, target_col: str):
    """Select features, encode categoricals, drop rows missing the target."""
    df = df.copy()
    df.dropna(subset=[target_col], inplace=True)

    available = [c for c in feature_cols if c in df.columns]
    X = df[available].copy()

    # Encode any remaining object columns
    for col in X.select_dtypes(include="object").columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    X.fillna(X.median(numeric_only=True), inplace=True)
    y = df[target_col]
    return X, y, available


# ── Model factory ──────────────────────────────────────────────────────────────

def _build_models():
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("clf", DecisionTreeClassifier(random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ]),
    }
    if HAS_XGB:
        models["XGBoost"] = Pipeline([
            ("clf", XGBClassifier(
                n_estimators=200, learning_rate=0.05,
                use_label_encoder=False, eval_metric="logloss",
                random_state=42, n_jobs=-1,
            )),
        ])
    return models


# ── Training & evaluation ──────────────────────────────────────────────────────

def train_evaluate(X, y, disease_name: str, save: bool = True) -> pd.DataFrame:
    """
    Train all models, evaluate on a held-out test set, and optionally save the best.

    Returns a DataFrame with metrics for each model.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    records = []
    best_model, best_f1 = None, -1

    for name, pipeline in _build_models().items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        auc  = roc_auc_score(y_test, y_prob) if y_prob is not None and len(np.unique(y_test)) == 2 else np.nan

        records.append({
            "Model": name, "Disease": disease_name,
            "Accuracy": round(acc, 4), "Precision": round(prec, 4),
            "Recall": round(rec, 4), "F1 Score": round(f1, 4),
            "ROC-AUC": round(auc, 4) if not np.isnan(auc) else "N/A",
        })

        if f1 > best_f1:
            best_f1 = f1
            best_model = (name, pipeline)

    if save and best_model:
        fname = disease_name.lower().replace(" ", "_") + "_model.pkl"
        joblib.dump(best_model[1], os.path.join(MODELS_DIR, fname))
        print(f"  ✅ Saved best model ({best_model[0]}) → {fname}")

    return pd.DataFrame(records)


# ── Inference ──────────────────────────────────────────────────────────────────

def load_model(disease_name: str):
    """Load a saved model pipeline from disk."""
    fname = disease_name.lower().replace(" ", "_") + "_model.pkl"
    path = os.path.join(MODELS_DIR, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model found at {path}. Train the model first.")
    return joblib.load(path)


def predict_single(row: dict, disease_name: str, feature_cols: list) -> dict:
    """
    Predict disease probability for a single patient record (dict).

    Returns {disease_name, prediction (0/1), probability (0–100)}.
    """
    model = load_model(disease_name)
    X = pd.DataFrame([row])[feature_cols]
    X.fillna(X.median(numeric_only=True), inplace=True)
    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][1]) * 100 if hasattr(model, "predict_proba") else None
    return {
        "disease":     disease_name,
        "prediction":  pred,
        "probability": round(prob, 1) if prob is not None else None,
    }
