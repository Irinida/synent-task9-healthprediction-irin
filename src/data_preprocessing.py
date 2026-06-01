"""
src/data_preprocessing.py
--------------------------
Data cleaning and preprocessing for blood/urine test datasets.
"""

import pandas as pd
import numpy as np


# ── Column name normalisation maps ────────────────────────────────────────────
CKD_RENAME = {
    "age": "age", "bp": "blood_pressure", "sg": "specific_gravity",
    "al": "albumin", "su": "sugar", "rbc": "rbc", "pc": "pus_cells",
    "pcc": "pus_cell_clumps", "ba": "bacteria", "bgr": "glucose",
    "bu": "blood_urea", "sc": "creatinine", "sod": "sodium",
    "pot": "potassium", "hemo": "hemoglobin", "pcv": "packed_cell_volume",
    "wc": "wbc", "rc": "rbc_count", "htn": "hypertension",
    "dm": "diabetes_mellitus", "cad": "coronary_artery_disease",
    "appet": "appetite", "pe": "pedal_edema", "ane": "anemia",
    "classification": "disease_label",
}

NORMAL_RANGES = {
    "hemoglobin":      {"male": (13.5, 17.5), "female": (12.0, 15.5)},
    "glucose":         {"all":  (70,   99)},
    "creatinine":      {"male": (0.74, 1.35), "female": (0.59, 1.04)},
    "blood_urea":      {"all":  (7,    25)},
    "wbc":             {"all":  (4500, 11000)},
    "rbc_count":       {"male": (4.5,  5.9),  "female": (4.1,  5.1)},
    "albumin":         {"all":  (0,    0)},      # 0 = normal (no albumin in urine)
    "specific_gravity":{"all":  (1.005, 1.030)},
}


# ── CKD dataset ───────────────────────────────────────────────────────────────

def load_ckd(path: str) -> pd.DataFrame:
    """Load and lightly clean the Kaggle CKD CSV."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df.rename(columns=CKD_RENAME, inplace=True)

    # Replace '?' and '\t?' placeholders
    df.replace(["?", "\t?", "\t"], np.nan, inplace=True)

    # Numeric columns
    numeric_cols = [
        "age", "blood_pressure", "specific_gravity", "albumin", "sugar",
        "glucose", "blood_urea", "creatinine", "sodium", "potassium",
        "hemoglobin", "packed_cell_volume", "wbc", "rbc_count",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Binary / categorical encoding
    binary_map = {"yes": 1, "no": 0, "present": 1, "notpresent": 0,
                  "normal": 1, "abnormal": 0, "good": 1, "poor": 0,
                  "ckd": 1, "notckd": 0}
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip().str.lower().map(binary_map)

    df = _impute(df, numeric_cols)
    df = _remove_outliers(df, numeric_cols)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ── Diabetes dataset ──────────────────────────────────────────────────────────

def load_diabetes(path: str) -> pd.DataFrame:
    """Load and clean the diabetes prediction dataset."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    numeric_cols = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    # Zero values that are biologically impossible → NaN
    impossible_zero = ["bmi", "blood_glucose_level"]
    for col in impossible_zero:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)

    df = _impute(df, numeric_cols)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ── Anemia dataset ────────────────────────────────────────────────────────────

def load_anemia(path: str) -> pd.DataFrame:
    """Load and clean the anemia dataset."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns]
    df = _impute(df, numeric_cols)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _impute(df: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
    """Median imputation for numeric, mode for categorical."""
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        if col in numeric_cols:
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)
    return df


def _remove_outliers(df: pd.DataFrame, cols: list, z_thresh: float = 3.5) -> pd.DataFrame:
    """Winsorise extreme values beyond z_thresh standard deviations."""
    for col in cols:
        if col not in df.columns:
            continue
        mean, std = df[col].mean(), df[col].std()
        if std == 0:
            continue
        lower, upper = mean - z_thresh * std, mean + z_thresh * std
        df[col] = df[col].clip(lower, upper)
    return df


def get_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact statistical summary of a cleaned dataframe."""
    summary = df.describe().T
    summary["missing"] = df.isnull().sum()
    summary["missing_%"] = (df.isnull().sum() / len(df) * 100).round(2)
    return summary
