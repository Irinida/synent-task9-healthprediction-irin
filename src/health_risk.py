"""
src/health_risk.py
-------------------
Rule-based abnormal parameter detection and risk flagging.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple


# ── Reference ranges (WHO / standard clinical thresholds) ─────────────────────
THRESHOLDS = {
    # Blood
    "hemoglobin":       {"low": 12.0, "high": 17.5, "unit": "g/dL"},
    "rbc_count":        {"low": 3.8,  "high": 6.0,  "unit": "million/µL"},
    "wbc":              {"low": 4500, "high": 11000, "unit": "/µL"},
    "platelets":        {"low": 150000, "high": 450000, "unit": "/µL"},
    "glucose":          {"low": 70,   "high": 126,  "unit": "mg/dL"},
    "blood_urea":       {"low": 5,    "high": 40,   "unit": "mg/dL"},
    "creatinine":       {"low": 0.5,  "high": 1.4,  "unit": "mg/dL"},
    "sodium":           {"low": 136,  "high": 145,  "unit": "mEq/L"},
    "potassium":        {"low": 3.5,  "high": 5.0,  "unit": "mEq/L"},
    # Urine
    "albumin":          {"low": None, "high": 0,    "unit": "scale 0-5"},
    "sugar":            {"low": None, "high": 0,    "unit": "scale 0-5"},
    "specific_gravity": {"low": 1.005,"high": 1.030,"unit": ""},
    "blood_pressure":   {"low": 60,   "high": 90,   "unit": "mm Hg"},
    "packed_cell_volume": {"low": 36, "high": 54,   "unit": "%"},
}

DISEASE_RULES = {
    "Anemia": {
        "criteria": [
            ("hemoglobin", "low"),
            ("rbc_count",  "low"),
            ("packed_cell_volume", "low"),
        ],
        "min_criteria": 1,
    },
    "Diabetes": {
        "criteria": [
            ("glucose", "high"),
            ("sugar",   "high"),
        ],
        "min_criteria": 1,
    },
    "Chronic Kidney Disease": {
        "criteria": [
            ("creatinine",  "high"),
            ("blood_urea",  "high"),
            ("albumin",     "high"),
        ],
        "min_criteria": 2,
    },
}


# ── Core functions ─────────────────────────────────────────────────────────────

def flag_abnormal(row: pd.Series) -> Dict[str, str]:
    """
    Given a single patient row, return a dict of {parameter: 'low'|'high'|'normal'}
    for every parameter that has a defined threshold.
    """
    flags = {}
    for param, limits in THRESHOLDS.items():
        if param not in row.index:
            continue
        val = row[param]
        if pd.isna(val):
            continue
        low, high = limits["low"], limits["high"]
        if low is not None and val < low:
            flags[param] = "low"
        elif high is not None and val > high:
            flags[param] = "high"
        else:
            flags[param] = "normal"
    return flags


def assess_disease_risk(flags: Dict[str, str]) -> Dict[str, float]:
    """
    Apply rule-based logic to produce a risk percentage for each disease.
    Returns {disease_name: risk_percentage (0–100)}.
    """
    risks = {}
    for disease, rule in DISEASE_RULES.items():
        criteria = rule["criteria"]
        min_needed = rule["min_criteria"]
        matched = sum(
            1 for (param, direction) in criteria
            if flags.get(param) == direction
        )
        risk_pct = min(100, round((matched / len(criteria)) * 100))
        risks[disease] = {
            "risk_pct": risk_pct,
            "is_risk": matched >= min_needed,
            "matched_criteria": matched,
            "total_criteria": len(criteria),
        }
    return risks


def health_score(row: pd.Series) -> Tuple[int, str]:
    """
    Compute a composite health score (0–100) and category label.

    Penalty system:
      - Each 'low' or 'high' flag deducts points based on severity.
    """
    flags = flag_abnormal(row)
    abnormal_count = sum(1 for v in flags.values() if v != "normal")
    total = len(flags) if flags else 1

    base = 100
    deduction_per_flag = 100 / max(total, 1)
    score = max(0, round(base - abnormal_count * deduction_per_flag))

    if score >= 80:
        category = "Healthy ✅"
    elif score >= 60:
        category = "Moderate Risk ⚠️"
    else:
        category = "High Risk 🚨"

    return score, category


def analyse_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorised risk analysis across the whole dataset.
    Appends: health_score, health_category, risk_anemia, risk_diabetes, risk_ckd columns.
    """
    results = []
    for _, row in df.iterrows():
        flags = flag_abnormal(row)
        risks = assess_disease_risk(flags)
        score, category = health_score(row)
        results.append({
            "health_score":    score,
            "health_category": category,
            "risk_anemia":     risks.get("Anemia", {}).get("risk_pct", 0),
            "risk_diabetes":   risks.get("Diabetes", {}).get("risk_pct", 0),
            "risk_ckd":        risks.get("Chronic Kidney Disease", {}).get("risk_pct", 0),
        })
    return df.join(pd.DataFrame(results, index=df.index))
