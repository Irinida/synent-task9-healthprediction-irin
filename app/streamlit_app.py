"""
app/streamlit_app.py
---------------------
Smart Blood & Urine Test Analyzer — Streamlit Dashboard
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import io
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from src.health_risk import (
    flag_abnormal, assess_disease_risk, health_score, THRESHOLDS
)
from src.recommendation_engine import get_recommendations, format_report

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🩺 Health Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 16px 20px;
        border-left: 5px solid #3498db;
        margin-bottom: 10px;
    }
    .risk-high   { border-left-color: #e74c3c !important; }
    .risk-mod    { border-left-color: #f39c12 !important; }
    .risk-low    { border-left-color: #2ecc71 !important; }
    .score-circle {
        width: 120px; height: 120px; border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-size: 32px; font-weight: 900; margin: auto;
        color: white;
    }
    .disclaimer {
        background: #fff3cd; border: 1px solid #ffc107;
        border-radius: 8px; padding: 12px 18px;
        font-size: 13px; color: #856404; margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/medical-history.png", width=80)
    st.title("🩺 Health Analyzer")
    st.markdown("---")
    mode = st.radio("Input Mode", ["Manual Entry", "Upload CSV"])
    st.markdown("---")
    st.markdown("""
    **Parameters analysed:**
    - Haemoglobin, RBC, WBC
    - Glucose, Creatinine
    - Blood Urea, Albumin
    - Specific Gravity, BP
    """)
    st.markdown("""
    <div class='disclaimer'>
    ⚕️ <strong>Disclaimer:</strong> For educational purposes only.
    Not a substitute for professional medical advice.
    </div>
    """, unsafe_allow_html=True)


# ── Helper: get patient data ───────────────────────────────────────────────────
PARAM_META = {
    "hemoglobin":        ("Haemoglobin (g/dL)",     5.0, 20.0, 13.5),
    "rbc_count":         ("RBC Count (M/µL)",        1.0, 8.0,  4.8),
    "wbc":               ("WBC Count (/µL)",         1000, 20000, 7500),
    "glucose":           ("Blood Glucose (mg/dL)",   50, 500, 90),
    "creatinine":        ("Creatinine (mg/dL)",      0.2, 10.0, 0.9),
    "blood_urea":        ("Blood Urea (mg/dL)",      5, 150, 15),
    "albumin":           ("Urine Albumin (0–5)",     0, 5, 0),
    "sugar":             ("Urine Sugar (0–5)",       0, 5, 0),
    "specific_gravity":  ("Specific Gravity",        1.000, 1.040, 1.015),
    "blood_pressure":    ("Blood Pressure (mm Hg)",  40, 200, 80),
    "packed_cell_volume":("Packed Cell Vol (%)",     20, 70, 44),
}


def manual_input():
    st.subheader("📋 Enter Patient Parameters")
    col1, col2, col3 = st.columns(3)
    columns = [col1, col2, col3]
    row = {}
    for idx, (key, (label, mn, mx, default)) in enumerate(PARAM_META.items()):
        with columns[idx % 3]:
            row[key] = st.number_input(label, min_value=float(mn),
                                       max_value=float(mx), value=float(default),
                                       step=0.01 if mx <= 20 else 1.0)
    return pd.Series(row)


def csv_input():
    st.subheader("📂 Upload Blood/Urine Report CSV")
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.dataframe(df.head(5), use_container_width=True)
        patient_idx = st.selectbox("Select patient row", range(len(df)))
        return df.iloc[patient_idx]
    return None


# ── Score colour ───────────────────────────────────────────────────────────────
def score_color(score):
    if score >= 80: return "#2ecc71"
    if score >= 60: return "#f39c12"
    return "#e74c3c"


# ── Main ───────────────────────────────────────────────────────────────────────
st.title("🩺 AI Blood & Urine Test Analyzer")
st.caption("Educational AI-powered health insights from medical test parameters")
st.markdown("---")

row = manual_input() if mode == "Manual Entry" else csv_input()

if row is not None and st.button("🔍 Analyse", type="primary", use_container_width=True):

    flags  = flag_abnormal(row)
    risks  = assess_disease_risk(flags)
    score, category = health_score(row)
    recs   = get_recommendations(flags)

    st.markdown("---")

    # ── Row 1: Score + Disease Risks ──────────────────────────────────────────
    top_cols = st.columns([1, 3])

    with top_cols[0]:
        st.markdown("### Overall Health Score")
        colour = score_color(score)
        st.markdown(f"""
        <div class='score-circle' style='background:{colour};'>
            {score}
        </div>
        <p style='text-align:center; font-weight:bold; margin-top:8px;'>{category}</p>
        """, unsafe_allow_html=True)

    with top_cols[1]:
        st.markdown("### Disease Risk Assessment")
        risk_cols = st.columns(3)
        disease_icons = {
            "Anemia": "🩸", "Diabetes": "🍬", "Chronic Kidney Disease": "🫘"
        }
        for i, (disease, info) in enumerate(risks.items()):
            pct = info["risk_pct"]
            css_class = "risk-high" if pct >= 67 else ("risk-mod" if pct >= 33 else "risk-low")
            with risk_cols[i]:
                st.markdown(f"""
                <div class='metric-card {css_class}'>
                    <div style='font-size:22px'>{disease_icons.get(disease,'⚕️')}</div>
                    <div style='font-weight:700; font-size:15px'>{disease}</div>
                    <div style='font-size:28px; font-weight:900; color:{"#e74c3c" if pct>=67 else ("#f39c12" if pct>=33 else "#2ecc71")}'>{pct}%</div>
                    <div style='font-size:12px; color:#777'>risk level</div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Row 2: Abnormal parameters + Gauge charts ──────────────────────────────
    st.markdown("### 📊 Parameter Analysis")
    param_cols = st.columns(2)

    with param_cols[0]:
        # Summary table
        rows = []
        for param, direction in flags.items():
            if param not in THRESHOLDS:
                continue
            val = row.get(param, np.nan)
            lo  = THRESHOLDS[param]["low"]  or "–"
            hi  = THRESHOLDS[param]["high"] or "–"
            unit = THRESHOLDS[param]["unit"]
            status = "✅ Normal" if direction == "normal" else (
                "🔴 HIGH" if direction == "high" else "🔵 LOW"
            )
            rows.append({
                "Parameter": param.replace("_", " ").title(),
                "Your Value": round(val, 2) if not pd.isna(val) else "–",
                "Normal Low": lo,
                "Normal High": hi,
                "Unit": unit,
                "Status": status,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with param_cols[1]:
        # Plotly bar chart: abnormality count
        statuses = [v for v in flags.values()]
        counts = {"Normal": statuses.count("normal"),
                  "High": statuses.count("high"),
                  "Low": statuses.count("low")}
        fig = go.Figure(go.Bar(
            x=list(counts.keys()),
            y=list(counts.values()),
            marker_color=["#2ecc71", "#e74c3c", "#3498db"],
            text=list(counts.values()),
            textposition="outside",
        ))
        fig.update_layout(title="Abnormality Summary", height=320,
                          yaxis_title="Count", showlegend=False,
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    # ── Radar chart ────────────────────────────────────────────────────────────
    radar_params = ["hemoglobin", "glucose", "creatinine", "blood_urea", "wbc"]
    radar_ranges = {
        "hemoglobin":  (12.0, 17.5),
        "glucose":     (70, 126),
        "creatinine":  (0.5, 1.4),
        "blood_urea":  (5, 40),
        "wbc":         (4500, 11000),
    }
    normalised, categories = [], []
    for p in radar_params:
        if p in row.index and not pd.isna(row[p]):
            lo, hi = radar_ranges[p]
            mid = (lo + hi) / 2
            rng = (hi - lo) or 1
            n = (row[p] - mid) / rng + 0.5
            normalised.append(max(0, min(1, n)))
            categories.append(p.replace("_", " ").title())

    if normalised:
        cat_closed  = categories + [categories[0]]
        norm_closed = normalised + [normalised[0]]
        radar_fig = go.Figure(go.Scatterpolar(
            r=norm_closed, theta=cat_closed, fill="toself",
            line=dict(color="#3498db"), name="Patient",
        ))
        radar_fig.add_trace(go.Scatterpolar(
            r=[0.5] * len(cat_closed), theta=cat_closed,
            line=dict(color="#2ecc71", dash="dash"), name="Normal midpoint",
        ))
        radar_fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Health Radar Chart",
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(radar_fig, use_container_width=True)

    st.markdown("---")

    # ── Recommendations ────────────────────────────────────────────────────────
    st.markdown("### 💊 Personalised Health Recommendations")
    urgency_badge = {"high": "🔴 High Priority", "moderate": "🟠 Moderate", "low": "🟢 Low", "none": "✅ General"}

    for rec in recs:
        badge = urgency_badge.get(rec["urgency"], "")
        with st.expander(f"{badge} — {rec['summary']}", expanded=(rec['urgency'] == 'high')):
            col_d, col_l = st.columns(2)
            with col_d:
                st.markdown("**🥗 Diet Suggestions**")
                for item in rec["diet"]:
                    st.markdown(f"- {item}")
            with col_l:
                st.markdown("**🏃 Lifestyle Advice**")
                for item in rec["lifestyle"]:
                    st.markdown(f"- {item}")

    st.markdown("---")

    # ── Download report ────────────────────────────────────────────────────────
    report_text = format_report(flags, risks, score, category)
    st.download_button(
        label="📥 Download Health Report (.txt)",
        data=report_text,
        file_name="health_report.txt",
        mime="text/plain",
        use_container_width=True,
    )

    st.markdown("""
    <div class='disclaimer'>
    ⚕️ <strong>Medical Disclaimer:</strong> This analysis is for <strong>educational and informational purposes only</strong>.
    It is not a substitute for professional medical advice, diagnosis, or treatment.
    Always consult a qualified healthcare provider for medical decisions.
    </div>
    """, unsafe_allow_html=True)
