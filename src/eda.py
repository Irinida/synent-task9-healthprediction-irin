"""
src/eda.py
-----------
Reusable EDA and visualisation helpers.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = "Set2"
sns.set_theme(style="whitegrid", palette=PALETTE)


# ── Distribution plots ─────────────────────────────────────────────────────────

def plot_distributions(df: pd.DataFrame, cols: list, ncols: int = 3,
                       figsize=(16, 10), title="Parameter Distributions") -> plt.Figure:
    nrows = -(-len(cols) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()

    for i, col in enumerate(cols):
        if col in df.columns:
            axes[i].hist(df[col].dropna(), bins=30, edgecolor="white",
                         color=sns.color_palette(PALETTE)[i % 6], alpha=0.85)
            axes[i].set_title(col.replace("_", " ").title(), fontsize=11, fontweight="bold")
            axes[i].set_xlabel("Value")
            axes[i].set_ylabel("Count")
        else:
            axes[i].set_visible(False)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig


# ── Correlation heatmap ────────────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame, figsize=(14, 10)) -> plt.Figure:
    numeric_df = df.select_dtypes(include=np.number)
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=figsize)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


# ── Disease frequency ──────────────────────────────────────────────────────────

def plot_disease_distribution(df: pd.DataFrame, label_col: str,
                               figsize=(8, 5)) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    counts = df[label_col].value_counts()
    colors = sns.color_palette(PALETTE, len(counts))
    bars = ax.bar(counts.index.astype(str), counts.values, color=colors, edgecolor="white")
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values], padding=3)
    ax.set_title(f"Disease Distribution — {label_col}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    plt.tight_layout()
    return fig


# ── Box plots by disease ───────────────────────────────────────────────────────

def plot_boxplots_by_disease(df: pd.DataFrame, params: list, label_col: str,
                              ncols: int = 3, figsize=(16, 12)) -> plt.Figure:
    nrows = -(-len(params) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()

    for i, param in enumerate(params):
        if param in df.columns:
            sns.boxplot(data=df, x=label_col, y=param, palette=PALETTE, ax=axes[i])
            axes[i].set_title(param.replace("_", " ").title(), fontsize=11, fontweight="bold")
        else:
            axes[i].set_visible(False)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Parameter Distribution by Disease Label", fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


# ── Health-score histogram ─────────────────────────────────────────────────────

def plot_health_score_distribution(scores: pd.Series, figsize=(8, 5)) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    colors = []
    for s in sorted(scores.unique()):
        if s >= 80:
            colors.append("#2ecc71")
        elif s >= 60:
            colors.append("#f39c12")
        else:
            colors.append("#e74c3c")

    ax.hist(scores, bins=20, color="#3498db", edgecolor="white", alpha=0.85)
    ax.axvline(80, color="#2ecc71", linestyle="--", linewidth=1.5, label="Healthy (80+)")
    ax.axvline(60, color="#f39c12", linestyle="--", linewidth=1.5, label="Moderate Risk (60+)")
    ax.set_title("Health Score Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Health Score")
    ax.set_ylabel("Number of Patients")
    ax.legend()
    plt.tight_layout()
    return fig


# ── Plotly radar chart for a single patient ────────────────────────────────────

def radar_chart_patient(values_dict: dict, normal_ranges: dict, patient_name: str = "Patient"):
    """
    Interactive radar/spider chart showing how patient values compare to normal ranges.
    values_dict : {param: value}
    normal_ranges : {param: (low, high)}
    """
    params = [p for p in values_dict if p in normal_ranges]
    if not params:
        return None

    # Normalise: 0.5 = at midpoint of normal range
    normalised = []
    for p in params:
        lo, hi = normal_ranges[p]
        mid = (lo + hi) / 2
        rng = (hi - lo) or 1
        n = (values_dict[p] - mid) / rng + 0.5
        normalised.append(max(0, min(1, n)))

    categories = [p.replace("_", " ").title() for p in params]
    categories += [categories[0]]
    normalised += [normalised[0]]

    fig = go.Figure(go.Scatterpolar(
        r=normalised, theta=categories,
        fill="toself", name=patient_name,
        line=dict(color="#3498db"),
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title=f"Health Radar — {patient_name}",
        showlegend=False,
    )
    return fig
