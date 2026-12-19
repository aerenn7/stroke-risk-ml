"""Exploratory Data Analysis (EDA) script for Stroke Prediction Dataset.

Generates summary statistics (models/eda_summary.json) and publication-quality
figures (report/figures/) for the report, README, and Streamlit application.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    TARGET_COL,
    load_raw_data,
)

FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def compute_iqr_outliers(series: pd.Series) -> dict:
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_count = int(((clean < lower) | (clean > upper)).sum())
    return {
        "q1": round(q1, 2),
        "median": round(float(clean.median()), 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
        "outlier_count": outlier_count,
        "outlier_pct": round(outlier_count / len(clean) * 100, 2),
        "min": round(float(clean.min()), 2),
        "max": round(float(clean.max()), 2),
        "mean": round(float(clean.mean()), 2),
        "std": round(float(clean.std()), 2),
    }


def run_eda() -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_data()

    # Basic stats
    n_rows, n_cols = df.shape
    stroke_counts = df[TARGET_COL].value_counts().to_dict()
    stroke_rate = float(df[TARGET_COL].mean() * 100)
    missing_counts = df.isna().sum().to_dict()
    bmi_missing_stroke_rate = float(
        df.loc[df["bmi"].isna(), TARGET_COL].mean() * 100
    )
    bmi_present_stroke_rate = float(
        df.loc[df["bmi"].notna(), TARGET_COL].mean() * 100
    )

    numeric_stats = {col: compute_iqr_outliers(df[col]) for col in NUMERIC_FEATURES}

    categorical_stroke_rates = {}
    for col in CATEGORICAL_FEATURES + BINARY_FEATURES:
        grp = (
            df.groupby(col, dropna=False)[TARGET_COL]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )
        grp["stroke_rate_pct"] = (grp["mean"] * 100).round(2)
        categorical_stroke_rates[col] = grp[
            [col, "count", "sum", "stroke_rate_pct"]
        ].to_dict(orient="records")

    summary = {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "duplicates": int(df.duplicated().sum()),
        "target_counts": {str(k): int(v) for k, v in stroke_counts.items()},
        "stroke_rate_pct": round(stroke_rate, 2),
        "imbalance_ratio": round(stroke_counts[0] / stroke_counts[1], 2),
        "missing_counts": {k: int(v) for k, v in missing_counts.items() if v > 0},
        "bmi_missing_stroke_rate_pct": round(bmi_missing_stroke_rate, 2),
        "bmi_present_stroke_rate_pct": round(bmi_present_stroke_rate, 2),
        "numeric_stats": numeric_stats,
        "categorical_stroke_rates": categorical_stroke_rates,
    }

    # --- Figure 1: Target distribution ---
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labels = ["İnme Yok (0)", "İnme Var (1)"]
    counts = [stroke_counts[0], stroke_counts[1]]
    colors = ["#2E86AB", "#E63946"]
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="black", linewidth=0.6)
    for bar, cnt in zip(bars, counts):
        pct = cnt / n_rows * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 90,
            f"{cnt:,}\n(%{pct:.2f})",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_ylabel("Gözlem Sayısı")
    ax.set_title("Hedef Değişken (Stroke) Sınıf Dağılımı — Dengesizlik Oranı 19.5:1", fontweight="bold")
    fig.savefig(FIGURES_DIR / "01_target_distribution.png")
    plt.close(fig)

    # --- Figure 2: Numeric distributions by stroke ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    titles = {
        "age": "Yaş (Age)",
        "avg_glucose_level": "Ortalama Glikoz (mg/dL)",
        "bmi": "Vücut Kitle İndeksi (BMI)",
    }
    for ax, col in zip(axes, NUMERIC_FEATURES):
        sns.kdeplot(
            data=df,
            x=col,
            hue=TARGET_COL,
            common_norm=False,
            fill=True,
            alpha=0.35,
            palette={0: "#2E86AB", 1: "#E63946"},
            ax=ax,
        )
        ax.set_title(titles[col], fontweight="bold")
        ax.set_xlabel(titles[col])
        ax.set_ylabel("Yoğunluk")
        ax.legend(title="İnme", labels=["Var (1)", "Yok (0)"])
    fig.suptitle("Sayısal Özelliklerin İnme Durumuna Göre Dağılımı", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(FIGURES_DIR / "02_numeric_distributions.png")
    plt.close(fig)

    # --- Figure 3: Stroke rates by key categorical & binary features ---
    plot_cols = [
        ("hypertension", "Hipertansiyon"),
        ("heart_disease", "Kalp Hastalığı"),
        ("ever_married", "Evlilik Durumu"),
        ("work_type", "Çalışma Tipi"),
        ("smoking_status", "Sigara Kullanımı"),
        ("Residence_type", "Yaşam Alanı"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5))
    for ax, (col, title) in zip(axes.flat, plot_cols):
        rate_df = (
            df.groupby(col)[TARGET_COL]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
            .reset_index()
        )
        rate_df[col] = rate_df[col].astype(str)
        sns.barplot(
            data=rate_df,
            x=col,
            y=TARGET_COL,
            hue=col,
            palette="viridis",
            legend=False,
            ax=ax,
        )
        for p in ax.patches:
            h = p.get_height()
            ax.text(
                p.get_x() + p.get_width() / 2,
                h + 0.3,
                f"%{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("İnme Oranı (%)")
        ax.set_ylim(0, max(rate_df[TARGET_COL].max() * 1.22, 5))
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Kategorik ve İkili Özelliklere Göre İnme Oranları (%)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_categorical_stroke_rates.png")
    plt.close(fig)

    # --- Figure 4: Correlation heatmap ---
    corr_cols = NUMERIC_FEATURES + BINARY_FEATURES + [TARGET_COL]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.5,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Sayısal ve İkili Değişkenler Korelasyon Matrisi", fontweight="bold")
    fig.savefig(FIGURES_DIR / "04_correlation_heatmap.png")
    plt.close(fig)

    summary_path = MODELS_DIR / "eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("EDA completed successfully!")
    print(f"Summary saved to: {summary_path}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print(
        f"Stroke rate: {summary['stroke_rate_pct']}% | "
        f"BMI missing stroke rate: {summary['bmi_missing_stroke_rate_pct']}% vs "
        f"BMI present: {summary['bmi_present_stroke_rate_pct']}%"
    )
    return summary


if __name__ == "__main__":
    run_eda()
