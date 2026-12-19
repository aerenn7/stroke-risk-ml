"""Streamlit Web Application — İnme (Stroke) Riski Tahmin ve Karar Destek Sistemi.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when running `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import KAGGLE_DATASET_URL, load_raw_data
from src.predict import (
    FEATURE_LABELS_TR,
    load_model_bundle,
    predict_all_models,
    predict_patient,
)

MODELS_DIR = PROJECT_ROOT / "models"

st.set_page_config(
    page_title="İnme Riski Tahmin Sistemi | ML Dönem Projesi",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom CSS for polished clinical dashboard styling
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #1D3557 0%, #2E86AB 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        margin: 0;
        font-size: 1.85rem;
        color: white;
    }
    .hero-box p {
        margin: 0.4rem 0 0 0;
        font-size: 0.98rem;
        opacity: 0.92;
    }
    .risk-badge {
        padding: 0.85rem 1.1rem;
        border-radius: 10px;
        color: white;
        font-weight: 700;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 0.75rem;
    }
    .disclaimer-box {
        background-color: #FFF8E6;
        border-left: 4px solid #F4A261;
        padding: 0.8rem 1rem;
        border-radius: 6px;
        font-size: 0.88rem;
        color: #5C4315;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data & model loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model_bundle() -> dict:
    return load_model_bundle()


@st.cache_data
def get_json(filename: str) -> dict:
    with open(MODELS_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def get_raw_dataframe() -> pd.DataFrame:
    return load_raw_data()


bundle = get_model_bundle()
comparison_data = get_json("model_comparison.json")
eda_summary = get_json("eda_summary.json")
shap_global = get_json("feature_importance.json")
raw_df = get_raw_dataframe()

# ---------------------------------------------------------------------------
# Preset clinical scenarios for quick testing/demo
# ---------------------------------------------------------------------------
PRESETS = {
    "Özel Giriş": None,
    "🟢 Düşük Riskli Genç Birey": {
        "gender": "Female",
        "age": 28.0,
        "hypertension": 0,
        "heart_disease": 0,
        "ever_married": "No",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 86.0,
        "bmi": 22.4,
        "smoking_status": "never smoked",
    },
    "🟠 Orta Riskli Yetişkin": {
        "gender": "Male",
        "age": 56.0,
        "hypertension": 1,
        "heart_disease": 0,
        "ever_married": "Yes",
        "work_type": "Self-employed",
        "Residence_type": "Urban",
        "avg_glucose_level": 148.0,
        "bmi": 30.5,
        "smoking_status": "formerly smoked",
    },
    "🔴 Yüksek Riskli İleri Yaş Hasta": {
        "gender": "Male",
        "age": 76.0,
        "hypertension": 1,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 228.5,
        "bmi": 33.8,
        "smoking_status": "smokes",
    },
}

GENDER_MAP = {"Female": "Kadın", "Male": "Erkek"}
MARRIED_MAP = {"Yes": "Evet", "No": "Hayır"}
WORK_MAP = {
    "Private": "Özel Sektör",
    "Self-employed": "Serbest Meslek",
    "Govt_job": "Kamu Görevlisi",
    "children": "Çocuk / Öğrenci",
    "Never_worked": "Hiç Çalışmadı",
}
RESIDENCE_MAP = {"Urban": "Şehir (Kentsel)", "Rural": "Kırsal"}
SMOKING_MAP = {
    "never smoked": "Hiç İçmedi",
    "formerly smoked": "Eskiden İçti (Bıraktı)",
    "smokes": "Aktif İçici",
    "Unknown": "Bilinmiyor",
}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🩺 Model Özeti")
    best_name = comparison_data["best_model_name"]
    best_metrics = bundle["test_metrics"]
    st.success(f"**Aktif Model:** {best_name} (Tuned)")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Test ROC-AUC", f"{best_metrics['roc_auc']:.4f}")
    col_s2.metric("Recall (Duyarlılık)", f"%{best_metrics['recall']*100:.1f}")
    st.caption(
        f"5-Katlı CV ROC-AUC: **{bundle['cv_roc_auc']:.4f}**  \n"
        f"Önerilen Karar Eşiği: **%{bundle['optimal_threshold']*100:.1f}**"
    )
    st.divider()
    st.markdown("### 📂 Veri Seti")
    st.markdown(
        f"[Kaggle — Stroke Prediction Dataset]({KAGGLE_DATASET_URL})  \n"
        f"Gözlem: **{eda_summary['n_rows']:,}** | Özellik: **10**  \n"
        f"Pozitif Sınıf (İnme): **%{eda_summary['stroke_rate_pct']}**"
    )
    st.divider()
    st.markdown(
        "<div class='disclaimer-box'>"
        "<strong>⚠️ Tıbbi Sorumluluk Reddi:</strong><br>"
        "Bu uygulama akademik makine öğrenmesi dönem projesi kapsamında geliştirilmiştir. "
        "Gerçek tıbbi tanı, tedavi veya klinik karar yerine geçmez."
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>🩺 İnme (Stroke) Riski Tahmin ve Karar Destek Sistemi</h1>
        <p>Kaggle Stroke Prediction veri seti üzerinde 6 farklı makine öğrenmesi algoritması,
        hiperparametre optimizasyonu ve SHAP açıklanabilirliği ile geliştirilmiş klinik risk tahmini.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🩺 Risk Tahmini",
        "📊 Veri Analizi (EDA)",
        "🤖 Model Karşılaştırması",
        "📘 Metodoloji & Hakkında",
    ]
)


# ===========================================================================
# TAB 1: LIVE PREDICTION + SHAP EXPLANATION
# ===========================================================================
with tab1:
    st.subheader("Hasta Bilgilerini Girin veya Hazır Senaryo Seçin")

    col_ctrl1, col_ctrl2 = st.columns([1.4, 1.0], gap="large")
    with col_ctrl1:
        preset_choice = st.radio(
            "Hızlı Test Senaryosu:",
            options=list(PRESETS.keys()),
            horizontal=True,
            index=2,
        )
    with col_ctrl2:
        available_models = bundle.get("available_models", [bundle["model_name"]])
        selected_model_key = st.selectbox(
            "Tahmin Modeli (En İyi 3 Optimize Model):",
            options=available_models,
            index=0,
            format_func=lambda m: (
                f"{m} (En İyi — CV AUC: {bundle['models'][m]['cv_roc_auc']:.4f})"
                if m == bundle["model_name"] and "models" in bundle
                else (
                    f"{m} (CV AUC: {bundle['models'][m]['cv_roc_auc']:.4f})"
                    if "models" in bundle and m in bundle["models"]
                    else m
                )
            ),
        )
    default_vals = PRESETS[preset_choice] or PRESETS["🟠 Orta Riskli Yetişkin"]
    active_model_thr = (
        float(bundle["models"][selected_model_key]["optimal_threshold"])
        if "models" in bundle and selected_model_key in bundle["models"]
        else float(bundle["optimal_threshold"])
    )

    col_form, col_result = st.columns([1.15, 1.0], gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown("#### Demografik ve Klinik Parametreler")
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider(
                    "Yaş",
                    min_value=1.0,
                    max_value=95.0,
                    value=float(default_vals["age"]),
                    step=1.0,
                )
                gender = st.selectbox(
                    "Cinsiyet",
                    options=list(GENDER_MAP.keys()),
                    format_func=lambda x: GENDER_MAP[x],
                    index=list(GENDER_MAP.keys()).index(default_vals["gender"]),
                )
                avg_glucose = st.number_input(
                    "Ortalama Glikoz Düzeyi (mg/dL)",
                    min_value=50.0,
                    max_value=300.0,
                    value=float(default_vals["avg_glucose_level"]),
                    step=1.0,
                    help="Normal açlık kan şekeri genellikle 70–100 mg/dL aralığındadır.",
                )
                bmi = st.number_input(
                    "Vücut Kitle İndeksi — BMI (kg/m²)",
                    min_value=12.0,
                    max_value=65.0,
                    value=float(default_vals["bmi"]),
                    step=0.1,
                    help="18.5–24.9 normal, 25–29.9 fazla kilolu, ≥30 obez aralığıdır.",
                )
                hypertension = st.selectbox(
                    "Hipertansiyon (Yüksek Tansiyon)",
                    options=[0, 1],
                    format_func=lambda x: "Var" if x == 1 else "Yok",
                    index=int(default_vals["hypertension"]),
                )

            with c2:
                heart_disease = st.selectbox(
                    "Kalp Hastalığı Öyküsü",
                    options=[0, 1],
                    format_func=lambda x: "Var" if x == 1 else "Yok",
                    index=int(default_vals["heart_disease"]),
                )
                ever_married = st.selectbox(
                    "Hiç Evlendi mi?",
                    options=list(MARRIED_MAP.keys()),
                    format_func=lambda x: MARRIED_MAP[x],
                    index=list(MARRIED_MAP.keys()).index(default_vals["ever_married"]),
                )
                work_type = st.selectbox(
                    "Çalışma Tipi",
                    options=list(WORK_MAP.keys()),
                    format_func=lambda x: WORK_MAP[x],
                    index=list(WORK_MAP.keys()).index(default_vals["work_type"]),
                )
                residence_type = st.selectbox(
                    "Yaşam Alanı",
                    options=list(RESIDENCE_MAP.keys()),
                    format_func=lambda x: RESIDENCE_MAP[x],
                    index=list(RESIDENCE_MAP.keys()).index(default_vals["Residence_type"]),
                )
                smoking_status = st.selectbox(
                    "Sigara Kullanımı",
                    options=list(SMOKING_MAP.keys()),
                    format_func=lambda x: SMOKING_MAP[x],
                    index=list(SMOKING_MAP.keys()).index(default_vals["smoking_status"]),
                )

            custom_thr = st.slider(
                f"Karar Eşiği (Tarama Hassasiyeti — {selected_model_key} Optimal: %{active_model_thr*100:.1f})",
                min_value=0.15,
                max_value=0.75,
                value=active_model_thr,
                step=0.01,
                help="Düşük eşik daha fazla yüksek riskli hastayı yakalar (yüksek Recall), yüksek eşik yanlış alarmları azaltır.",
            )

    patient_input = {
        "age": age,
        "avg_glucose_level": avg_glucose,
        "bmi": bmi,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "gender": gender,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "smoking_status": smoking_status,
    }
    prediction = predict_patient(patient_input, bundle=bundle, model_key=selected_model_key)
    all_model_preds = predict_all_models(patient_input, bundle=bundle)

    # Apply interactive threshold override cleanly
    prob = prediction["probability"]
    if prob >= custom_thr:
        risk_tier, risk_color = "Yüksek Risk", "#E63946"
        advice = (
            "Model çıktısı belirlenen tarama eşiğinin üzerindedir. "
            "Kardiyovasküler ve nörolojik risk faktörlerinin hekim tarafından değerlendirilmesi önerilir."
        )
    elif prob >= custom_thr * 0.55:
        risk_tier, risk_color = "Orta Risk", "#F4A261"
        advice = (
            "Model çıktısı orta risk bandındadır. Kan basıncı, kan şekeri ve yaşam tarzı "
            "faktörlerinin düzenli takibi faydalı olabilir."
        )
    else:
        risk_tier, risk_color = "Düşük Risk", "#2A9D8F"
        advice = (
            "Model çıktısı düşük risk bandındadır. Mevcut sağlıklı yaşam alışkanlıklarının "
            "korunması ve rutin kontrollerin sürdürülmesi önerilir."
        )

    with col_result:
        with st.container(border=True):
            st.markdown("#### Tahmin Sonucu")
            st.markdown(
                f"<div class='risk-badge' style='background-color:{risk_color};'>"
                f"{risk_tier} — Tahmini Risk Skoru: %{prediction['probability_pct']:.1f}"
                f"</div>",
                unsafe_allow_html=True,
            )

            # Gauge Chart
            gauge_fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prediction["probability_pct"],
                    number={"suffix": "%", "font": {"size": 34}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1},
                        "bar": {"color": risk_color, "thickness": 0.32},
                        "steps": [
                            {"range": [0, custom_thr * 55], "color": "#D8F3DC"},
                            {"range": [custom_thr * 55, custom_thr * 100], "color": "#FFE5B4"},
                            {"range": [custom_thr * 100, 100], "color": "#FAD2D6"},
                        ],
                        "threshold": {
                            "line": {"color": "#1D3557", "width": 4},
                            "thickness": 0.8,
                            "value": custom_thr * 100,
                        },
                    },
                )
            )
            gauge_fig.update_layout(
                height=240,
                margin=dict(l=20, r=20, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(gauge_fig, width="stretch")
            st.info(advice)

            st.markdown("##### 🔀 En İyi 3 Optimize Modelin Aynı Hasta İçin Tahmini")
            mc_cols = st.columns(len(all_model_preds))
            for col_mc, mp in zip(mc_cols, all_model_preds):
                col_mc.metric(
                    label=mp["model"],
                    value=f"%{mp['probability_pct']:.1f}",
                    delta=mp["risk_tier"],
                    delta_color="inverse" if mp["risk_tier"] == "Yüksek Risk" else "off",
                )

    # Local SHAP Explanation Card
    st.markdown("#### 🔍 Bu Tahmini En Çok Hangi Faktörler Etkiledi? (Yerel SHAP Açıklaması)")
    shap_df = pd.DataFrame(prediction["local_shap"])
    shap_nonzero = shap_df[shap_df["shap_value"].abs() > 0.0005].head(8)
    if shap_nonzero.empty:
        shap_nonzero = shap_df.head(5)
    shap_plot_df = shap_nonzero.iloc[::-1].copy()

    shap_fig = go.Figure(
        go.Bar(
            x=shap_plot_df["shap_value"],
            y=shap_plot_df["feature_label"],
            orientation="h",
            marker_color=[
                "#E63946" if v > 0 else "#2A9D8F" for v in shap_plot_df["shap_value"]
            ],
            text=[f"{v:+.3f}" for v in shap_plot_df["shap_value"]],
            textposition="outside",
        )
    )
    shap_fig.update_layout(
        height=310,
        xaxis_title="SHAP Katkısı (Log-Odds — Pozitif: Riski Artırır, Negatif: Riski Azaltır)",
        yaxis_title="",
        margin=dict(l=10, r=40, t=10, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    shap_fig.add_vline(x=0, line_width=1.2, line_color="#475569")
    st.plotly_chart(shap_fig, width="stretch")
    st.caption(
        f"Aktif model: **{selected_model_key}**. Sığ düzenlileştirilmiş XGBoost (max_depth=2) en baskın 4 klinik "
        "faktöre odaklanırken, Logistic Regression ve Random Forest tüm klinik faktörlerin katkısını ayrı ayrı yansıtır."
    )


# ===========================================================================
# TAB 2: EXPLORATORY DATA ANALYSIS (EDA)
# ===========================================================================
with tab2:
    st.subheader("Veri Setine Genel Bakış")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Toplam Gözlem", f"{eda_summary['n_rows']:,}")
    k2.metric("İnme Vakası (Pozitif)", f"{eda_summary['target_counts']['1']} (%{eda_summary['stroke_rate_pct']})")
    k3.metric("Dengesizlik Oranı", f"{eda_summary['imbalance_ratio']} : 1")
    k4.metric("Eksik Değer (BMI)", f"{eda_summary['missing_counts']['bmi']} (%3.93)")

    st.warning(
        f"**Kritik Veri Bulgusu (Missingness Pattern):** `bmi` değeri eksik olan hastalarda inme oranı "
        f"**%{eda_summary['bmi_missing_stroke_rate_pct']}** iken, `bmi` değeri kayıtlı olanlarda "
        f"**%{eda_summary['bmi_present_stroke_rate_pct']}**'dır. Bu durum acil inme vakalarında boy/kilo "
        f"ölçümünün alınamamasından kaynaklanan bir hastane kayıt artefaktı olduğundan, modelde veri "
        f"sızıntısı benzeri yanlılık oluşturmamak için eksik göstergesi özellik olarak eklenmemiş, "
        f"yalnızca eğitim seti medyanı ile doldurulmuştur."
    )

    col_e1, col_e2 = st.columns(2, gap="large")
    with col_e1:
        st.markdown("##### Hedef Değişken Dağılımı (Sınıf Dengesizliği)")
        target_df = pd.DataFrame(
            {
                "Durum": ["İnme Yok (0)", "İnme Var (1)"],
                "Sayı": [
                    eda_summary["target_counts"]["0"],
                    eda_summary["target_counts"]["1"],
                ],
            }
        )
        fig_t = px.bar(
            target_df,
            x="Durum",
            y="Sayı",
            color="Durum",
            text="Sayı",
            color_discrete_map={"İnme Yok (0)": "#2E86AB", "İnme Var (1)": "#E63946"},
        )
        fig_t.update_traces(textposition="outside")
        fig_t.update_layout(showlegend=False, height=340, margin=dict(t=20, b=20))
        st.plotly_chart(fig_t, width="stretch")

    with col_e2:
        st.markdown("##### Sayısal Değişken Dağılımı (İnme Durumuna Göre)")
        num_choice = st.selectbox(
            "Değişken seçin:",
            options=["age", "avg_glucose_level", "bmi"],
            format_func=lambda x: FEATURE_LABELS_TR[x],
        )
        plot_df = raw_df.dropna(subset=[num_choice]).copy()
        plot_df["İnme Durumu"] = plot_df["stroke"].map({0: "İnme Yok (0)", 1: "İnme Var (1)"})
        fig_n = px.histogram(
            plot_df,
            x=num_choice,
            color="İnme Durumu",
            barmode="overlay",
            histnorm="probability density",
            nbins=35,
            opacity=0.6,
            color_discrete_map={"İnme Yok (0)": "#2E86AB", "İnme Var (1)": "#E63946"},
        )
        fig_n.update_layout(
            xaxis_title=FEATURE_LABELS_TR[num_choice],
            yaxis_title="Yoğunluk",
            height=300,
            margin=dict(t=10, b=20),
        )
        st.plotly_chart(fig_n, width="stretch")

    st.markdown("##### Kategorik ve Klinik Özelliklere Göre İnme Oranları (%)")
    cat_choice = st.selectbox(
        "Kategorik / ikili özellik seçin:",
        options=[
            "hypertension",
            "heart_disease",
            "ever_married",
            "work_type",
            "smoking_status",
            "Residence_type",
            "gender",
        ],
        format_func=lambda x: FEATURE_LABELS_TR[x],
    )
    cat_records = pd.DataFrame(eda_summary["categorical_stroke_rates"][cat_choice])
    cat_records[cat_choice] = cat_records[cat_choice].astype(str)
    cat_records = cat_records.sort_values("stroke_rate_pct", ascending=False)
    fig_c = px.bar(
        cat_records,
        x=cat_choice,
        y="stroke_rate_pct",
        text=cat_records["stroke_rate_pct"].apply(lambda v: f"%{v:.2f}"),
        hover_data=["count", "sum"],
        color="stroke_rate_pct",
        color_continuous_scale="Tealgrn",
    )
    fig_c.update_traces(textposition="outside")
    fig_c.update_layout(
        xaxis_title=FEATURE_LABELS_TR[cat_choice],
        yaxis_title="İnme Oranı (%)",
        coloraxis_showscale=False,
        height=340,
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(fig_c, width="stretch")


# ===========================================================================
# TAB 3: MODEL COMPARISON & HYPERPARAMETER OPTIMIZATION
# ===========================================================================
with tab3:
    st.subheader("6 Makine Öğrenmesi Algoritması + Dummy Baseline Karşılaştırması")
    st.info(
        "**Accuracy Tuzağı (Accuracy Paradox):** `Dummy Baseline` herkesi 'İnme Yok' tahmin ederek "
        "**%95.11 Accuracy** elde etmesine rağmen tek bir inme vakasını bile yakalayamamaktadır (**Recall = %0.0**). "
        "Bu nedenle model seçiminde dengesiz veriye duyarlı **ROC-AUC** ve klinik tarama açısından kritik "
        "**Recall (Duyarlılık)** metrikleri esas alınmıştır."
    )

    # Full comparison table
    final_df = pd.DataFrame(comparison_data["final_comparison"])
    display_df = final_df[
        [
            "model",
            "tuned",
            "cv_roc_auc",
            "roc_auc",
            "pr_auc",
            "recall",
            "specificity",
            "precision",
            "f1",
            "accuracy",
            "threshold",
        ]
    ].rename(
        columns={
            "model": "Model",
            "tuned": "Optimize Edildi",
            "cv_roc_auc": "5-Fold CV ROC-AUC",
            "roc_auc": "Test ROC-AUC",
            "pr_auc": "Test PR-AUC",
            "recall": "Recall",
            "specificity": "Specificity",
            "precision": "Precision",
            "f1": "F1-Score",
            "accuracy": "Accuracy",
            "threshold": "Eşik",
        }
    )
    st.dataframe(
        display_df.style.highlight_max(
            subset=["5-Fold CV ROC-AUC", "Test ROC-AUC", "Test PR-AUC", "Recall"],
            color="#D8F3DC",
        ).format(
            {
                "5-Fold CV ROC-AUC": "{:.4f}",
                "Test ROC-AUC": "{:.4f}",
                "Test PR-AUC": "{:.4f}",
                "Recall": "{:.3f}",
                "Specificity": "{:.3f}",
                "Precision": "{:.3f}",
                "F1-Score": "{:.3f}",
                "Accuracy": "{:.3f}",
                "Eşik": "{:.3f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    col_m1, col_m2 = st.columns(2, gap="large")

    # Interactive ROC Curves
    with col_m1:
        st.markdown("##### Test Seti ROC Eğrileri")
        roc_fig = go.Figure()
        for m_name, rdata in comparison_data["roc_curves"].items():
            is_best = m_name == comparison_data["best_model_name"]
            is_dummy = m_name == "Dummy Baseline"
            roc_fig.add_trace(
                go.Scatter(
                    x=rdata["fpr"],
                    y=rdata["tpr"],
                    mode="lines",
                    name=f"{m_name} (AUC={rdata['auc']:.4f})",
                    line=dict(
                        width=3.2 if is_best else 1.8,
                        dash="dash" if is_dummy else "solid",
                    ),
                )
            )
        roc_fig.update_layout(
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Recall)",
            height=410,
            legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98, font=dict(size=11)),
            margin=dict(t=15, b=20),
        )
        st.plotly_chart(roc_fig, width="stretch")

    # Before vs After Hyperparameter Optimization
    with col_m2:
        st.markdown("##### Hiperparametre Optimizasyonu (Öncesi vs Sonrası)")
        tune_df = pd.DataFrame(comparison_data["tuning_comparison"])
        tune_fig = go.Figure()
        tune_fig.add_trace(
            go.Bar(
                name="Varsayılan (Öncesi)",
                x=tune_df["model"],
                y=tune_df["before_cv_roc_auc"],
                marker_color="#A8DADC",
                text=tune_df["before_cv_roc_auc"].apply(lambda v: f"{v:.4f}"),
                textposition="outside",
            )
        )
        tune_fig.add_trace(
            go.Bar(
                name="Optimize Edilmiş (Sonrası)",
                x=tune_df["model"],
                y=tune_df["after_cv_roc_auc"],
                marker_color="#1D3557",
                text=tune_df["after_cv_roc_auc"].apply(lambda v: f"{v:.4f}"),
                textposition="outside",
            )
        )
        tune_fig.update_layout(
            barmode="group",
            yaxis=dict(range=[0.75, 0.87], title="5-Katlı CV ROC-AUC"),
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=35, b=20),
        )
        st.plotly_chart(tune_fig, width="stretch")

    # Best Hyperparameters Expander
    with st.expander("⚙️ Bulunan En İyi Hiperparametreleri Görüntüle"):
        for item in comparison_data["tuning_comparison"]:
            st.markdown(
                f"**{item['model']}** ({item['search_type']}) — "
                f"CV ROC-AUC: `{item['before_cv_roc_auc']:.4f}` → **`{item['after_cv_roc_auc']:.4f}`** "
                f"(`{item['delta_cv_roc_auc']:+.4f}`)"
            )
            st.json(item["best_params"])

    # Confusion Matrix + Global SHAP side by side
    col_c1, col_c2 = st.columns(2, gap="large")
    with col_c1:
        st.markdown("##### Karmaşıklık Matrisi (Confusion Matrix — Test Seti)")
        selected_cm_model = st.selectbox(
            "İncelemek istediğiniz model:",
            options=[r["model"] for r in comparison_data["final_comparison"]],
            index=0,
        )
        cm_row = next(
            r for r in comparison_data["final_comparison"] if r["model"] == selected_cm_model
        )
        cm = cm_row["confusion_matrix"]
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        cm_fig = px.imshow(
            z,
            text_auto=True,
            color_continuous_scale="Blues",
            x=["Tahmin: İnme Yok (0)", "Tahmin: İnme Var (1)"],
            y=["Gerçek: İnme Yok (0)", "Gerçek: İnme Var (1)"],
        )
        cm_fig.update_layout(coloraxis_showscale=False, height=340, margin=dict(t=15, b=20))
        st.plotly_chart(cm_fig, width="stretch")
        st.caption(
            f"Test setindeki 50 gerçek inme vakasından **{cm['tp']}** tanesi doğru yakalandı "
            f"(Recall = **%{cm_row['recall']*100:.1f}**, Kaçırılan/FN = **{cm['fn']}**)."
        )

    with col_c2:
        st.markdown("##### Global Özellik Önemi (En İyi Model — SHAP)")
        g_df = pd.DataFrame(shap_global["global_importance"]).head(8).iloc[::-1]
        g_fig = px.bar(
            g_df,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            text=g_df["mean_abs_shap"].apply(lambda v: f"{v:.3f}"),
            color_discrete_sequence=["#2E86AB"],
        )
        g_fig.update_traces(textposition="outside")
        g_fig.update_layout(
            xaxis_title="Ortalama |SHAP Değeri|",
            yaxis_title="",
            height=385,
            margin=dict(t=25, b=20),
        )
        st.plotly_chart(g_fig, width="stretch")


# ===========================================================================
# TAB 4: METHODOLOGY & ABOUT
# ===========================================================================
with tab4:
    st.subheader("Proje Metodolojisi ve Teknik Mimari")
    st.markdown(
        f"""
        **Hazırlayan:** Ahmet Eren Karagöz (`1306230001`)  
        **Ders / Öğretim Üyesi:** Makine Öğrenmesi Dönem Projesi — Doç. Dr. M. Erdem İsenkul

        ### 1. Problem Tanımı
        İnme (stroke), Dünya Sağlık Örgütü verilerine göre küresel ölçekte önde gelen ölüm ve kalıcı
        engellilik nedenlerinden biridir. Bu projede, bireylerin demografik ve temel klinik özellikleri
        kullanılarak **inme riskinin ikili sınıflandırma (binary classification)** yaklaşımıyla erken
        aşamada tahmin edilmesi amaçlanmıştır.

        ### 2. Veri Seti ve Ön İşleme (Veri Sızıntısız Pipeline)
        - **Kaynak:** [Kaggle — Stroke Prediction Dataset]({KAGGLE_DATASET_URL}) (5.110 gözlem, 12 sütun).
        - **Temizleme:** Kimlik sütunu (`id`) çıkarılmış; tekil kayıt içeren `gender == 'Other'` (1 satır) analiz dışı bırakılmıştır (5.109 gözlem).
        - **Veri Bölme:** Sınıf dengesizliğini korumak amacıyla **%80 Eğitim (4.087) / %20 Test (1.022)** şeklinde **Stratified Train-Test Split** uygulanmıştır.
        - **Sızıntı Önleme (`ColumnTransformer` + `Pipeline`):**
          - Sayısal özellikler (`age`, `avg_glucose_level`, `bmi`): Eğitim katmanında hesaplanan **Medyan Doldurma (`SimpleImputer`)** + aykırı değerlere dayanıklı **`RobustScaler`**.
          - Kategorik özellikler (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`): **`OneHotEncoder(handle_unknown='ignore')`**.
          - İkili özellikler (`hypertension`, `heart_disease`): Doğrudan aktarım.

        ### 3. Sınıf Dengesizliği ve Modelleme
        - Pozitif sınıf oranı yalnızca **%4.87** olduğundan, doğrusal/ağaç modellerinde **sınıf ağırlıklandırma (`class_weight='balanced'`, `scale_pos_weight`)**, yapay sinir ağı modelinde ise yalnızca eğitim katmanlarına uygulanan **`SMOTE`** kullanılmıştır.
        - **6 farklı algoritma** (Logistic Regression, Random Forest, XGBoost, LightGBM, SVM-RBF, MLP+SMOTE) ve **Dummy Baseline** 5-katlı Stratified Cross-Validation ile karşılaştırılmıştır.

        ### 4. Hiperparametre Optimizasyonu ve Karar Eşiği
        - En güçlü 4 algoritma ailesinde **`GridSearchCV`** (Logistic Regression) ve **`RandomizedSearchCV`** (Random Forest, XGBoost, LightGBM) uygulanarak aşırı öğrenme azaltılmıştır.
        - Özellikle **Random Forest (+0.0272)** ve **XGBoost (+0.0204)** belirgin CV ROC-AUC artışı sağlamıştır.
        - Test setinden bilgi sızdırmamak için en iyi model (**Tuned XGBoost**) ve karar eşiği (**0.410**, Youden's J istatistiği) yalnızca eğitim seti üzerindeki out-of-fold çapraz doğrulama çıktılarıyla belirlenmiştir.
        """
    )
