"""Inference and local SHAP explanation module for the Streamlit web app."""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.data_loader import ALL_FEATURES, PROJECT_ROOT

MODEL_BUNDLE_PATH = PROJECT_ROOT / "models" / "best_model.joblib"

FEATURE_LABELS_TR = {
    "age": "Yaş",
    "avg_glucose_level": "Ortalama Glikoz (mg/dL)",
    "bmi": "Vücut Kitle İndeksi (BMI)",
    "hypertension": "Hipertansiyon",
    "heart_disease": "Kalp Hastalığı",
    "gender": "Cinsiyet",
    "ever_married": "Evlilik Durumu",
    "work_type": "Çalışma Tipi",
    "Residence_type": "Yaşam Alanı",
    "smoking_status": "Sigara Kullanımı",
}


def load_model_bundle(path: Path | None = None) -> dict:
    """Load the saved production model bundle."""
    bundle_path = Path(path) if path else MODEL_BUNDLE_PATH
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {bundle_path}. Run `python -m src.train_and_evaluate` first."
        )
    return joblib.load(bundle_path)


def _map_transformed_to_original_feature(trans_name: str) -> str:
    """Map a OneHotEncoded / transformed column name back to its raw feature name."""
    if trans_name in FEATURE_LABELS_TR:
        return trans_name
    for raw_col in ALL_FEATURES:
        if trans_name.startswith(f"{raw_col}_"):
            return raw_col
    return trans_name


def _compute_local_shap(bundle: dict, input_df: pd.DataFrame) -> dict[str, float]:
    """Compute additive local SHAP values aggregated to the 10 original features."""
    pipeline = bundle["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    bg = bundle["shap_background"]
    trans_names = bundle["transformed_feature_names"]

    x_trans = preprocessor.transform(input_df)

    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, bg)
        vals = np.ravel(explainer.shap_values(x_trans))
    elif isinstance(clf, (RandomForestClassifier, XGBClassifier, LGBMClassifier)):
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(x_trans)
        if isinstance(raw_vals, list):
            vals = np.ravel(raw_vals[1])
        elif np.ndim(raw_vals) == 3:
            vals = np.ravel(raw_vals[0, :, 1])
        else:
            vals = np.ravel(raw_vals)
    else:
        explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], bg[:80])
        vals = np.ravel(explainer.shap_values(x_trans))

    # Additive aggregation back to original 10 features
    grouped: dict[str, float] = {col: 0.0 for col in ALL_FEATURES}
    for t_name, val in zip(trans_names, vals):
        orig = _map_transformed_to_original_feature(t_name)
        grouped[orig] = grouped.get(orig, 0.0) + float(val)

    return {k: round(v, 4) for k, v in grouped.items()}


def predict_patient(
    patient_data: dict,
    bundle: dict | None = None,
    model_key: str | None = None,
) -> dict:
    """Predict stroke risk probability, risk tier, and local SHAP explanation."""
    if bundle is None:
        bundle = load_model_bundle()

    if model_key and "models" in bundle and model_key in bundle["models"]:
        active = bundle["models"][model_key]
    else:
        active = bundle

    row = {col: patient_data[col] for col in ALL_FEATURES}
    input_df = pd.DataFrame([row])

    pipeline = active["pipeline"]
    threshold = float(active["optimal_threshold"])
    proba = float(pipeline.predict_proba(input_df)[0, 1])
    pred_class = int(proba >= threshold)

    if proba >= threshold:
        risk_tier = "Yüksek Risk"
        risk_color = "#E63946"
    elif proba >= threshold * 0.55:
        risk_tier = "Orta Risk"
        risk_color = "#F4A261"
    else:
        risk_tier = "Düşük Risk"
        risk_color = "#2A9D8F"

    shap_by_feature = _compute_local_shap(active, input_df)
    shap_records = [
        {
            "feature_key": k,
            "feature_label": FEATURE_LABELS_TR.get(k, k),
            "shap_value": v,
            "direction": "Riski Artırıyor" if v > 0 else "Riski Azaltıyor",
        }
        for k, v in shap_by_feature.items()
    ]
    shap_records.sort(key=lambda r: abs(r["shap_value"]), reverse=True)

    return {
        "model_name": active["model_name"],
        "probability": round(proba, 4),
        "probability_pct": round(proba * 100, 1),
        "threshold": threshold,
        "threshold_pct": round(threshold * 100, 1),
        "prediction": pred_class,
        "risk_tier": risk_tier,
        "risk_color": risk_color,
        "local_shap": shap_records,
    }


def predict_all_models(patient_data: dict, bundle: dict | None = None) -> list[dict]:
    """Return fast side-by-side predictions across all available tuned models."""
    if bundle is None:
        bundle = load_model_bundle()

    row = {col: patient_data[col] for col in ALL_FEATURES}
    input_df = pd.DataFrame([row])

    models_dict = bundle.get("models", {bundle["model_name"]: bundle})
    results = []
    for name, m in models_dict.items():
        proba = float(m["pipeline"].predict_proba(input_df)[0, 1])
        thr = float(m["optimal_threshold"])
        if proba >= thr:
            tier = "Yüksek Risk"
        elif proba >= thr * 0.55:
            tier = "Orta Risk"
        else:
            tier = "Düşük Risk"
        results.append(
            {
                "model": name,
                "cv_roc_auc": m["cv_roc_auc"],
                "probability_pct": round(proba * 100, 1),
                "threshold_pct": round(thr * 100, 1),
                "risk_tier": tier,
            }
        )
    return results
