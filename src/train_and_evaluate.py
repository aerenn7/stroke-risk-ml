"""Training, Hyperparameter Optimization, Evaluation, and SHAP Explainability.

Trains 6 diverse ML algorithms (+ Dummy baseline), performs 5-fold Stratified
Cross-Validation, runs hyperparameter optimization on the top model families,
evaluates on a held-out stratified test set, computes SHAP explanations, and
saves all artifacts + figures.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.data_loader import ALL_FEATURES, PROJECT_ROOT, load_raw_data
from src.preprocessing import build_preprocessor, clean_dataset, split_features_target

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "report" / "figures"

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def evaluate_predictions(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute comprehensive binary classification metrics."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Find probability threshold maximizing Youden's J (Recall + Specificity - 1)
    on out-of-fold CV probabilities (strictly avoiding test-set leakage).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    youden_j = tpr - fpr
    best_idx = int(np.argmax(youden_j))
    best_thr = float(thresholds[best_idx])
    return float(np.clip(best_thr, 0.10, 0.90))


def build_baseline_models(scale_pos_weight: float) -> dict[str, Pipeline]:
    """Create 6 diverse ML pipelines + 1 Dummy baseline."""
    return {
        "Dummy Baseline": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=4,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LGBMClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        verbose=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "SVM (RBF)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        probability=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "MLP + SMOTE": ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "classifier",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        max_iter=300,
                        early_stopping=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def run_hyperparameter_tuning(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    scale_pos_weight: float,
) -> dict[str, dict]:
    """Optimize hyperparameters for the 4 primary candidate algorithms."""
    tuned_results = {}

    # 1. Logistic Regression (GridSearchCV — exact exhaustive search)
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    lr_grid = {
        "classifier__C": [0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
        "classifier__solver": ["lbfgs", "liblinear"],
    }
    lr_search = GridSearchCV(
        lr_pipe, lr_grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True
    )
    lr_search.fit(X_train, y_train)
    tuned_results["Logistic Regression"] = {
        "search_type": "GridSearchCV",
        "best_estimator": lr_search.best_estimator_,
        "best_cv_roc_auc": round(float(lr_search.best_score_), 4),
        "best_params": {
            k.replace("classifier__", ""): v for k, v in lr_search.best_params_.items()
        },
    }

    # 2. Random Forest (RandomizedSearchCV)
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_dist = {
        "classifier__n_estimators": [150, 250, 400],
        "classifier__max_depth": [4, 5, 6, 8, 10, None],
        "classifier__min_samples_split": [2, 5, 10, 20],
        "classifier__min_samples_leaf": [2, 5, 10, 15],
        "classifier__max_features": ["sqrt", "log2", 0.5],
    }
    rf_search = RandomizedSearchCV(
        rf_pipe,
        rf_dist,
        n_iter=25,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    tuned_results["Random Forest"] = {
        "search_type": "RandomizedSearchCV (25 iters)",
        "best_estimator": rf_search.best_estimator_,
        "best_cv_roc_auc": round(float(rf_search.best_score_), 4),
        "best_params": {
            k.replace("classifier__", ""): v for k, v in rf_search.best_params_.items()
        },
    }

    # 3. XGBoost (RandomizedSearchCV)
    xgb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_dist = {
        "classifier__n_estimators": [100, 150, 250, 350],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "classifier__max_depth": [2, 3, 4, 5],
        "classifier__subsample": [0.7, 0.85, 1.0],
        "classifier__colsample_bytree": [0.7, 0.85, 1.0],
        "classifier__min_child_weight": [3, 5, 10],
        "classifier__reg_lambda": [1.0, 5.0, 10.0],
        "classifier__scale_pos_weight": [
            round(scale_pos_weight * 0.5, 2),
            round(scale_pos_weight, 2),
        ],
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        xgb_dist,
        n_iter=30,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    xgb_search.fit(X_train, y_train)
    tuned_results["XGBoost"] = {
        "search_type": "RandomizedSearchCV (30 iters)",
        "best_estimator": xgb_search.best_estimator_,
        "best_cv_roc_auc": round(float(xgb_search.best_score_), 4),
        "best_params": {
            k.replace("classifier__", ""): v for k, v in xgb_search.best_params_.items()
        },
    }

    # 4. LightGBM (RandomizedSearchCV)
    lgb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LGBMClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    verbose=-1,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    lgb_dist = {
        "classifier__n_estimators": [100, 150, 250, 350],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.08],
        "classifier__num_leaves": [7, 15, 31],
        "classifier__max_depth": [3, 4, 5, -1],
        "classifier__min_child_samples": [15, 30, 50],
        "classifier__subsample": [0.7, 0.85, 1.0],
        "classifier__colsample_bytree": [0.7, 0.85, 1.0],
        "classifier__reg_lambda": [0.5, 2.0, 10.0],
    }
    lgb_search = RandomizedSearchCV(
        lgb_pipe,
        lgb_dist,
        n_iter=30,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    lgb_search.fit(X_train, y_train)
    tuned_results["LightGBM"] = {
        "search_type": "RandomizedSearchCV (30 iters)",
        "best_estimator": lgb_search.best_estimator_,
        "best_cv_roc_auc": round(float(lgb_search.best_score_), 4),
        "best_params": {
            k.replace("classifier__", ""): v for k, v in lgb_search.best_params_.items()
        },
    }

    return tuned_results


def compute_shap_analysis(
    best_model: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[dict, np.ndarray, list[str]]:
    """Compute SHAP values for the best pipeline and save summary figure."""
    preprocessor = best_model.named_steps["preprocessor"]
    clf = best_model.named_steps["classifier"]

    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    # Use appropriate SHAP explainer based on classifier type
    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, X_train_trans)
        shap_vals = explainer.shap_values(X_test_trans)
        expected_value = float(np.ravel(explainer.expected_value)[0])
    elif isinstance(clf, (RandomForestClassifier, XGBClassifier, LGBMClassifier)):
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(X_test_trans)
        if isinstance(raw_vals, list):
            shap_vals = raw_vals[1]
        elif raw_vals.ndim == 3:
            shap_vals = raw_vals[:, :, 1]
        else:
            shap_vals = raw_vals
        ev = explainer.expected_value
        expected_value = float(ev[1]) if isinstance(ev, (list, np.ndarray)) and len(np.ravel(ev)) > 1 else float(np.ravel(ev)[0])
    else:
        bg = shap.sample(X_train_trans, min(100, len(X_train_trans)), random_state=RANDOM_STATE)
        explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], bg)
        shap_vals = explainer.shap_values(X_test_trans[:200])
        X_test_trans = X_test_trans[:200]
        expected_value = float(np.ravel(explainer.expected_value)[0])

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    importance_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs_shap}
    ).sort_values("mean_abs_shap", ascending=False)

    # Save SHAP bar chart
    top_k = importance_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.barh(top_k["feature"], top_k["mean_abs_shap"], color="#2E86AB", edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, top_k["mean_abs_shap"]):
        ax.text(val + top_k["mean_abs_shap"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Ortalama |SHAP Değeri| (Model Çıktısına Etki)")
    ax.set_title("En İyi Model — Global Özellik Önemi (SHAP)", fontweight="bold")
    ax.set_xlim(0, top_k["mean_abs_shap"].max() * 1.16)
    fig.savefig(FIGURES_DIR / "09_shap_summary.png")
    plt.close(fig)

    shap_payload = {
        "expected_value": round(expected_value, 4),
        "global_importance": [
            {"feature": row["feature"], "mean_abs_shap": round(float(row["mean_abs_shap"]), 4)}
            for _, row in importance_df.iterrows()
        ],
    }
    return shap_payload, X_train_trans, feature_names


def generate_evaluation_figures(
    roc_curves_data: dict,
    final_rows: list[dict],
    tuning_comparison: list[dict],
    best_model_name: str,
    best_cm: dict,
) -> None:
    """Create and save all model comparison & evaluation figures."""
    # Figure 5: ROC Curves
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("tab10", len(roc_curves_data))
    for (name, data), color in zip(roc_curves_data.items(), palette):
        ls = "--" if name == "Dummy Baseline" else "-"
        lw = 2.6 if name == best_model_name else 1.7
        ax.plot(
            data["fpr"],
            data["tpr"],
            label=f"{name} (AUC = {data['auc']:.4f})",
            linestyle=ls,
            linewidth=lw,
            color="#888888" if name == "Dummy Baseline" else color,
        )
    ax.set_xlabel("False Positive Rate (1 - Özgüllük)")
    ax.set_ylabel("True Positive Rate (Duyarlılık / Recall)")
    ax.set_title("Modellerin Test Seti ROC Eğrileri Karşılaştırması", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.35)
    fig.savefig(FIGURES_DIR / "05_model_comparison_roc.png")
    plt.close(fig)

    # Figure 6: Grouped Metrics Bar Chart
    comp_df = pd.DataFrame(final_rows)
    plot_df = comp_df.melt(
        id_vars="model",
        value_vars=["roc_auc", "recall", "f1", "accuracy"],
        var_name="Metrik",
        value_name="Skor",
    )
    metric_labels = {
        "roc_auc": "ROC-AUC",
        "recall": "Recall (Duyarlılık)",
        "f1": "F1-Score",
        "accuracy": "Accuracy",
    }
    plot_df["Metrik"] = plot_df["Metrik"].map(metric_labels)
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    sns.barplot(data=plot_df, x="model", y="Skor", hue="Metrik", palette="Set2", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("")
    ax.set_ylabel("Skor (0 - 1)")
    ax.set_title("Test Seti Model Performans Karşılaştırması (Accuracy Tuzağına Dikkat!)", fontweight="bold")
    ax.tick_params(axis="x", rotation=18)
    ax.legend(loc="upper right", ncol=2)
    fig.savefig(FIGURES_DIR / "06_model_comparison_metrics.png")
    plt.close(fig)

    # Figure 7: Tuning Before vs After
    tune_df = pd.DataFrame(tuning_comparison)
    tune_melt = tune_df.melt(
        id_vars="model",
        value_vars=["before_cv_roc_auc", "after_cv_roc_auc"],
        var_name="Durum",
        value_name="CV ROC-AUC",
    )
    tune_melt["Durum"] = tune_melt["Durum"].map(
        {
            "before_cv_roc_auc": "Optimizasyon Öncesi (Varsayılan)",
            "after_cv_roc_auc": "Optimizasyon Sonrası (Tuned)",
        }
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(
        data=tune_melt,
        x="model",
        y="CV ROC-AUC",
        hue="Durum",
        palette=["#A8DADC", "#1D3557"],
        ax=ax,
    )
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.text(
                p.get_x() + p.get_width() / 2,
                h + 0.004,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    ax.set_ylim(0.70, 0.90)
    ax.set_xlabel("")
    ax.set_ylabel("5-Katlı Stratified CV ROC-AUC")
    ax.set_title("Hiperparametre Optimizasyonu Öncesi ve Sonrası Karşılaştırması", fontweight="bold")
    ax.legend(loc="lower right")
    fig.savefig(FIGURES_DIR / "07_tuning_before_after.png")
    plt.close(fig)

    # Figure 8: Confusion Matrix of Best Model
    cm_arr = np.array([[best_cm["tn"], best_cm["fp"]], [best_cm["fn"], best_cm["tp"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Tahmin: İnme Yok (0)", "Tahmin: İnme Var (1)"],
        yticklabels=["Gerçek: İnme Yok (0)", "Gerçek: İnme Var (1)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Karmaşıklık Matrisi — {best_model_name} (Test Seti)", fontweight="bold")
    fig.savefig(FIGURES_DIR / "08_confusion_matrix_best.png")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & Clean
    raw_df = load_raw_data()
    df = clean_dataset(raw_df)
    X, y = split_features_target(df)

    # 2. Stratified Train / Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    print(f"Cleaned shape: {df.shape} | Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"Train class balance -> 0: {neg_count}, 1: {pos_count} (ratio {scale_pos_weight:.2f}:1)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 3. Baseline Models Evaluation (5-Fold CV + Test)
    print("\n=== Step 1: Training Baseline Models (5-Fold Stratified CV) ===")
    baseline_models = build_baseline_models(scale_pos_weight)
    baseline_results = {}

    for name, pipe in baseline_models.items():
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "average_precision", "f1", "recall", "accuracy"],
            n_jobs=-1,
        )
        pipe.fit(X_train, y_train)
        y_test_proba = pipe.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(y_test.values, y_test_proba, threshold=0.5)

        baseline_results[name] = {
            "cv_roc_auc_mean": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores["test_roc_auc"].std()), 4),
            "cv_pr_auc_mean": round(float(cv_scores["test_average_precision"].mean()), 4),
            "cv_f1_mean": round(float(cv_scores["test_f1"].mean()), 4),
            "cv_recall_mean": round(float(cv_scores["test_recall"].mean()), 4),
            "test_metrics_default_thr": test_metrics,
        }
        print(
            f"  {name:<20s} | CV ROC-AUC: {baseline_results[name]['cv_roc_auc_mean']:.4f} "
            f"(±{baseline_results[name]['cv_roc_auc_std']:.4f}) | "
            f"Test ROC-AUC: {test_metrics['roc_auc']:.4f} | "
            f"Recall: {test_metrics['recall']:.4f} | Acc: {test_metrics['accuracy']:.4f}"
        )

    # 4. Hyperparameter Optimization
    print("\n=== Step 2: Hyperparameter Optimization (Top 4 Candidate Families) ===")
    tuned_models = run_hyperparameter_tuning(X_train, y_train, cv, scale_pos_weight)

    tuning_comparison = []
    final_models_registry = {}

    # Combine tuned models + remaining baseline models for complete comparison
    for name in baseline_models:
        if name in tuned_models:
            est = tuned_models[name]["best_estimator"]
            cv_auc = tuned_models[name]["best_cv_roc_auc"]
            is_tuned = True
            best_params = tuned_models[name]["best_params"]
            search_type = tuned_models[name]["search_type"]

            before_auc = baseline_results[name]["cv_roc_auc_mean"]
            tuning_comparison.append(
                {
                    "model": name,
                    "search_type": search_type,
                    "before_cv_roc_auc": before_auc,
                    "after_cv_roc_auc": cv_auc,
                    "delta_cv_roc_auc": round(cv_auc - before_auc, 4),
                    "best_params": best_params,
                }
            )
            print(
                f"  {name:<20s} | Before CV AUC: {before_auc:.4f} -> "
                f"After CV AUC: {cv_auc:.4f} (Δ {cv_auc - before_auc:+.4f})"
            )
        else:
            est = baseline_models[name]
            cv_auc = baseline_results[name]["cv_roc_auc_mean"]
            is_tuned = False
            best_params = {}
            search_type = "Varsayılan"

        # Find optimal Youden's J threshold via out-of-fold CV probabilities (no test leakage)
        if name == "Dummy Baseline":
            opt_thr = 0.5
        else:
            oof_proba = cross_val_predict(
                est, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
            )[:, 1]
            opt_thr = find_optimal_threshold(y_train.values, oof_proba)

        y_test_proba = est.predict_proba(X_test)[:, 1]
        test_default = evaluate_predictions(y_test.values, y_test_proba, threshold=0.5)
        test_optimal = evaluate_predictions(y_test.values, y_test_proba, threshold=opt_thr)

        fpr, tpr, _ = roc_curve(y_test.values, y_test_proba)
        # Downsample ROC points for compact JSON
        step = max(1, len(fpr) // 120)
        roc_dict = {
            "fpr": [round(float(v), 4) for v in fpr[::step]] + [1.0],
            "tpr": [round(float(v), 4) for v in tpr[::step]] + [1.0],
            "auc": test_optimal["roc_auc"],
        }

        final_models_registry[name] = {
            "estimator": est,
            "is_tuned": is_tuned,
            "search_type": search_type,
            "best_params": best_params,
            "cv_roc_auc": cv_auc,
            "optimal_threshold": round(opt_thr, 3),
            "test_metrics_default_thr": test_default,
            "test_metrics_optimal_thr": test_optimal,
            "roc_curve": roc_dict,
        }

    # 5. Select Best Model based on CV ROC-AUC (strictly avoiding test-set selection bias!)
    candidates = [k for k in final_models_registry if k != "Dummy Baseline"]
    best_model_name = max(candidates, key=lambda k: final_models_registry[k]["cv_roc_auc"])
    best_entry = final_models_registry[best_model_name]
    best_estimator = best_entry["estimator"]

    print(
        f"\n>>> BEST MODEL SELECTED (by 5-Fold CV ROC-AUC): {best_model_name} "
        f"| CV ROC-AUC = {best_entry['cv_roc_auc']:.4f} "
        f"| Test ROC-AUC = {best_entry['test_metrics_optimal_thr']['roc_auc']:.4f} "
        f"| Test Recall = {best_entry['test_metrics_optimal_thr']['recall']:.4f} "
        f"| Optimal Threshold = {best_entry['optimal_threshold']:.3f}"
    )

    # 6. Compute SHAP analysis on best model
    print("\n=== Step 3: Computing SHAP Explainability ===")
    shap_payload, X_train_trans, feature_names = compute_shap_analysis(
        best_estimator, X_train, X_test
    )

    # 7. Save model artifact bundle (best model + top 3 tuned models for live comparison)
    rng = np.random.default_rng(RANDOM_STATE)
    bg_idx = rng.choice(len(X_train_trans), size=min(200, len(X_train_trans)), replace=False)

    top_model_names = ["XGBoost", "Logistic Regression", "Random Forest"]
    top_models_bundle = {}
    for m_name in top_model_names:
        entry = final_models_registry[m_name]
        est = entry["estimator"]
        m_pre = est.named_steps["preprocessor"]
        m_X_trans = m_pre.transform(X_train)
        top_models_bundle[m_name] = {
            "model_name": m_name,
            "pipeline": est,
            "optimal_threshold": entry["optimal_threshold"],
            "transformed_feature_names": list(m_pre.get_feature_names_out()),
            "shap_background": m_X_trans[bg_idx],
            "cv_roc_auc": entry["cv_roc_auc"],
            "test_metrics": entry["test_metrics_optimal_thr"],
        }

    model_bundle = {
        "model_name": best_model_name,
        "pipeline": best_estimator,
        "optimal_threshold": best_entry["optimal_threshold"],
        "feature_columns": ALL_FEATURES,
        "transformed_feature_names": feature_names,
        "shap_background": X_train_trans[bg_idx],
        "cv_roc_auc": best_entry["cv_roc_auc"],
        "test_metrics": best_entry["test_metrics_optimal_thr"],
        "available_models": top_model_names,
        "models": top_models_bundle,
    }
    joblib.dump(model_bundle, MODELS_DIR / "best_model.joblib")

    # Also save top 3 models if needed? Keep clean single production bundle + full comparison JSON
    final_rows = []
    roc_curves_data = {}
    for name, info in final_models_registry.items():
        m = info["test_metrics_optimal_thr"]
        final_rows.append(
            {
                "model": name,
                "tuned": info["is_tuned"],
                "cv_roc_auc": info["cv_roc_auc"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "recall": m["recall"],
                "precision": m["precision"],
                "specificity": m["specificity"],
                "f1": m["f1"],
                "accuracy": m["accuracy"],
                "threshold": info["optimal_threshold"],
                "confusion_matrix": m["confusion_matrix"],
                "default_thr_metrics": info["test_metrics_default_thr"],
            }
        )
        roc_curves_data[name] = info["roc_curve"]

    # Sort final_rows by cv_roc_auc descending
    final_rows.sort(key=lambda r: r["cv_roc_auc"], reverse=True)

    generate_evaluation_figures(
        roc_curves_data=roc_curves_data,
        final_rows=final_rows,
        tuning_comparison=tuning_comparison,
        best_model_name=best_model_name,
        best_cm=best_entry["test_metrics_optimal_thr"]["confusion_matrix"],
    )

    comparison_payload = {
        "dataset_split": {
            "total_after_cleaning": int(len(df)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_positive": pos_count,
            "test_positive": int((y_test == 1).sum()),
            "cv_folds": 5,
        },
        "best_model_name": best_model_name,
        "best_model_threshold": best_entry["optimal_threshold"],
        "baseline_results": baseline_results,
        "tuning_comparison": tuning_comparison,
        "final_comparison": final_rows,
        "roc_curves": roc_curves_data,
    }

    with open(MODELS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, ensure_ascii=False, indent=2)

    with open(MODELS_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(shap_payload, f, ensure_ascii=False, indent=2)

    print("\nAll models, metrics, SHAP values, and figures saved successfully!")


if __name__ == "__main__":
    main()
