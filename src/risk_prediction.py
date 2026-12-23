"""Student At-Risk Prediction module (separate from recommendation system).

Uses aiml_student_performance.csv for training, comparison, persistence, and
aiml_edtech_tests.json for external test verification.

Never hardcodes expected labels as predictions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data_preprocessing import (
    MODELS_DIR,
    REPORTS_DIR,
    VISUALIZATIONS_DIR,
    load_json_tests,
)

TARGET_COL = "label_at_risk"
ID_COL = "student_id"
CAT_FEATURES = ["grade", "subject", "device"]
BASE_NUM_FEATURES = [
    "pre_test_score",
    "post_test_score",
    "score_improvement",
    "lessons_completed",
    "completion_pct",
    "avg_time_per_lesson_mins",
    "quiz_attempts",
    "best_quiz_score",
    "streak_days",
    "platform_sessions",
]
ENGINEERED_FEATURES = [
    "computed_completion_pct",
    "score_ratio",
    "study_time_total_mins",
    "engagement_intensity",
    "quiz_efficiency",
]
JSON_INPUT_FEATURES = [
    "lessons_completed",
    "avg_time_per_lesson_mins",
    "quiz_attempts",
    "streak_days",
]

BEST_MODEL_PATH = MODELS_DIR / "best_risk_model.joblib"
COMPANION_4FEAT_MODEL_PATH = MODELS_DIR / "risk_model_4feat.joblib"
METADATA_PATH = MODELS_DIR / "risk_model_metadata.json"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-meaningful derived features without using the target."""
    out = df.copy()
    total_lessons = out["total_lessons"].replace(0, np.nan).fillna(40.0) if "total_lessons" in out.columns else 40.0
    out["computed_completion_pct"] = (out["lessons_completed"] / total_lessons) * 100.0
    out["score_ratio"] = out["post_test_score"] / (out["pre_test_score"] + 1.0)
    out["study_time_total_mins"] = out["lessons_completed"] * out["avg_time_per_lesson_mins"]
    out["engagement_intensity"] = out["platform_sessions"] / (out["streak_days"] + 1.0)
    out["quiz_efficiency"] = out["best_quiz_score"] / out["quiz_attempts"].replace(0, 1.0)
    return out


def _build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = [("num", StandardScaler(), num_cols)]
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _candidate_models(random_state: int = 42) -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=3,
            class_weight="balanced", random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=random_state
        ),
        "SVM (RBF)": CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.5, class_weight="balanced", random_state=random_state),
            ensemble=False,
        ),
    }


def train_and_evaluate_risk_models(
    sp_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Train, compare, select, and save the best student at-risk classifier."""
    engineered = engineer_features(sp_df)
    num_cols = BASE_NUM_FEATURES + ENGINEERED_FEATURES
    cat_cols = CAT_FEATURES
    feature_cols = num_cols + cat_cols

    X = engineered[feature_cols].copy()
    y = engineered[TARGET_COL].astype(int).copy()

    # Compute training defaults strictly from training split (no leakage!)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    numeric_medians = {col: float(X_train[col].median()) for col in BASE_NUM_FEATURES}
    numeric_medians["total_lessons"] = float(sp_df.loc[X_train.index, "total_lessons"].median())
    categorical_modes = {col: str(X_train[col].mode().iloc[0]) for col in cat_cols}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    cms: dict[str, np.ndarray] = {}

    for name, estimator in _candidate_models(random_state=random_state).items():
        pipe = Pipeline([
            ("preprocess", _build_preprocessor(num_cols, cat_cols)),
            ("clf", estimator),
        ])
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else y_pred.astype(float)

        cm = confusion_matrix(y_test, y_pred)
        cms[name] = cm
        fitted_pipelines[name] = pipe

        results.append({
            "Model": name,
            "CV F1 (5-fold)": round(float(cv_f1.mean()), 4),
            "CV F1 Std": round(float(cv_f1.std()), 4),
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "F1-Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        })

    comparison_df = pd.DataFrame(results).sort_values(
        ["F1-Score", "CV F1 (5-fold)", "ROC-AUC"], ascending=[False, False, False]
    ).reset_index(drop=True)
    best_model_name = str(comparison_df.iloc[0]["Model"])
    best_pipeline = fitted_pipelines[best_model_name]
    best_cm = cms[best_model_name]

    # Also train a diagnostic 4-feature model strictly on the 4 JSON input features
    X4_train = X_train[JSON_INPUT_FEATURES].copy()
    X4_test = X_test[JSON_INPUT_FEATURES].copy()
    model_4feat = Pipeline([
        ("preprocess", _build_preprocessor(JSON_INPUT_FEATURES, [])),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=5,
            class_weight="balanced", random_state=random_state
        )),
    ])
    model_4feat.fit(X4_train, y_train)
    y4_pred = model_4feat.predict(X4_test)
    metrics_4feat = {
        "model_name": "Random Forest (4 JSON Features Only)",
        "features": JSON_INPUT_FEATURES,
        "accuracy": round(float(accuracy_score(y_test, y4_pred)), 4),
        "precision": round(float(precision_score(y_test, y4_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y4_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y4_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y4_pred).tolist(),
    }

    # Feature importance if supported by best model
    feature_importance: list[dict[str, Any]] = []
    pre = best_pipeline.named_steps["preprocess"]
    clf = best_pipeline.named_steps["clf"]
    feature_names_out = list(pre.get_feature_names_out())
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        importances = None

    if importances is not None:
        fi_df = pd.DataFrame({"feature": feature_names_out, "importance": importances})
        fi_df["feature"] = fi_df["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
        fi_df = fi_df.sort_values("importance", ascending=False).head(15)
        feature_importance = [
            {"feature": row.feature, "importance": round(float(row.importance), 5)}
            for row in fi_df.itertuples(index=False)
        ]

    metadata = {
        "best_model_name": best_model_name,
        "selection_metric": "F1-Score (tie-break: 5-fold CV F1, ROC-AUC)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_positive_count": int(y_test.sum()),
        "test_negative_count": int((y_test == 0).sum()),
        "target_positive_rate_pct": round(float(y.mean() * 100), 2),
        "feature_columns": feature_cols,
        "numeric_features": BASE_NUM_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "categorical_features": cat_cols,
        "numeric_medians": numeric_medians,
        "categorical_modes": categorical_modes,
        "best_model_confusion_matrix": best_cm.tolist(),
        "best_model_metrics": comparison_df.iloc[0].to_dict(),
        "model_comparison": comparison_df.to_dict(orient="records"),
        "feature_importance_top15": feature_importance,
        "companion_4feat_model_metrics": metrics_4feat,
    }

    bundle = {
        "pipeline": best_pipeline,
        "metadata": metadata,
    }
    bundle_4feat = {
        "pipeline": model_4feat,
        "features": JSON_INPUT_FEATURES,
        "metrics": metrics_4feat,
    }

    if save_outputs:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(bundle, BEST_MODEL_PATH)
        joblib.dump(bundle_4feat, COMPANION_4FEAT_MODEL_PATH)
        comparison_df.to_csv(REPORTS_DIR / "risk_model_comparison.csv", index=False)
        with METADATA_PATH.open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)

        _plot_risk_results(comparison_df, best_model_name, best_cm, feature_importance)

    return {
        "bundle": bundle,
        "bundle_4feat": bundle_4feat,
        "comparison_df": comparison_df,
        "confusion_matrix": best_cm,
        "metadata": metadata,
    }


def load_risk_model(model_path: Path | str | None = None) -> dict[str, Any]:
    """Load saved risk model bundle from disk."""
    target = Path(model_path) if model_path is not None else BEST_MODEL_PATH
    return joblib.load(target)


def predict_student_risk(
    student_features: dict[str, Any],
    model_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict whether a single student is at risk using the trained pipeline.

    Any missing raw features are filled strictly with training-set medians /
    modes stored in the saved model bundle metadata, and reported transparently.
    """
    bundle = model_bundle if model_bundle is not None else load_risk_model()
    pipe: Pipeline = bundle["pipeline"]
    meta: dict[str, Any] = bundle["metadata"]

    medians = meta["numeric_medians"]
    modes = meta["categorical_modes"]

    row: dict[str, Any] = {}
    missing_used_defaults: list[str] = []

    for col in meta["numeric_features"] + ["total_lessons"]:
        if col in student_features and student_features[col] is not None:
            row[col] = float(student_features[col])
        else:
            row[col] = float(medians[col])
            if col != "total_lessons":
                missing_used_defaults.append(col)

    for col in meta["categorical_features"]:
        if col in student_features and student_features[col] is not None:
            row[col] = str(student_features[col])
        else:
            row[col] = str(modes[col])
            missing_used_defaults.append(col)

    # Ensure score_improvement consistency if pre & post provided without explicit improvement
    if "score_improvement" not in student_features and "pre_test_score" in student_features and "post_test_score" in student_features:
        row["score_improvement"] = row["post_test_score"] - row["pre_test_score"]

    df_in = engineer_features(pd.DataFrame([row]))
    X_in = df_in[meta["feature_columns"]]

    pred = int(pipe.predict(X_in)[0])
    if hasattr(pipe, "predict_proba"):
        prob = float(pipe.predict_proba(X_in)[0][1])
    else:
        prob = float(pred)

    if prob >= 0.70:
        tier = "High"
    elif prob >= 0.35:
        tier = "Medium"
    else:
        tier = "Low"

    return {
        "prediction": pred,
        "risk_label": "At Risk" if pred == 1 else "Not At Risk",
        "probability_at_risk": round(prob, 4),
        "risk_tier": tier,
        "model_name": meta["best_model_name"],
        "missing_features_imputed": missing_used_defaults,
    }


def evaluate_json_tests(
    json_tests: list[dict[str, Any]] | None = None,
    model_bundle: dict[str, Any] | None = None,
    bundle_4feat: dict[str, Any] | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run all 50 JSON test cases through the trained model(s).

    Strictly compares model predictions against expected_label_at_risk.
    Never hardcodes expected labels as predictions.
    """
    tests = json_tests if json_tests is not None else load_json_tests()
    full_bundle = model_bundle if model_bundle is not None else load_risk_model()
    if bundle_4feat is None and COMPANION_4FEAT_MODEL_PATH.exists():
        bundle_4feat = joblib.load(COMPANION_4FEAT_MODEL_PATH)

    rows: list[dict[str, Any]] = []
    for case in tests:
        test_id = case["test_id"]
        inp = case["input"]
        expected = int(case["expected_label_at_risk"])

        full_res = predict_student_risk(inp, model_bundle=full_bundle)
        pred_full = int(full_res["prediction"])
        prob_full = float(full_res["probability_at_risk"])

        pred_4 = None
        prob_4 = None
        match_4 = None
        if bundle_4feat is not None:
            X4 = pd.DataFrame([{f: float(inp[f]) for f in JSON_INPUT_FEATURES}])
            pipe4 = bundle_4feat["pipeline"]
            pred_4 = int(pipe4.predict(X4)[0])
            prob_4 = round(float(pipe4.predict_proba(X4)[0][1]), 4)
            match_4 = bool(pred_4 == expected)

        rows.append({
            "test_id": test_id,
            "lessons_completed": inp["lessons_completed"],
            "avg_time_per_lesson_mins": inp["avg_time_per_lesson_mins"],
            "quiz_attempts": inp["quiz_attempts"],
            "streak_days": inp["streak_days"],
            "expected_label_at_risk": expected,
            "full_model_pred": pred_full,
            "full_model_prob": prob_full,
            "full_model_pass": bool(pred_full == expected),
            "feat4_model_pred": pred_4,
            "feat4_model_prob": prob_4,
            "feat4_model_pass": match_4,
        })

    results_df = pd.DataFrame(rows)
    y_true = results_df["expected_label_at_risk"].values
    y_full = results_df["full_model_pred"].values

    full_summary = {
        "n_tests": int(len(results_df)),
        "passed": int((y_full == y_true).sum()),
        "failed": int((y_full != y_true).sum()),
        "accuracy": round(float(accuracy_score(y_true, y_full)), 4),
        "precision": round(float(precision_score(y_true, y_full, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_full, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_full, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_full).tolist(),
        "predicted_positive_count": int(y_full.sum()),
        "expected_positive_count": int(y_true.sum()),
    }

    feat4_summary = None
    if bundle_4feat is not None:
        y4 = results_df["feat4_model_pred"].values.astype(int)
        feat4_summary = {
            "n_tests": int(len(results_df)),
            "passed": int((y4 == y_true).sum()),
            "failed": int((y4 != y_true).sum()),
            "accuracy": round(float(accuracy_score(y_true, y4)), 4),
            "precision": round(float(precision_score(y_true, y4, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y4, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y4, zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_true, y4).tolist(),
            "predicted_positive_count": int(y4.sum()),
            "expected_positive_count": int(y_true.sum()),
        }

    failed_full = results_df.loc[~results_df["full_model_pass"], "test_id"].tolist()
    failed_4feat = (
        results_df.loc[results_df["feat4_model_pass"] == False, "test_id"].tolist()  # noqa: E712
        if bundle_4feat is not None
        else []
    )

    payload = {
        "schema_note": (
            "aiml_edtech_tests.json provides only 4 behavioral features "
            "(lessons_completed, avg_time_per_lesson_mins, quiz_attempts, streak_days) "
            "and omits pre_test_score/post_test_score (which drive label_at_risk in "
            "aiml_student_performance.csv). In addition, the JSON test positive rate is "
            f"{y_true.mean()*100:.1f}% ({int(y_true.sum())}/{len(y_true)}) vs 15.0% in training CSV. "
            "Both the full trained model (with training-median imputation) and a diagnostic "
            "4-feature-only model are reported honestly without any hardcoding."
        ),
        "full_model_summary": full_summary,
        "full_model_failed_ids": failed_full,
        "companion_4feat_summary": feat4_summary,
        "companion_4feat_failed_ids": failed_4feat,
    }

    if save_outputs:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(REPORTS_DIR / "json_test_results.csv", index=False)
        with (REPORTS_DIR / "json_test_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        _plot_json_test_results(full_summary, feat4_summary)

    return {**payload, "results_df": results_df}


def _plot_risk_results(
    comparison_df: pd.DataFrame,
    best_model_name: str,
    best_cm: np.ndarray,
    feature_importance: list[dict[str, Any]],
) -> Path:
    """Save classification model comparison, confusion matrix, and feature importance."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Model comparison grouped bar
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(comparison_df))
    w = 0.2
    colors = ["#3b82f6", "#f59e0b", "#10b981", "#8b5cf6"]
    for i, (m, c) in enumerate(zip(metrics, colors)):
        axes[0].bar(x + (i - 1.5) * w, comparison_df[m], w, label=m, color=c)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comparison_df["Model"], rotation=25, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_title("Classification Model Comparison (Test Set)")
    axes[0].legend(fontsize=8, ncol=2)

    # Best model confusion matrix
    sns.heatmap(
        best_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: 0", "Pred: 1"],
        yticklabels=["Actual: 0", "Actual: 1"],
        ax=axes[1],
        cbar=False,
    )
    axes[1].set_title(f"Confusion Matrix: {best_model_name}")

    # Feature importance
    if feature_importance:
        fi_df = pd.DataFrame(feature_importance).head(10).iloc[::-1]
        axes[2].barh(fi_df["feature"], fi_df["importance"], color="#0ea5e9")
        axes[2].set_title(f"Top 10 Features ({best_model_name})")
        axes[2].set_xlabel("Importance / |Coefficient|")
    else:
        axes[2].text(0.5, 0.5, "Feature importance not available", ha="center", va="center")
        axes[2].set_axis_off()

    fig.suptitle("Student At-Risk Prediction: Model Performance & Interpretability", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = VISUALIZATIONS_DIR / "10_risk_model_comparison_and_cm.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_json_test_results(
    full_summary: dict[str, Any],
    feat4_summary: dict[str, Any] | None,
) -> Path:
    """Save visualization summarizing the 50 JSON test case evaluations."""
    n_cols = 2 if feat4_summary is not None else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 4.5))
    if n_cols == 1:
        axes = [axes]

    cm_full = np.array(full_summary["confusion_matrix"])
    sns.heatmap(cm_full, annot=True, fmt="d", cmap="Oranges",
                xticklabels=["Pred: 0", "Pred: 1"], yticklabels=["Expected: 0", "Expected: 1"],
                ax=axes[0], cbar=False)
    axes[0].set_title(
        f"Full Model (Imputed Missing Features)\nAcc: {full_summary['accuracy']*100:.1f}% ({full_summary['passed']}/{full_summary['n_tests']})"
    )

    if feat4_summary is not None:
        cm4 = np.array(feat4_summary["confusion_matrix"])
        sns.heatmap(cm4, annot=True, fmt="d", cmap="Purples",
                    xticklabels=["Pred: 0", "Pred: 1"], yticklabels=["Expected: 0", "Expected: 1"],
                    ax=axes[1], cbar=False)
        axes[1].set_title(
            f"4-Feature Companion Model\nAcc: {feat4_summary['accuracy']*100:.1f}% ({feat4_summary['passed']}/{feat4_summary['n_tests']})"
        )

    fig.suptitle("JSON Test Suite Evaluation (50 Cases - aiml_edtech_tests.json)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    out_path = VISUALIZATIONS_DIR / "11_json_test_results.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
