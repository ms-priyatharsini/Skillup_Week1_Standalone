"""Data loading, inspection, cleaning, matrix construction, and EDA charts.

All paths resolve strictly inside SkillUp_Week1_Standalone/ to ensure
complete project isolation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

STUDENT_PERF_FILE = DATA_DIR / "aiml_student_performance.csv"
CONTENT_ENG_FILE = DATA_DIR / "aiml_content_engagement.csv"
JSON_TESTS_FILE = DATA_DIR / "aiml_edtech_tests.json"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})


def ensure_directories() -> None:
    """Ensure all output directories exist inside the project root."""
    for directory in (VISUALIZATIONS_DIR, REPORTS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_student_performance(path: Path | str | None = None) -> pd.DataFrame:
    """Load aiml_student_performance.csv."""
    target = Path(path) if path is not None else STUDENT_PERF_FILE
    return pd.read_csv(target)


def load_content_engagement(path: Path | str | None = None) -> pd.DataFrame:
    """Load aiml_content_engagement.csv."""
    target = Path(path) if path is not None else CONTENT_ENG_FILE
    return pd.read_csv(target)


def load_json_tests(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load aiml_edtech_tests.json."""
    target = Path(path) if path is not None else JSON_TESTS_FILE
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data


def inspect_dataframe(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Return structured quality and schema inspection summary."""
    missing_by_col = {col: int(val) for col, val in df.isna().sum().items()}
    return {
        "name": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values_total": int(df.isna().sum().sum()),
        "missing_by_column": missing_by_col,
        "exact_duplicate_rows": int(df.duplicated().sum()),
    }


def clean_student_performance(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean student performance dataset and record quality notes."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Strip whitespace on string columns
    obj_cols = cleaned.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in obj_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Remove exact duplicate rows
    exact_dups = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Handle missing values safely (median for numeric, mode for categorical)
    missing_filled = int(cleaned.isna().sum().sum())
    for col in cleaned.columns:
        if cleaned[col].isna().any():
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())
            else:
                mode_vals = cleaned[col].mode()
                fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)

    # Enforce integer target column
    cleaned["label_at_risk"] = cleaned["label_at_risk"].astype(int)

    # Verify arithmetic consistency notes (without overwriting raw columns)
    expected_improvement = cleaned["post_test_score"] - cleaned["pre_test_score"]
    improvement_exact_matches = int((cleaned["score_improvement"] == expected_improvement).sum())

    computed_pct = (cleaned["lessons_completed"] / cleaned["total_lessons"].replace(0, np.nan)) * 100.0
    completion_pct_matches = int(np.isclose(cleaned["completion_pct"], computed_pct, atol=1e-4).sum())

    report = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "exact_duplicates_removed": exact_dups,
        "missing_values_filled": missing_filled,
        "unique_students": int(cleaned["student_id"].nunique()),
        "score_improvement_exact_matches": improvement_exact_matches,
        "completion_pct_exact_matches": completion_pct_matches,
        "target_distribution": {
            str(k): int(v) for k, v in cleaned["label_at_risk"].value_counts().sort_index().items()
        },
        "target_positive_rate_pct": round(float(cleaned["label_at_risk"].mean() * 100), 2),
    }
    return cleaned, report


def clean_content_engagement(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean content engagement dataset and construct canonical content_item IDs.

    The raw CSV has no explicit content_id column, so each unique content item
    is defined as '<subject> | <content_type>' (10 subjects x 6 types = 60 items).
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    obj_cols = cleaned.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in obj_cols:
        if col != "date":
            cleaned[col] = cleaned[col].astype(str).str.strip()

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")

    exact_dups = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    missing_filled = int(cleaned.isna().sum().sum())
    for col in cleaned.columns:
        if cleaned[col].isna().any():
            if col == "date":
                cleaned[col] = cleaned[col].fillna(cleaned[col].dropna().median())
            elif pd.api.types.is_numeric_dtype(cleaned[col]):
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())
            else:
                mode_vals = cleaned[col].mode()
                fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)

    # Canonical item identifier
    cleaned["content_item"] = cleaned["subject"] + " | " + cleaned["content_type"]

    # Detect duplicate (student_id, content_item) interactions
    pair_dup_mask = cleaned.duplicated(subset=["student_id", "content_item"], keep=False)
    duplicate_pairs_count = int(cleaned.duplicated(subset=["student_id", "content_item"]).sum())
    duplicate_pair_records = cleaned.loc[
        pair_dup_mask, ["engagement_id", "student_id", "content_item", "date", "engagement_score"]
    ].sort_values(["student_id", "content_item", "date"]).to_dict(orient="records")

    user_item_counts = cleaned.groupby("student_id")["content_item"].nunique()
    report = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "exact_duplicates_removed": exact_dups,
        "missing_values_filled": missing_filled,
        "unique_students": int(cleaned["student_id"].nunique()),
        "unique_subjects": int(cleaned["subject"].nunique()),
        "unique_content_types": int(cleaned["content_type"].nunique()),
        "unique_content_items": int(cleaned["content_item"].nunique()),
        "duplicate_user_item_interactions": duplicate_pairs_count,
        "duplicate_user_item_records": [
            {**rec, "date": str(rec["date"])[:10]} for rec in duplicate_pair_records
        ],
        "eligible_users_ge2_items": int((user_item_counts >= 2).sum()),
        "single_interaction_users": int((user_item_counts == 1).sum()),
        "date_min": str(cleaned["date"].min())[:10],
        "date_max": str(cleaned["date"].max())[:10],
    }
    return cleaned, report


def aggregate_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repeated (student_id, content_item) interactions safely.

    Keeps the latest interaction date and averages engagement_score while
    preserving useful interaction metadata.
    """
    if "content_item" not in df.columns:
        raise ValueError("DataFrame must include 'content_item'. Run clean_content_engagement first.")
    agg = (
        df.groupby(["student_id", "content_item", "subject", "content_type"], as_index=False)
        .agg(
            engagement_score=("engagement_score", "mean"),
            time_spent_mins=("time_spent_mins", "sum"),
            completed=("completed", "max"),
            replayed=("replayed", "max"),
            liked=("liked", "max"),
            notes_taken=("notes_taken", "max"),
            difficulty_rating=("difficulty_rating", "mean"),
            date=("date", "max"),
            interaction_events=("engagement_id", "count"),
        )
    )
    return agg


def build_interaction_matrix(
    df: pd.DataFrame,
    value_col: str = "engagement_score",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build user-item interaction matrix and compute sparsity statistics."""
    if "content_item" not in df.columns:
        raise ValueError("DataFrame must include 'content_item'. Run clean_content_engagement first.")

    matrix = df.pivot_table(
        index="student_id",
        columns="content_item",
        values=value_col,
        aggfunc="mean",
        fill_value=0.0,
    )
    matrix = matrix.sort_index(axis=0).sort_index(axis=1)

    n_users, n_items = matrix.shape
    total_cells = n_users * n_items
    non_zero = int((matrix.values > 0).sum())
    sparsity = 1.0 - (non_zero / total_cells) if total_cells > 0 else 0.0
    density = (non_zero / total_cells) if total_cells > 0 else 0.0

    user_nnz = (matrix > 0).sum(axis=1)
    item_nnz = (matrix > 0).sum(axis=0)

    stats = {
        "n_users": int(n_users),
        "n_items": int(n_items),
        "total_cells": int(total_cells),
        "non_zero_interactions": non_zero,
        "sparsity_ratio": round(float(sparsity), 6),
        "sparsity_pct": round(float(sparsity * 100), 2),
        "density_pct": round(float(density * 100), 2),
        "avg_interactions_per_user": round(float(user_nnz.mean()), 3),
        "max_interactions_per_user": int(user_nnz.max()),
        "avg_interactions_per_item": round(float(item_nnz.mean()), 3),
        "min_interactions_per_item": int(item_nnz.min()),
        "max_interactions_per_item": int(item_nnz.max()),
        "eligible_users_ge2": int((user_nnz >= 2).sum()),
    }
    return matrix, stats


def generate_eda_visualizations(
    sp_df: pd.DataFrame,
    ce_df: pd.DataFrame,
    user_item_matrix: pd.DataFrame,
    output_dir: Path | str | None = None,
) -> list[str]:
    """Generate and save all EDA visualizations to visualizations/."""
    out_dir = Path(output_dir) if output_dir is not None else VISUALIZATIONS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Student interaction distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    user_counts = ce_df.groupby("student_id").size()
    dist = user_counts.value_counts().sort_index()
    bars = axes[0].bar(dist.index.astype(str), dist.values, color="#2563eb", edgecolor="white")
    for bar, val in zip(bars, dist.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 5, f"{val}\n({val/len(user_counts)*100:.1f}%)",
                     ha="center", va="bottom", fontsize=8.5)
    axes[0].set_title("Interactions per Student (Count)")
    axes[0].set_xlabel("Number of Content Interactions")
    axes[0].set_ylabel("Number of Students")
    axes[0].set_ylim(0, dist.max() * 1.2)

    all_sp_students = sp_df["student_id"].nunique()
    active_students = len(user_counts)
    inactive_students = max(all_sp_students - active_students, 0)
    labels = ["0 interactions\n(No eng. log)", "1 interaction\n(Cold for eval)", "≥2 interactions\n(Eval-eligible)"]
    counts = [inactive_students, int((user_counts == 1).sum()), int((user_counts >= 2).sum())]
    colors = ["#94a3b8", "#f59e0b", "#10b981"]
    bars2 = axes[1].bar(labels, counts, color=colors, edgecolor="white")
    for bar, val in zip(bars2, counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 10, f"{val}\n({val/all_sp_students*100:.1f}%)",
                     ha="center", va="bottom", fontsize=8.5)
    axes[1].set_title(f"Student Coverage (Total N = {all_sp_students})")
    axes[1].set_ylabel("Number of Students")
    axes[1].set_ylim(0, max(counts) * 1.2)

    fig.suptitle("SkillUp EDA: Student Interaction Distribution", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_dir / "01_student_interaction_distribution.png"
    fig.savefig(p)
    plt.close(fig)
    saved.append(str(p))

    # 2. Content popularity analysis (Top 15 & Bottom 10)
    item_stats = (
        ce_df.groupby("content_item")
        .agg(count=("engagement_id", "count"), mean_score=("engagement_score", "mean"))
        .sort_values(["count", "mean_score"], ascending=[False, False])
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    top15 = item_stats.head(15).iloc[::-1]
    axes[0].barh(top15.index, top15["count"], color="#0ea5e9")
    for idx, (val, sc) in enumerate(zip(top15["count"], top15["mean_score"])):
        axes[0].text(val + 0.15, idx, f"{val} (avg {sc:.2f})", va="center", fontsize=8)
    axes[0].set_title("Top 15 Most Popular Content Items")
    axes[0].set_xlabel("Interaction Count")
    axes[0].set_xlim(0, top15["count"].max() * 1.35)

    bot10 = item_stats.tail(10)
    axes[1].barh(bot10.index, bot10["count"], color="#f97316")
    for idx, (val, sc) in enumerate(zip(bot10["count"], bot10["mean_score"])):
        axes[1].text(val + 0.15, idx, f"{val} (avg {sc:.2f})", va="center", fontsize=8)
    axes[1].set_title("Bottom 10 Least Popular Content Items")
    axes[1].set_xlabel("Interaction Count")
    axes[1].set_xlim(0, max(top15["count"].max(), 10) * 0.9)

    fig.suptitle("SkillUp EDA: Content Popularity (Subject | Content Type)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_dir / "02_content_popularity_analysis.png"
    fig.savefig(p)
    plt.close(fig)
    saved.append(str(p))

    # 3. Subject-wise analysis
    subj_stats = (
        ce_df.groupby("subject")
        .agg(
            interactions=("engagement_id", "count"),
            avg_engagement=("engagement_score", "mean"),
            completion_rate=("completed", "mean"),
        )
        .sort_values("interactions", ascending=False)
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].barh(subj_stats.index[::-1], subj_stats["interactions"][::-1], color="#6366f1")
    axes[0].set_title("Interactions by Subject")
    axes[0].set_xlabel("Count")

    subj_eng = subj_stats.sort_values("avg_engagement", ascending=True)
    axes[1].barh(subj_eng.index, subj_eng["avg_engagement"], color="#14b8a6")
    axes[1].set_title("Avg Engagement Score by Subject")
    axes[1].set_xlabel("Mean Engagement Score")
    axes[1].set_xlim(0.35, 0.7)

    subj_comp = subj_stats.sort_values("completion_rate", ascending=True)
    axes[2].barh(subj_comp.index, subj_comp["completion_rate"] * 100, color="#eab308")
    axes[2].set_title("Completion Rate by Subject (%)")
    axes[2].set_xlabel("Completed (%)")
    axes[2].set_xlim(40, 85)

    fig.suptitle("SkillUp EDA: Subject-Wise Engagement Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_dir / "03_subject_wise_analysis.png"
    fig.savefig(p)
    plt.close(fig)
    saved.append(str(p))

    # 4. Content type analysis
    ct_stats = (
        ce_df.groupby("content_type")
        .agg(
            interactions=("engagement_id", "count"),
            avg_time=("time_spent_mins", "mean"),
            completion_rate=("completed", "mean"),
            like_rate=("liked", "mean"),
        )
        .sort_values("interactions", ascending=False)
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].bar(ct_stats.index, ct_stats["interactions"], color="#3b82f6")
    axes[0, 0].set_title("Interactions by Content Type")
    axes[0, 0].tick_params(axis="x", rotation=25)

    axes[0, 1].bar(ct_stats.index, ct_stats["avg_time"], color="#8b5cf6")
    axes[0, 1].set_title("Avg Time Spent (mins)")
    axes[0, 1].tick_params(axis="x", rotation=25)

    axes[1, 0].bar(ct_stats.index, ct_stats["completion_rate"] * 100, color="#10b981")
    axes[1, 0].set_title("Completion Rate (%)")
    axes[1, 0].tick_params(axis="x", rotation=25)

    axes[1, 1].bar(ct_stats.index, ct_stats["like_rate"] * 100, color="#f43f5e")
    axes[1, 1].set_title("Like Rate (%)")
    axes[1, 1].tick_params(axis="x", rotation=25)

    fig.suptitle("SkillUp EDA: Content Type Analysis", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    p = out_dir / "04_content_type_analysis.png"
    fig.savefig(p)
    plt.close(fig)
    saved.append(str(p))

    # 5. Engagement score distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(ce_df["engagement_score"], bins=20, kde=True, ax=axes[0], color="#2563eb")
    mean_es = ce_df["engagement_score"].mean()
    median_es = ce_df["engagement_score"].median()
    axes[0].axvline(mean_es, color="#ef4444", linestyle="--", label=f"Mean = {mean_es:.3f}")
    axes[0].axvline(median_es, color="#10b981", linestyle="-.", label=f"Median = {median_es:.3f}")
    axes[0].set_title("Engagement Score Distribution")
    axes[0].set_xlabel("Engagement Score")
    axes[0].legend()

    sns.boxplot(data=ce_df, x="content_type", y="engagement_score", ax=axes[1], palette="Set2", hue="content_type", legend=False)
    axes[1].set_title("Engagement Score by Content Type")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=25)

    fig.suptitle("SkillUp EDA: Engagement Score Distribution", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_dir / "05_engagement_score_distribution.png"
    fig.savefig(p)
    plt.close(fig)
    saved.append(str(p))

    # 6. User activity analysis over time & subject-by-type heatmap
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    monthly = ce_df.set_index("date").resample("ME")["engagement_id"].count()
    axes[0].plot(monthly.index, monthly.values, marker="o", color="#0284c7", linewidth=2)
    axes[0].fill_between(monthly.index, monthly.values, alpha=0.15, color="#0284c7")
    axes[0].set_title("Monthly Engagement Activity (2023–2024)")
    axes[0].set_ylabel("Interactions per Month")
    axes[0].tick_params(axis="x", rotation=30)

    pivot_hm = ce_df.pivot_table(index="subject", columns="content_type", values="engagement_id", aggfunc="count", fill_value=0)
    sns.heatmap(pivot_hm, annot=True, fmt="d", cmap="YlGnBu", ax=axes[1], cbar_kws={"label": "Interactions"})
    axes[1].set_title("Subject × Content Type Interaction Counts")
    axes[1].set_xlabel("Content Type")
    axes[1].set_ylabel("Subject")

    fig.suptitle("SkillUp EDA: User Activity Trend & Content Matrix", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_dir / "06_user_activity_analysis.png"
    fig.savefig(p)
    plt.close(fig)
    saved.append(str(p))

    # 7. Interaction matrix sparsity visualization
    n_users, n_items = user_item_matrix.shape
    nnz = int((user_item_matrix.values > 0).sum())
    sparsity_pct = (1.0 - nnz / (n_users * n_items)) * 100
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.8, 1]})

    active_order = (user_item_matrix > 0).sum(axis=1).sort_values(ascending=False).head(60).index
    sub_mat = (user_item_matrix.loc[active_order] > 0).astype(int)
    axes[0].imshow(sub_mat.values, aspect="auto", cmap="Blues", interpolation="nearest")
    axes[0].set_title("Binary Interaction Spy Plot (Top 60 Active Users × 60 Items)")
    axes[0].set_xlabel("Content Items (60)")
    axes[0].set_ylabel("Top 60 Active Users")

    axes[1].bar(["Observed\n(Non-Zero)", "Unobserved\n(Zero)"], [nnz, n_users * n_items - nnz],
                color=["#10b981", "#cbd5e1"])
    axes[1].set_title(f"Matrix Sparsity: {sparsity_pct:.2f}% Sparse")
    axes[1].set_ylabel("Number of Cells")
    axes[1].text(0, nnz + 600, f"{nnz:,}\n({100-sparsity_pct:.2f}%)", ha="center", fontweight="bold")
    axes[1].text(1, n_users * n_items - nnz + 600, f"{n_users*n_items-nnz:,}\n({sparsity_pct:.2f}%)", ha="center", fontweight="bold")
    axes[1].set_ylim(0, n_users * n_items * 1.15)

    fig.suptitle(f"User-Item Interaction Matrix ({n_users} Users × {n_items} Items)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_dir / "07_interaction_matrix_sparsity.png"
    fig.savefig(p)
    plt.close(fig)
    saved.append(str(p))

    # 8. Student Performance EDA (for At-Risk module)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    risk_counts = sp_df["label_at_risk"].value_counts().sort_index()
    bars = axes[0].bar(["Not At Risk (0)", "At Risk (1)"], risk_counts.values, color=["#22c55e", "#ef4444"])
    for bar, val in zip(bars, risk_counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 15, f"{val} ({val/len(sp_df)*100:.1f}%)",
                     ha="center", fontweight="bold")
    axes[0].set_title("At-Risk Target Distribution")
    axes[0].set_ylabel("Students")
    axes[0].set_ylim(0, risk_counts.max() * 1.18)

    palette = {0: "#22c55e", 1: "#ef4444"}
    sns.scatterplot(data=sp_df, x="pre_test_score", y="post_test_score", hue="label_at_risk",
                    palette=palette, alpha=0.65, s=30, ax=axes[1])
    axes[1].axhline(50, color="#1f2937", linestyle="--", linewidth=1, label="post_test = 50")
    axes[1].set_title("Pre-Test vs Post-Test Score by Risk Label")
    axes[1].legend(title="At Risk", fontsize=8)

    num_cols = [
        "pre_test_score", "post_test_score", "score_improvement",
        "lessons_completed", "completion_pct", "avg_time_per_lesson_mins",
        "quiz_attempts", "best_quiz_score", "streak_days", "platform_sessions", "label_at_risk",
    ]
    corr = sp_df[num_cols].corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 6.5}, ax=axes[2])
    axes[2].set_title("Numeric Feature Correlation Heatmap")
    axes[2].tick_params(axis="both", labelsize=7)

    fig.suptitle("Student Performance EDA (At-Risk Prediction Module)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_dir / "08_student_performance_eda.png"
    fig.savefig(p)
    plt.close(fig)
    saved.append(str(p))

    return saved
