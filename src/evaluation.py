"""Leak-free evaluation pipeline for SkillUp recommendation models.

Fixes the Hit Rate@5 = 0.0 issue properly by:
1. Using canonical (subject | content_type) item identifiers instead of unique
   engagement_id values.
2. Performing a strict per-user train/test split on eligible users (>= 2
   distinct content interactions), holding out 1 interaction per user.
3. Fitting recommenders strictly on training data with zero overlap assertions.
4. Computing Hit Rate@K, Precision@K, Recall@K, NDCG@K, Catalog Coverage@K,
   and Collaborative Fallback Rate across all eligible users.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_preprocessing import REPORTS_DIR, VISUALIZATIONS_DIR, aggregate_interactions
from .recommendation import ItemItemCFRecommender, PopularityRecommender, UserUserCFRecommender


def per_user_train_test_split(
    ce_df: pd.DataFrame,
    min_interactions: int = 2,
    test_strategy: str = "latest",
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split aggregated user-item interactions per user with zero leakage.

    For every user with at least `min_interactions` distinct content items,
    holds out exactly 1 item into `test_df`. All remaining interactions (and
    all single-interaction users) go into `train_df`.
    """
    if test_strategy not in {"latest", "random"}:
        raise ValueError("test_strategy must be 'latest' or 'random'")

    agg_df = aggregate_interactions(ce_df).copy()
    agg_df = agg_df.sort_values(["student_id", "date", "content_item"]).reset_index(drop=True)

    user_counts = agg_df.groupby("student_id")["content_item"].nunique()
    eligible_users = sorted(user_counts[user_counts >= min_interactions].index.tolist())
    eligible_set = set(eligible_users)

    rng = np.random.default_rng(random_state)
    test_indices: list[int] = []

    for uid in eligible_users:
        user_idx = agg_df.index[agg_df["student_id"] == uid].tolist()
        if test_strategy == "latest":
            test_indices.append(user_idx[-1])
        else:
            chosen = int(rng.choice(user_idx))
            test_indices.append(chosen)

    test_mask = agg_df.index.isin(test_indices)
    test_df = agg_df.loc[test_mask].copy().reset_index(drop=True)
    train_df = agg_df.loc[~test_mask].copy().reset_index(drop=True)

    # Leakage assertion: zero (student_id, content_item) overlap
    train_pairs = set(zip(train_df["student_id"], train_df["content_item"]))
    test_pairs = set(zip(test_df["student_id"], test_df["content_item"]))
    overlap = train_pairs & test_pairs
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED: {len(overlap)} overlapping user-item pairs!"

    # Also verify every evaluated user exists in train_df
    assert eligible_set.issubset(set(train_df["student_id"])), "Eligible user missing from train_df!"

    info = {
        "total_aggregated_interactions": int(len(agg_df)),
        "total_unique_users": int(agg_df["student_id"].nunique()),
        "total_unique_items": int(agg_df["content_item"].nunique()),
        "min_interactions_for_eval": int(min_interactions),
        "test_strategy": test_strategy,
        "random_state": int(random_state),
        "n_train_interactions": int(len(train_df)),
        "n_test_interactions": int(len(test_df)),
        "n_evaluated_users": int(len(eligible_users)),
        "n_excluded_single_interaction_users": int(agg_df["student_id"].nunique() - len(eligible_users)),
        "train_test_pair_overlap": 0,
    }
    return train_df, test_df, info


def compute_ranking_metrics_for_user(
    recommended_items: list[str],
    relevant_items: set[str],
    k: int = 5,
) -> dict[str, float]:
    """Compute Hit Rate@K, Precision@K, Recall@K, and NDCG@K for one user."""
    top_k = recommended_items[:k]
    hits = [1.0 if item in relevant_items else 0.0 for item in top_k]
    n_hits = sum(hits)

    hit_rate = 1.0 if n_hits > 0 else 0.0
    precision = n_hits / k if k > 0 else 0.0
    recall = n_hits / len(relevant_items) if relevant_items else 0.0

    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(hits))
    ideal_hits = [1.0] * min(len(relevant_items), k)
    idcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(ideal_hits))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "hit_rate": hit_rate,
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
    }


def evaluate_recommender(
    model: PopularityRecommender | UserUserCFRecommender | ItemItemCFRecommender,
    test_df: pd.DataFrame,
    all_items: set[str],
    k: int = 5,
    item_col: str = "content_item",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate a fitted recommender across all users in test_df."""
    ground_truth = test_df.groupby("student_id")[item_col].apply(set).to_dict()
    rows: list[dict[str, Any]] = []
    recommended_catalog: set[str] = set()
    total_rec_slots = 0
    fallback_slots = 0
    cf_slots = 0

    for uid in sorted(ground_truth.keys()):
        relevant = ground_truth[uid]
        recs = model.recommend(uid, k=k, exclude_seen=True, exclude_completed=True)
        rec_items = [r["content_item"] for r in recs]
        recommended_catalog.update(rec_items)

        for r in recs:
            total_rec_slots += 1
            if r.get("source") in {"collaborative", "item_cf"}:
                cf_slots += 1
            elif r.get("source") == "popularity_fallback":
                fallback_slots += 1

        metrics = compute_ranking_metrics_for_user(rec_items, relevant, k=k)
        rows.append({
            "student_id": uid,
            "held_out_items": ", ".join(sorted(relevant)),
            "top_k_recommendations": ", ".join(rec_items),
            "hit_rate": metrics["hit_rate"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "ndcg": metrics["ndcg"],
            "n_cf_recs": sum(1 for r in recs if r.get("source") in {"collaborative", "item_cf"}),
            "n_fallback_recs": sum(1 for r in recs if r.get("source") == "popularity_fallback"),
        })

    per_user_df = pd.DataFrame(rows)
    n_users = len(per_user_df)
    summary = {
        "n_evaluated_users": int(n_users),
        f"hit_rate@{k}": round(float(per_user_df["hit_rate"].mean()), 4),
        f"precision@{k}": round(float(per_user_df["precision"].mean()), 4),
        f"recall@{k}": round(float(per_user_df["recall"].mean()), 4),
        f"ndcg@{k}": round(float(per_user_df["ndcg"].mean()), 4),
        "hits_count": int(per_user_df["hit_rate"].sum()),
        f"catalog_coverage@{k}_pct": round(float(len(recommended_catalog) / len(all_items) * 100), 2) if all_items else 0.0,
        "unique_items_recommended": int(len(recommended_catalog)),
        "total_catalog_items": int(len(all_items)),
        "cf_recommendation_share_pct": round(float(cf_slots / total_rec_slots * 100), 2) if total_rec_slots else 0.0,
        "fallback_share_pct": round(float(fallback_slots / total_rec_slots * 100), 2) if total_rec_slots else 0.0,
    }
    return summary, per_user_df


def run_recommendation_evaluation(
    ce_df: pd.DataFrame,
    k: int = 5,
    test_strategy: str = "latest",
    random_state: int = 42,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run complete leak-free recommender comparison and robustness check."""
    train_df, test_df, split_info = per_user_train_test_split(
        ce_df, min_interactions=2, test_strategy=test_strategy, random_state=random_state
    )
    all_items = set(train_df["content_item"]).union(set(test_df["content_item"]))

    # Fit models STRICTLY on train_df
    pop_model = PopularityRecommender(score_mode="count").fit(train_df)
    cf_model = UserUserCFRecommender(
        min_interactions=1, top_n_neighbors=20, min_similarity=0.0, score_mode="weighted_sum"
    ).fit(train_df)

    pop_metrics, pop_per_user = evaluate_recommender(pop_model, test_df, all_items, k=k)
    cf_metrics, cf_per_user = evaluate_recommender(cf_model, test_df, all_items, k=k)

    # Theoretical random baseline expectation for 1 held-out item
    avg_train_items_per_eval_user = (
        train_df.loc[train_df["student_id"].isin(test_df["student_id"])]
        .groupby("student_id")["content_item"]
        .nunique()
        .mean()
    )
    denom = max(len(all_items) - avg_train_items_per_eval_user, 1.0)
    expected_random_hr = min(k / denom, 1.0)

    # Multi-seed robustness check (5 random holdout seeds, never cherry-picked)
    seed_results: list[dict[str, float]] = []
    for seed in [7, 21, 42, 84, 123]:
        tr_s, te_s, _ = per_user_train_test_split(ce_df, min_interactions=2, test_strategy="random", random_state=seed)
        pm = PopularityRecommender(score_mode="count").fit(tr_s)
        cm = UserUserCFRecommender(min_interactions=1, top_n_neighbors=20, min_similarity=0.0, score_mode="weighted_sum").fit(tr_s)
        pm_res, _ = evaluate_recommender(pm, te_s, all_items, k=k)
        cm_res, _ = evaluate_recommender(cm, te_s, all_items, k=k)
        seed_results.append({
            "seed": seed,
            "pop_hr": pm_res[f"hit_rate@{k}"],
            "cf_hr": cm_res[f"hit_rate@{k}"],
            "pop_ndcg": pm_res[f"ndcg@{k}"],
            "cf_ndcg": cm_res[f"ndcg@{k}"],
        })
    seed_df = pd.DataFrame(seed_results)

    comparison_df = pd.DataFrame([
        {
            "Model": "Popularity-Based Baseline",
            f"Hit Rate@{k}": pop_metrics[f"hit_rate@{k}"],
            f"Precision@{k}": pop_metrics[f"precision@{k}"],
            f"Recall@{k}": pop_metrics[f"recall@{k}"],
            f"NDCG@{k}": pop_metrics[f"ndcg@{k}"],
            "Hits": f"{pop_metrics['hits_count']}/{pop_metrics['n_evaluated_users']}",
            f"Coverage@{k} (%)": pop_metrics[f"catalog_coverage@{k}_pct"],
            "Fallback (%)": 0.0,
            "Evaluated Users": pop_metrics["n_evaluated_users"],
        },
        {
            "Model": "User-User Collaborative Filtering",
            f"Hit Rate@{k}": cf_metrics[f"hit_rate@{k}"],
            f"Precision@{k}": cf_metrics[f"precision@{k}"],
            f"Recall@{k}": cf_metrics[f"recall@{k}"],
            f"NDCG@{k}": cf_metrics[f"ndcg@{k}"],
            "Hits": f"{cf_metrics['hits_count']}/{cf_metrics['n_evaluated_users']}",
            f"Coverage@{k} (%)": cf_metrics[f"catalog_coverage@{k}_pct"],
            "Fallback (%)": cf_metrics["fallback_share_pct"],
            "Evaluated Users": cf_metrics["n_evaluated_users"],
        },
    ])

    robustness = {
        "n_seeds": 5,
        "pop_hr_mean": round(float(seed_df["pop_hr"].mean()), 4),
        "pop_hr_std": round(float(seed_df["pop_hr"].std(ddof=1)), 4),
        "cf_hr_mean": round(float(seed_df["cf_hr"].mean()), 4),
        "cf_hr_std": round(float(seed_df["cf_hr"].std(ddof=1)), 4),
        "pop_ndcg_mean": round(float(seed_df["pop_ndcg"].mean()), 4),
        "cf_ndcg_mean": round(float(seed_df["cf_ndcg"].mean()), 4),
        "expected_random_hit_rate@5": round(float(expected_random_hr), 4),
        "per_seed": seed_results,
    }

    payload = {
        "split_info": split_info,
        "popularity_metrics": pop_metrics,
        "cf_metrics": cf_metrics,
        "comparison_table": comparison_df.to_dict(orient="records"),
        "robustness_5seed": robustness,
        "limitations": [
            "Extreme sparsity (~97.82% empty matrix cells): 342 of 459 active users have only 1 interaction and cannot be evaluated in a holdout split.",
            "Small evaluation cohort: only 117 users have >=2 distinct content interactions, so a single hit shifts Hit Rate@5 by ~0.85 percentage points.",
            "Constructed item IDs: raw aiml_content_engagement.csv lacks an explicit content_id column, so items are defined as (subject | content_type) = 60 catalog items.",
            "Weak collaborative signal on synthetic uniform-like interactions: many users share at most 1 item with neighbors, making similarity ties sensitive and random baseline HR@5 ~ 8.47%.",
            "Popularity baseline achieves low catalog coverage because it recommends the same top items to nearly all users, whereas CF increases personalization and item diversity.",
        ],
    }

    if save_outputs:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)

        comparison_df.to_csv(REPORTS_DIR / "recommendation_comparison.csv", index=False)
        pop_per_user.to_csv(REPORTS_DIR / "eval_popularity_per_user.csv", index=False)
        cf_per_user.to_csv(REPORTS_DIR / "eval_cf_per_user.csv", index=False)
        with (REPORTS_DIR / "recommendation_evaluation.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        _plot_recommender_comparison(pop_metrics, cf_metrics, expected_random_hr, robustness, k=k)

    return {
        **payload,
        "comparison_df": comparison_df,
        "pop_per_user_df": pop_per_user,
        "cf_per_user_df": cf_per_user,
        "train_df": train_df,
        "test_df": test_df,
        "pop_model": pop_model,
        "cf_model": cf_model,
    }


def _plot_recommender_comparison(
    pop_metrics: dict[str, Any],
    cf_metrics: dict[str, Any],
    expected_random_hr: float,
    robustness: dict[str, Any],
    k: int = 5,
) -> Path:
    """Create and save recommender model comparison visualization."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    metric_keys = [f"hit_rate@{k}", f"precision@{k}", f"recall@{k}", f"ndcg@{k}"]
    metric_labels = [f"Hit Rate@{k}", f"Precision@{k}", f"Recall@{k}", f"NDCG@{k}"]
    pop_vals = [pop_metrics[m] for m in metric_keys]
    cf_vals = [cf_metrics[m] for m in metric_keys]

    x = np.arange(len(metric_labels))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, pop_vals, w, label="Popularity Baseline", color="#3b82f6")
    b2 = axes[0].bar(x + w / 2, cf_vals, w, label="User-User CF", color="#10b981")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.002, f"{h:.3f}",
                         ha="center", va="bottom", fontsize=7.5)
    axes[0].axhline(expected_random_hr, color="#ef4444", linestyle="--", linewidth=1,
                    label=f"Random HR@{k} ≈ {expected_random_hr:.3f}")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_labels)
    axes[0].set_ylim(0, max(max(pop_vals), max(cf_vals), expected_random_hr) * 1.45 + 0.02)
    axes[0].set_title(f"Ranking Metrics (Chronological Split, n={pop_metrics['n_evaluated_users']})")
    axes[0].legend(fontsize=8)

    # Catalog coverage & diversity
    models = ["Popularity\nBaseline", "User-User\nCF"]
    cov = [pop_metrics[f"catalog_coverage@{k}_pct"], cf_metrics[f"catalog_coverage@{k}_pct"]]
    bars_c = axes[1].bar(models, cov, color=["#3b82f6", "#10b981"], width=0.55)
    for bar, val in zip(bars_c, cov):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%",
                     ha="center", fontweight="bold")
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("Catalog Coverage (%)")
    axes[1].set_title(f"Catalog Coverage@{k} (% of 60 Items)")

    # 5-seed random holdout robustness
    seeds = [str(r["seed"]) for r in robustness["per_seed"]]
    p_s = [r["pop_hr"] for r in robustness["per_seed"]]
    c_s = [r["cf_hr"] for r in robustness["per_seed"]]
    xs = np.arange(len(seeds))
    axes[2].plot(xs, p_s, marker="o", label=f"Popularity (μ={robustness['pop_hr_mean']:.3f})", color="#3b82f6", linewidth=2)
    axes[2].plot(xs, c_s, marker="s", label=f"User-User CF (μ={robustness['cf_hr_mean']:.3f})", color="#10b981", linewidth=2)
    axes[2].axhline(expected_random_hr, color="#ef4444", linestyle="--", linewidth=1, label="Random expectation")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels([f"Seed {s}" for s in seeds])
    axes[2].set_ylabel(f"Hit Rate@{k}")
    axes[2].set_ylim(0, max(max(p_s), max(c_s), expected_random_hr) * 1.45 + 0.02)
    axes[2].set_title(f"Robustness Across 5 Random Holdout Seeds")
    axes[2].legend(fontsize=8)

    fig.suptitle("Recommendation System Evaluation: Popularity vs User-User CF", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = VISUALIZATIONS_DIR / "09_recommender_model_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Course-Level (Real `subject` Field = 10 Courses) Next-Course Evaluation
# ---------------------------------------------------------------------------

def aggregate_course_interactions(ce_df: pd.DataFrame, completed_only: bool = False) -> pd.DataFrame:
    """Aggregate real engagement events to learner-course (`student_id`, `subject`).

    Never invents course IDs or synthetic interactions. When a learner has
    multiple content engagements in the same course (`subject`), engagement_score
    is averaged, time_spent_mins summed, completed flagged via max, and latest
    interaction date retained.
    """
    src = ce_df.loc[ce_df["completed"] == 1].copy() if completed_only else ce_df.copy()
    agg = (
        src.groupby(["student_id", "subject"], as_index=False)
        .agg(
            engagement_score=("engagement_score", "mean"),
            time_spent_mins=("time_spent_mins", "sum"),
            completed=("completed", "max"),
            replayed=("replayed", "max"),
            liked=("liked", "max"),
            notes_taken=("notes_taken", "max"),
            difficulty_rating=("difficulty_rating", "mean"),
            date=("date", "max"),
            event_count=("engagement_id", "count"),
        )
    )
    return agg.sort_values(["student_id", "date", "subject"]).reset_index(drop=True)


def build_learner_course_matrix(
    ce_df: pd.DataFrame,
    completed_only: bool = False,
    value_col: str = "engagement_score",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct the real learner-course interaction matrix and sparsity stats."""
    agg = aggregate_course_interactions(ce_df, completed_only=completed_only)
    matrix = agg.pivot_table(
        index="student_id",
        columns="subject",
        values=value_col,
        aggfunc="mean",
        fill_value=0.0,
    ).sort_index(axis=0).sort_index(axis=1)

    n_learners, n_courses = matrix.shape
    possible = n_learners * n_courses
    observed = int((matrix.values > 0).sum())
    sparsity = 1.0 - (observed / possible) if possible > 0 else 0.0

    # Collaborative filtering feasibility: neighbor overlap counts
    mat_bin = (matrix.values > 0).astype(int)
    overlap = mat_bin @ mat_bin.T
    np.fill_diagonal(overlap, 0)
    learners_with_1_shared = int((overlap.max(axis=1) >= 1).sum()) if n_learners > 0 else 0
    learners_with_2_shared = int((overlap.max(axis=1) >= 2).sum()) if n_learners > 0 else 0

    learner_counts = (matrix > 0).sum(axis=1)
    course_counts = (matrix > 0).sum(axis=0)

    stats = {
        "granularity": "course_completed_only" if completed_only else "course_all_interactions",
        "course_identifier_field": "subject",
        "n_learners": int(n_learners),
        "n_courses": int(n_courses),
        "possible_interactions": int(possible),
        "observed_interactions": observed,
        "empty_cells": int(possible - observed),
        "sparsity_ratio": round(float(sparsity), 6),
        "sparsity_pct": round(float(sparsity * 100), 2),
        "density_pct": round(float((1.0 - sparsity) * 100), 2),
        "avg_courses_per_learner": round(float(learner_counts.mean()), 3) if n_learners else 0.0,
        "max_courses_per_learner": int(learner_counts.max()) if n_learners else 0,
        "avg_learners_per_course": round(float(course_counts.mean()), 3) if n_courses else 0.0,
        "eligible_learners_ge2_courses": int((learner_counts >= 2).sum()),
        "single_course_learners": int((learner_counts == 1).sum()),
        "cf_learners_with_ge1_shared_course": learners_with_1_shared,
        "cf_learners_with_ge2_shared_courses": learners_with_2_shared,
        "course_distribution": {str(k): int(v) for k, v in course_counts.sort_values(ascending=False).items()},
        "learner_course_count_distribution": {
            str(int(k)): int(v) for k, v in learner_counts.value_counts().sort_index().items()
        },
    }
    return matrix, stats


def per_user_course_split(
    ce_df: pd.DataFrame,
    completed_only: bool = False,
    min_courses: int = 2,
    test_strategy: str = "latest",
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Chronological or seeded random per-learner split at the course (`subject`) level."""
    if test_strategy not in {"latest", "random"}:
        raise ValueError("test_strategy must be 'latest' or 'random'")

    agg = aggregate_course_interactions(ce_df, completed_only=completed_only)
    counts = agg.groupby("student_id")["subject"].nunique()
    eligible = sorted(counts[counts >= min_courses].index.tolist())

    rng = np.random.default_rng(random_state)
    test_indices: list[int] = []
    for uid in eligible:
        idxs = agg.index[agg["student_id"] == uid].tolist()
        if test_strategy == "latest":
            test_indices.append(idxs[-1])
        else:
            test_indices.append(int(rng.choice(idxs)))

    test_mask = agg.index.isin(test_indices)
    test_df = agg.loc[test_mask].copy().reset_index(drop=True)
    train_df = agg.loc[~test_mask].copy().reset_index(drop=True)

    train_pairs = set(zip(train_df["student_id"], train_df["subject"]))
    test_pairs = set(zip(test_df["student_id"], test_df["subject"]))
    assert len(train_pairs & test_pairs) == 0, "COURSE-LEVEL DATA LEAKAGE DETECTED!"

    info = {
        "completed_only": completed_only,
        "test_strategy": test_strategy,
        "random_state": int(random_state),
        "n_train_interactions": int(len(train_df)),
        "n_test_interactions": int(len(test_df)),
        "n_evaluated_learners": int(len(eligible)),
        "n_single_course_learners_train_only": int(agg["student_id"].nunique() - len(eligible)),
        "train_test_pair_overlap": 0,
    }
    return train_df, test_df, info


def run_course_level_evaluation(
    ce_df: pd.DataFrame,
    k: int = 5,
    test_strategy: str = "latest",
    random_state: int = 42,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run complete next-course recommendation evaluation on real `subject` courses.

    Evaluates Popularity Baseline, User-Based CF, and Item-Based CF on identical
    comparable learners under BOTH:
    - All learner-course interactions (n = 110 learners, sparsity = 87.19%)
    - Completed-only learner-course interactions (n = 55 learners, sparsity = 88.29%)
    And saves explicit Hit Rate@5, NDCG@5, matrix analysis, comparison CSVs,
    and publication visualizations.
    """
    all_mat, all_stats = build_learner_course_matrix(ce_df, completed_only=False)
    comp_mat, comp_stats = build_learner_course_matrix(ce_df, completed_only=True)
    _, unit_stats = build_learner_course_matrix_content_unit_summary(ce_df)

    # Course popularity & completion table
    course_summary = (
        ce_df.groupby("subject", as_index=False)
        .agg(
            total_events=("engagement_id", "count"),
            unique_learners=("student_id", "nunique"),
            completed_events=("completed", "sum"),
            completion_rate_pct=("completed", lambda s: round(float(s.mean() * 100), 2)),
            avg_engagement_score=("engagement_score", lambda s: round(float(s.mean()), 4)),
            avg_time_spent_mins=("time_spent_mins", lambda s: round(float(s.mean()), 2)),
            like_rate_pct=("liked", lambda s: round(float(s.mean() * 100), 2)),
        )
        .sort_values(["unique_learners", "avg_engagement_score"], ascending=[False, False])
        .reset_index(drop=True)
    )

    def _eval_cohort(completed_only: bool, label: str) -> dict[str, Any]:
        tr, te, split = per_user_course_split(
            ce_df, completed_only=completed_only, min_courses=2,
            test_strategy=test_strategy, random_state=random_state,
        )
        all_courses = set(tr["subject"]).union(set(te["subject"]))
        pop = PopularityRecommender(score_mode="count", item_col="subject").fit(tr)
        u_cf = UserUserCFRecommender(
            min_interactions=1, top_n_neighbors=None, min_similarity=0.0,
            score_mode="weighted_sum", item_col="subject",
        ).fit(tr)
        i_cf = ItemItemCFRecommender(
            min_interactions=1, min_similarity=0.0, item_col="subject",
        ).fit(tr)

        pop_m, pop_df = evaluate_recommender(pop, te, all_courses, k=k, item_col="subject")
        ucf_m, ucf_df = evaluate_recommender(u_cf, te, all_courses, k=k, item_col="subject")
        icf_m, icf_df = evaluate_recommender(i_cf, te, all_courses, k=k, item_col="subject")

        avg_tr = (
            tr.loc[tr["student_id"].isin(te["student_id"])]
            .groupby("student_id")["subject"]
            .nunique()
            .mean()
        )
        random_hr = min(k / max(len(all_courses) - avg_tr, 1.0), 1.0)
        random_ndcg = float(np.mean([1.0 / math.log2(r + 2) for r in range(k)]) * random_hr)

        rows = []
        for mname, res in [
            ("Popularity Baseline", pop_m),
            ("User-Based CF (Cosine)", ucf_m),
            ("Item-Based CF (Cosine)", icf_m),
        ]:
            rows.append({
                "Cohort": label,
                "Model": mname,
                f"Hit Rate@{k}": res[f"hit_rate@{k}"],
                f"NDCG@{k}": res[f"ndcg@{k}"],
                f"Precision@{k}": res[f"precision@{k}"],
                f"Recall@{k}": res[f"recall@{k}"],
                "Hits": f"{res['hits_count']}/{res['n_evaluated_users']}",
                f"Coverage@{k} (%)": res[f"catalog_coverage@{k}_pct"],
                "CF Share (%)": res["cf_recommendation_share_pct"],
                "Fallback (%)": res["fallback_share_pct"],
                "Random HR@5": round(float(random_hr), 4),
                "Evaluated Learners": res["n_evaluated_users"],
            })
        return {
            "cohort_label": label,
            "split_info": split,
            "random_expected_hit_rate@5": round(float(random_hr), 4),
            "random_expected_ndcg@5": round(float(random_ndcg), 4),
            "models": {"popularity": pop_m, "user_cf": ucf_m, "item_cf": icf_m},
            "rows": rows,
            "per_user": {"popularity": pop_df, "user_cf": ucf_df, "item_cf": icf_df},
        }

    all_cohort = _eval_cohort(False, "All Course Interactions (subject)")
    comp_cohort = _eval_cohort(True, "Completed Courses Only (completed==1)")

    comparison_df = pd.DataFrame(all_cohort["rows"] + comp_cohort["rows"])

    # Also build dedicated Hit Rate@5 and NDCG@5 summary tables (including content-unit level if saved)
    hr_rows = []
    ndcg_rows = []
    for r in all_cohort["rows"] + comp_cohort["rows"]:
        hr_rows.append({
            "Granularity / Cohort": r["Cohort"],
            "Model": r["Model"],
            "Evaluated Users": r["Evaluated Learners"],
            "Hits": r["Hits"],
            f"Hit Rate@{k}": r[f"Hit Rate@{k}"],
            "Random Baseline HR@5": r["Random HR@5"],
            "Delta vs Random": round(float(r[f"Hit Rate@{k}"] - r["Random HR@5"]), 4),
        })
        ndcg_rows.append({
            "Granularity / Cohort": r["Cohort"],
            "Model": r["Model"],
            "Evaluated Users": r["Evaluated Learners"],
            f"NDCG@{k}": r[f"NDCG@{k}"],
            f"Precision@{k}": r[f"Precision@{k}"],
            f"Recall@{k}": r[f"Recall@{k}"],
            f"Coverage@{k} (%)": r[f"Coverage@{k} (%)"],
        })

    # Include content-unit level (60 items) from run_recommendation_evaluation if available
    rec_json_path = REPORTS_DIR / "recommendation_evaluation.json"
    if rec_json_path.exists():
        with rec_json_path.open("r", encoding="utf-8") as fh:
            unit_eval = json.load(fh)
        rand_u = unit_eval["robustness_5seed"]["expected_random_hit_rate@5"]
        for mlabel, mdict in [
            ("Popularity Baseline", unit_eval["popularity_metrics"]),
            ("User-Based CF (Cosine)", unit_eval["cf_metrics"]),
        ]:
            hr_rows.append({
                "Granularity / Cohort": "Content Unit (subject | content_type, 60 items)",
                "Model": mlabel,
                "Evaluated Users": mdict["n_evaluated_users"],
                "Hits": f"{mdict['hits_count']}/{mdict['n_evaluated_users']}",
                f"Hit Rate@{k}": mdict[f"hit_rate@{k}"],
                "Random Baseline HR@5": rand_u,
                "Delta vs Random": round(float(mdict[f"hit_rate@{k}"] - rand_u), 4),
            })
            ndcg_rows.append({
                "Granularity / Cohort": "Content Unit (subject | content_type, 60 items)",
                "Model": mlabel,
                "Evaluated Users": mdict["n_evaluated_users"],
                f"NDCG@{k}": mdict[f"ndcg@{k}"],
                f"Precision@{k}": mdict[f"precision@{k}"],
                f"Recall@{k}": mdict[f"recall@{k}"],
                f"Coverage@{k} (%)": mdict[f"catalog_coverage@{k}_pct"],
            })

    hit_rate_df = pd.DataFrame(hr_rows)
    ndcg_df = pd.DataFrame(ndcg_rows)

    cf_feasibility = {
        "course_level_feasible": True,
        "reason": (
            "At the course (`subject`) level, 459/459 (100%) active learners share at least 1 course "
            "with another learner, and 106/459 (23.1%) share at least 2 courses. Both User-Based CF "
            "and Item-Based CF can be fitted on real interactions without fabrication, though sparsity "
            "(87.19%) and the small 10-course catalog limit personalization gains over popularity."
        ),
        "content_unit_note": (
            "At the finer (subject | content_type) level (60 items), sparsity rises to 97.82% and "
            "User-Based CF must fall back to popularity for ~80.5% of recommendation slots."
        ),
    }

    matrix_analysis = {
        "course_all_interactions": all_stats,
        "course_completed_only": comp_stats,
        "content_unit_60_items": unit_stats,
        "cf_feasibility": cf_feasibility,
        "field_mapping_explanation": {
            "learner_id": "student_id (present in both CSVs; all 459 engaged learners exist in aiml_student_performance.csv)",
            "course_id": "No literal course_id column exists; the real course-level field is `subject` (10 courses). Do NOT invent synthetic course IDs.",
            "content_unit_id": "Composite `subject | content_type` (10 × 6 = 60 real content units) for finer-grained recommendations.",
            "completion_signal": "`completed` (0/1) in aiml_content_engagement.csv (411/600 = 68.5% completed); `lessons_completed`, `total_lessons`, `completion_pct` in aiml_student_performance.csv.",
            "implicit_rating_and_engagement_signals": "`engagement_score` (0.10–1.00), `time_spent_mins`, `replayed`, `paused_count`, `liked`, `notes_taken`, `difficulty_rating`.",
            "unused_for_cf_note": "`aiml_edtech_tests.json` contains 50 student at-risk classification test cases only (no course/item IDs).",
        },
    }

    payload = {
        "matrix_analysis": matrix_analysis,
        "all_interactions_cohort": {k_: v_ for k_, v_ in all_cohort.items() if k_ != "per_user"},
        "completed_only_cohort": {k_: v_ for k_, v_ in comp_cohort.items() if k_ != "per_user"},
        "limitations": [
            "No literal `course_id` column exists in the official CSVs; `subject` (10 real courses) is used without inventing fake IDs.",
            "Small 10-course catalog inflates random Hit Rate@5 to ~0.56 (recommending 5 out of ~8.9 unseen courses), so Hit Rate@5 must always be interpreted relative to the random baseline.",
            "High sparsity (87.19% at course level, 88.29% completed-only, 97.82% at 60 content-unit level) limits collaborative filtering signal.",
            "Only 110 learners have >=2 distinct courses (and only 55 have >=2 completed courses), so each single hit shifts HR@5 by 0.91% (or 1.82% for completed-only).",
            "Engagement events appear approximately uniformly distributed across subjects and engagement scores, limiting lift above random expectation.",
        ],
    }

    if save_outputs:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)

        course_summary.to_csv(REPORTS_DIR / "course_popularity_and_completion.csv", index=False)
        all_mat.head(50).to_csv(REPORTS_DIR / "learner_course_matrix_sample.csv")
        comparison_df.to_csv(REPORTS_DIR / "course_recommendation_comparison.csv", index=False)
        hit_rate_df.to_csv(REPORTS_DIR / "hit_rate_at_5_results.csv", index=False)
        ndcg_df.to_csv(REPORTS_DIR / "ndcg_at_5_results.csv", index=False)

        with (REPORTS_DIR / "interaction_matrix_analysis.json").open("w", encoding="utf-8") as fh:
            json.dump(matrix_analysis, fh, indent=2)
        with (REPORTS_DIR / "course_recommendation_evaluation.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        _plot_course_matrix_and_completion(all_mat, all_stats, course_summary)
        _plot_course_recommender_comparison(all_cohort, comp_cohort, k=k)

    return {
        **payload,
        "course_summary_df": course_summary,
        "comparison_df": comparison_df,
        "hit_rate_df": hit_rate_df,
        "ndcg_df": ndcg_df,
        "learner_course_matrix": all_mat,
        "completed_course_matrix": comp_mat,
    }


def build_learner_course_matrix_content_unit_summary(ce_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Lightweight helper summarizing the 459×60 content-unit matrix."""
    agg = aggregate_interactions(ce_df)
    mat = agg.pivot_table(index="student_id", columns="content_item", values="engagement_score", aggfunc="mean", fill_value=0.0)
    n_u, n_i = mat.shape
    obs = int((mat.values > 0).sum())
    poss = n_u * n_i
    return mat, {
        "granularity": "content_unit_subject_x_type",
        "n_learners": int(n_u),
        "n_items": int(n_i),
        "possible_interactions": int(poss),
        "observed_interactions": obs,
        "sparsity_pct": round(float((1.0 - obs / poss) * 100), 2),
        "density_pct": round(float((obs / poss) * 100), 2),
    }


def _plot_course_matrix_and_completion(
    all_mat: pd.DataFrame,
    all_stats: dict[str, Any],
    course_summary: pd.DataFrame,
) -> Path:
    """Visualize the 459×10 learner-course matrix sparsity & course completion."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # 1. Binary spy plot of top 50 active learners × 10 real courses
    top_learners = (all_mat > 0).sum(axis=1).sort_values(ascending=False).head(50).index
    sub = all_mat.loc[top_learners]
    axes[0].imshow(sub.values, aspect="auto", cmap="YlGnBu", interpolation="nearest")
    axes[0].set_xticks(range(len(sub.columns)))
    axes[0].set_xticklabels(sub.columns, rotation=40, ha="right", fontsize=7.5)
    axes[0].set_ylabel("Top 50 Active Learners")
    axes[0].set_title(f"Learner × Course Matrix ({all_stats['sparsity_pct']:.2f}% Sparse)")

    # 2. Course popularity & completion rate
    cs = course_summary.sort_values("unique_learners", ascending=True)
    y = np.arange(len(cs))
    axes[1].barh(y, cs["unique_learners"], color="#2563eb", alpha=0.85, label="Unique Learners")
    axes[1].barh(y, cs["completed_events"].clip(upper=cs["unique_learners"]), color="#10b981", alpha=0.85, label="Completed Count")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(cs["subject"], fontsize=8.5)
    for i, (u, cr) in enumerate(zip(cs["unique_learners"], cs["completion_rate_pct"])):
        axes[1].text(u + 0.8, i, f"{u} ({cr:.0f}% comp.)", va="center", fontsize=7.5)
    axes[1].set_xlim(0, cs["unique_learners"].max() * 1.4)
    axes[1].set_title("Course Popularity & Completion Rate")
    axes[1].set_xlabel("Learners / Completions")
    axes[1].legend(fontsize=7.5, loc="lower right")

    # 3. Observed vs Empty cells breakdown
    obs = all_stats["observed_interactions"]
    emp = all_stats["empty_cells"]
    tot = all_stats["possible_interactions"]
    bars = axes[2].bar(["Observed\nInteractions", "Empty\nCells"], [obs, emp], color=["#10b981", "#cbd5e1"])
    for bar, val, pct in zip(bars, [obs, emp], [all_stats["density_pct"], all_stats["sparsity_pct"]]):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + tot * 0.02, f"{val:,}\n({pct:.2f}%)",
                     ha="center", fontweight="bold", fontsize=9)
    axes[2].set_ylim(0, tot * 1.15)
    axes[2].set_title(f"Course Matrix Density ({all_stats['n_learners']}×{all_stats['n_courses']}={tot:,})")
    axes[2].set_ylabel("Cells")

    fig.suptitle("Next-Course Discovery: Real Learner–Course Interaction Matrix (10 Subjects)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = VISUALIZATIONS_DIR / "12_course_level_matrix_and_completion.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_course_recommender_comparison(
    all_cohort: dict[str, Any],
    comp_cohort: dict[str, Any],
    k: int = 5,
) -> Path:
    """Compare Popularity, User-Based CF, and Item-Based CF on HR@5 and NDCG@5."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    cohorts = [
        (all_cohort, axes[0], f"All Course Interactions (n={all_cohort['split_info']['n_evaluated_learners']})"),
        (comp_cohort, axes[1], f"Completed Courses Only (n={comp_cohort['split_info']['n_evaluated_learners']})"),
    ]
    model_labels = ["Popularity\nBaseline", "User-Based\nCF", "Item-Based\nCF"]
    keys = ["popularity", "user_cf", "item_cf"]
    w = 0.34
    x = np.arange(len(model_labels))

    for cohort, ax, title in cohorts:
        hr_vals = [cohort["models"][mk][f"hit_rate@{k}"] for mk in keys]
        ndcg_vals = [cohort["models"][mk][f"ndcg@{k}"] for mk in keys]
        b1 = ax.bar(x - w / 2, hr_vals, w, label=f"Hit Rate@{k}", color="#2563eb")
        b2 = ax.bar(x + w / 2, ndcg_vals, w, label=f"NDCG@{k}", color="#10b981")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8)
        ax.axhline(
            cohort["random_expected_hit_rate@5"], color="#ef4444", linestyle="--", linewidth=1.2,
            label=f"Random HR@{k} ≈ {cohort['random_expected_hit_rate@5']:.3f}",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(model_labels)
        ax.set_ylim(0, 0.92)
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Next-Course Recommendation Evaluation: Popularity vs User-CF vs Item-CF (10 Courses)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = VISUALIZATIONS_DIR / "13_course_recommender_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
