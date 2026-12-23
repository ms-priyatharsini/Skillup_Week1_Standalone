"""Automated verification tests for SkillUp Week 1 Standalone project."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    aggregate_interactions,
    build_interaction_matrix,
    clean_content_engagement,
    clean_student_performance,
    load_content_engagement,
    load_json_tests,
    load_student_performance,
)
from src.evaluation import compute_ranking_metrics_for_user, per_user_train_test_split
from src.recommendation import PopularityRecommender, UserUserCFRecommender
from src.risk_prediction import BEST_MODEL_PATH, evaluate_json_tests, load_risk_model, predict_student_risk


def test_official_dataset_dimensions() -> None:
    sp = load_student_performance()
    ce = load_content_engagement()
    jt = load_json_tests()
    assert sp.shape == (1000, 16)
    assert ce.shape == (600, 13)
    assert len(jt) == 50


def test_interaction_matrix_and_sparsity() -> None:
    ce_clean, report = clean_content_engagement(load_content_engagement())
    agg = aggregate_interactions(ce_clean)
    mat, stats = build_interaction_matrix(agg)
    assert report["unique_content_items"] == 60
    assert mat.shape == (459, 60)
    assert stats["non_zero_interactions"] == 599
    assert stats["eligible_users_ge2"] == 117
    assert 97.0 < stats["sparsity_pct"] < 99.0


def test_per_user_split_zero_leakage() -> None:
    ce_clean, _ = clean_content_engagement(load_content_engagement())
    train_df, test_df, info = per_user_train_test_split(ce_clean, min_interactions=2, test_strategy="latest")
    assert info["train_test_pair_overlap"] == 0
    assert info["n_evaluated_users"] == 117
    train_pairs = set(zip(train_df["student_id"], train_df["content_item"]))
    test_pairs = set(zip(test_df["student_id"], test_df["content_item"]))
    assert len(train_pairs & test_pairs) == 0


def test_recommenders_exclude_seen_and_fallback() -> None:
    ce_clean, _ = clean_content_engagement(load_content_engagement())
    train_df, test_df, _ = per_user_train_test_split(ce_clean, min_interactions=2, test_strategy="latest")
    sample_user = test_df["student_id"].iloc[0]
    seen_items = set(train_df.loc[train_df["student_id"] == sample_user, "content_item"])

    pop = PopularityRecommender().fit(train_df)
    pop_recs = pop.recommend(sample_user, k=5, exclude_seen=True)
    assert len(pop_recs) == 5
    assert seen_items.isdisjoint({r["content_item"] for r in pop_recs})

    cf = UserUserCFRecommender().fit(train_df)
    cf_recs = cf.recommend(sample_user, k=5, exclude_seen=True)
    assert len(cf_recs) == 5
    assert seen_items.isdisjoint({r["content_item"] for r in cf_recs})

    # Cold-start user must still receive 5 valid recommendations via fallback
    cold_recs = cf.recommend("STU-COLD-99999", k=5, exclude_seen=True)
    assert len(cold_recs) == 5
    assert all(r["source"] == "popularity_fallback" for r in cold_recs)


def test_ranking_metrics_formula() -> None:
    m_hit1 = compute_ranking_metrics_for_user(["A", "B", "C", "D", "E"], {"A"}, k=5)
    assert m_hit1["hit_rate"] == 1.0
    assert m_hit1["precision"] == 0.2
    assert m_hit1["recall"] == 1.0
    assert m_hit1["ndcg"] == 1.0

    m_miss = compute_ranking_metrics_for_user(["A", "B", "C", "D", "E"], {"Z"}, k=5)
    assert m_miss["hit_rate"] == 0.0
    assert m_miss["ndcg"] == 0.0


def test_saved_risk_model_and_json_tests() -> None:
    assert BEST_MODEL_PATH.exists(), "Saved risk model missing; run run_pipeline.py first."
    bundle = load_risk_model()
    pred = predict_student_risk(
        {
            "grade": "Grade 8",
            "subject": "Physics",
            "pre_test_score": 28,
            "post_test_score": 35,
            "score_improvement": 7,
            "lessons_completed": 10,
            "total_lessons": 40,
            "completion_pct": 25.0,
            "avg_time_per_lesson_mins": 30.0,
            "quiz_attempts": 5,
            "best_quiz_score": 52,
            "streak_days": 2,
            "platform_sessions": 15,
            "device": "Mobile",
        },
        model_bundle=bundle,
    )
    assert pred["prediction"] in (0, 1)
    assert 0.0 <= pred["probability_at_risk"] <= 1.0

    je = evaluate_json_tests(model_bundle=bundle, save_outputs=False)
    assert je["full_model_summary"]["n_tests"] == 50
    assert len(je["results_df"]) == 50
