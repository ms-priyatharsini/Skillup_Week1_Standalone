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
from src.evaluation import (
    build_learner_course_matrix,
    compute_ranking_metrics_for_user,
    per_user_course_split,
    per_user_train_test_split,
)
from src.recommendation import ItemItemCFRecommender, PopularityRecommender, UserUserCFRecommender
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


def test_course_level_matrix_and_sparsity() -> None:
    ce_clean, _ = clean_content_engagement(load_content_engagement())
    mat_all, stats_all = build_learner_course_matrix(ce_clean, completed_only=False)
    mat_comp, stats_comp = build_learner_course_matrix(ce_clean, completed_only=True)

    assert mat_all.shape == (459, 10)
    assert stats_all["possible_interactions"] == 4590
    assert stats_all["observed_interactions"] == 588
    assert stats_all["eligible_learners_ge2_courses"] == 110
    assert 87.0 < stats_all["sparsity_pct"] < 87.5

    assert mat_comp.shape == (346, 10)
    assert stats_comp["observed_interactions"] == 405
    assert stats_comp["eligible_learners_ge2_courses"] == 55


def test_hit_rate_and_ndcg_at_5_exact_values() -> None:
    import math

    # Hit at rank 1
    m1 = compute_ranking_metrics_for_user(["C1", "C2", "C3", "C4", "C5"], {"C1"}, k=5)
    assert m1["hit_rate"] == 1.0
    assert math.isclose(m1["ndcg"], 1.0, rel_tol=1e-9)

    # Hit at rank 3 -> DCG = 1/log2(4) = 0.5, IDCG = 1.0
    m3 = compute_ranking_metrics_for_user(["C1", "C2", "C3", "C4", "C5"], {"C3"}, k=5)
    assert m3["hit_rate"] == 1.0
    assert math.isclose(m3["ndcg"], 0.5, rel_tol=1e-9)

    # Hit at rank 5 -> DCG = 1/log2(6)
    m5 = compute_ranking_metrics_for_user(["C1", "C2", "C3", "C4", "C5"], {"C5"}, k=5)
    assert m5["hit_rate"] == 1.0
    assert math.isclose(m5["ndcg"], 1.0 / math.log2(6), rel_tol=1e-9)

    # Outside Top-5 -> 0
    m6 = compute_ranking_metrics_for_user(["C1", "C2", "C3", "C4", "C5", "C6"], {"C6"}, k=5)
    assert m6["hit_rate"] == 0.0
    assert m6["ndcg"] == 0.0


def test_completed_courses_excluded_and_top5_all_models() -> None:
    ce_clean, _ = clean_content_engagement(load_content_engagement())
    tr, te, info = per_user_course_split(ce_clean, completed_only=False, min_courses=2, test_strategy="latest")
    assert info["train_test_pair_overlap"] == 0
    assert info["n_evaluated_learners"] == 110

    pop = PopularityRecommender(item_col="subject").fit(tr)
    u_cf = UserUserCFRecommender(item_col="subject").fit(tr)
    i_cf = ItemItemCFRecommender(item_col="subject").fit(tr)

    # Pick learners who actually completed at least one course in training
    completed_learners = sorted(tr.loc[tr["completed"] == 1, "student_id"].unique().tolist())
    assert len(completed_learners) > 0

    for uid in completed_learners[:15]:
        completed_courses = set(tr.loc[(tr["student_id"] == uid) & (tr["completed"] == 1), "subject"])
        for model in (pop, u_cf, i_cf):
            recs = model.recommend(uid, k=5, exclude_seen=False, exclude_completed=True)
            assert len(recs) == 5
            rec_names = {r["content_item"] for r in recs}
            assert len(rec_names) == 5, "Top-5 recommendations must be unique"
            assert completed_courses.isdisjoint(rec_names), f"Completed course leaked for {uid}!"

    # Cold-start fallback for Item-Based CF
    cold_recs = i_cf.recommend("STU-COLD-99999", k=5, exclude_seen=True, exclude_completed=True)
    assert len(cold_recs) == 5
    assert all(r["source"] == "popularity_fallback" for r in cold_recs)


def test_saved_course_evaluation_outputs_exist() -> None:
    reports_dir = PROJECT_ROOT / "reports"
    for fname in [
        "interaction_matrix_analysis.json",
        "course_popularity_and_completion.csv",
        "learner_course_matrix_sample.csv",
        "hit_rate_at_5_results.csv",
        "ndcg_at_5_results.csv",
        "course_recommendation_comparison.csv",
        "course_recommendation_evaluation.json",
    ]:
        assert (reports_dir / fname).exists(), f"Missing expected report output: {fname}"
