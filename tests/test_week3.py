"""Unit tests for SkillUp Week 3 Hybrid Recommendation System."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from week3.collaborative_filtering import (
    ItemItemCF,
    PopularityBaseline,
    UserUserCF,
    build_interaction_table,
)
from week3.content_based import ContentBasedRecommender
from week3.evaluation import (
    DATA_DIR,
    REPORTS_DIR,
    VIZ_DIR,
    chronological_per_user_split,
    compute_metrics_at_k,
    global_chronological_split,
)
from week3.hybrid_recommendation import HybridRecommender


@pytest.fixture(scope="module")
def week3_data():
    ce_df = pd.read_csv(DATA_DIR / "aiml_content_engagement.csv")
    sp_df = pd.read_csv(DATA_DIR / "aiml_student_performance.csv")
    agg_df = build_interaction_table(ce_df, use_composite_signal=True)
    tr_u, te_u, split_u = chronological_per_user_split(agg_df, min_items=2)
    return ce_df, sp_df, agg_df, tr_u, te_u, split_u


def test_real_data_constraints_no_fake_ids(week3_data) -> None:
    ce_df, _, agg_df, _, _, _ = week3_data
    assert ce_df["subject"].nunique() == 10
    assert ce_df["content_type"].nunique() == 6
    assert agg_df["content_item"].nunique() == 60
    assert len(agg_df) == 599
    assert str(agg_df["date"].min())[:10] == "2023-01-01"
    assert str(agg_df["date"].max())[:10] == "2024-12-31"


def test_chronological_splits_zero_leakage(week3_data) -> None:
    _, _, agg_df, tr_u, te_u, split_u = week3_data
    assert split_u["train_test_pair_overlap"] == 0
    assert split_u["n_evaluated_learners"] == 117
    assert split_u["n_learners_ge3_units"] == 22

    tr_g, val_g, te_g, info_g = global_chronological_split(agg_df, train_frac=0.70, val_frac=0.15)
    assert tr_g["date"].max() <= val_g["date"].min()
    assert val_g["date"].max() <= te_g["date"].min()
    assert info_g["n_train"] + info_g["n_val"] + info_g["n_test"] == len(agg_df)


def test_metrics_at_k_formulas() -> None:
    m1 = compute_metrics_at_k(["A", "B", "C", "D", "E"], {"A"}, k=5)
    assert m1["hit_rate"] == 1.0
    assert m1["precision"] == 0.2
    assert m1["recall"] == 1.0
    assert math.isclose(m1["ndcg"], 1.0, rel_tol=1e-9)

    m4 = compute_metrics_at_k(["A", "B", "C", "D", "E"], {"D"}, k=5)
    assert m4["hit_rate"] == 1.0
    assert math.isclose(m4["ndcg"], 1.0 / math.log2(5), rel_tol=1e-9)

    m0 = compute_metrics_at_k(["A", "B", "C", "D", "E"], {"Z"}, k=5)
    assert m0["hit_rate"] == 0.0
    assert m0["ndcg"] == 0.0
    assert m0["precision"] == 0.0
    assert m0["recall"] == 0.0


def test_existing_learner_top5_and_completed_exclusion(week3_data) -> None:
    _, sp_df, _, tr_u, _, _ = week3_data
    pop = PopularityBaseline().fit(tr_u)
    icf = ItemItemCF().fit(tr_u)
    ucf = UserUserCF().fit(tr_u)
    cb = ContentBasedRecommender().fit(tr_u, student_perf_df=sp_df)
    hyb = HybridRecommender(cf_weight=0.70, cb_weight=0.30).fit(tr_u, student_perf_df=sp_df)

    completed_users = sorted(tr_u.loc[tr_u["completed"] == 1, "student_id"].unique().tolist())
    assert len(completed_users) > 0

    for uid in completed_users[:12]:
        completed_set = set(tr_u.loc[(tr_u["student_id"] == uid) & (tr_u["completed"] == 1), "content_item"])
        for mdl in (pop, icf, ucf, cb, hyb):
            recs = mdl.recommend(uid, k=5, exclude_seen=False, exclude_completed=True)
            assert 1 <= len(recs) <= 5
            names = [r["content_item"] for r in recs]
            assert len(set(names)) == len(names), "Duplicate recommendations returned!"
            assert completed_set.isdisjoint(set(names)), f"Completed unit leaked for {uid}!"

    top5 = hyb.recommend_top5(completed_users[0])
    assert len(top5) == 5


def test_cold_start_and_invalid_student_ids(week3_data) -> None:
    _, sp_df, _, tr_u, _, _ = week3_data
    icf = ItemItemCF().fit(tr_u)
    cb = ContentBasedRecommender().fit(tr_u, student_perf_df=sp_df)
    hyb = HybridRecommender(cf_weight=0.70, cb_weight=0.30).fit(tr_u, student_perf_df=sp_df)

    for bad_id in ["STU-DOES-NOT-EXIST", "", None]:
        for mdl in (icf, cb, hyb):
            recs = mdl.recommend(bad_id, k=5)  # type: ignore[arg-type]
            assert len(recs) == 5
            assert all(r["source"] == "popularity_fallback" for r in recs)


def test_new_item_with_missing_metadata_scoring(week3_data) -> None:
    _, sp_df, _, tr_u, _, _ = week3_data
    cb = ContentBasedRecommender().fit(tr_u, student_perf_df=sp_df)
    sample_user = sorted(cb.user_profiles_.keys())[0]

    # Missing difficulty_rating + unseen subject value must NOT crash
    score = cb.score_new_item({"subject": "Unknown Topic", "content_type": "Video", "difficulty_rating": None}, sample_user)
    assert score is not None
    assert -1.0 <= score <= 1.0

    # Cold-start learner returns None cleanly
    assert cb.score_new_item({"subject": "Data Science", "content_type": "Quiz", "difficulty_rating": 3}, "STU-NO-HISTORY") is None


def test_hybrid_weight_validation() -> None:
    with pytest.raises(ValueError):
        HybridRecommender(cf_weight=0.0, cb_weight=0.0)
    with pytest.raises(ValueError):
        HybridRecommender(cf_weight=-0.2, cb_weight=1.0)
    hyb = HybridRecommender(cf_weight=7.0, cb_weight=3.0)
    assert math.isclose(hyb.cf_weight, 0.7, rel_tol=1e-9)
    assert math.isclose(hyb.cb_weight, 0.3, rel_tol=1e-9)


def test_week3_artifacts_generated() -> None:
    for name in [
        "week3_metrics_summary.json",
        "week3_model_comparison.csv",
        "week3_weight_tuning.csv",
        "week3_sample_recommendations.csv",
    ]:
        assert (REPORTS_DIR / name).exists(), f"Missing Week 3 report: {name}"
    for name in [
        "w3_content_feature_matrix.png",
        "w3_model_comparison_per_user.png",
        "w3_hybrid_weight_tuning.png",
        "w3_global_chronological_eval.png",
    ]:
        assert (VIZ_DIR / name).exists(), f"Missing Week 3 chart: {name}"
