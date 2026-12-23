"""Week 3 Hybrid Recommendation Model (CF + Content-Based + Popularity Fallback).

Combines:
- Item-Item Collaborative Filtering (default initial weight: 0.70)
- Content-Based Filtering over real metadata (default initial weight: 0.30)
- Training-only Popularity Fallback for cold-start / insufficient-history learners

Initial weights (70% / 30%) are treated strictly as configurable assumptions
and compared systematically across validation data in week3/evaluation.py.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .collaborative_filtering import ItemItemCF, PopularityBaseline
from .content_based import ContentBasedRecommender


def _min_max_normalize(score_map: dict[str, float]) -> dict[str, float]:
    """Scale a non-empty score dictionary to [0, 1] safely without distortion."""
    if not score_map:
        return {}
    vals = list(score_map.values())
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        return {k: 1.0 if v > 0 else 0.0 for k, v in score_map.items()}
    return {k: (v - lo) / (hi - lo) for k, v in score_map.items()}


class HybridRecommender:
    """Weighted hybrid recommender blending Item-Item CF and Content-Based scores."""

    def __init__(
        self,
        cf_weight: float = 0.70,
        cb_weight: float = 0.30,
        signal_col: str = "interaction_strength",
        use_grade_profile: bool = False,
    ) -> None:
        if cf_weight < 0 or cb_weight < 0 or (cf_weight + cb_weight) == 0:
            raise ValueError("cf_weight and cb_weight must be non-negative and sum to > 0.")
        total = cf_weight + cb_weight
        self.cf_weight = float(cf_weight / total)
        self.cb_weight = float(cb_weight / total)
        self.signal_col = signal_col
        self.use_grade_profile = use_grade_profile

        self.cf_model_: ItemItemCF | None = None
        self.cb_model_: ContentBasedRecommender | None = None
        self.pop_model_: PopularityBaseline | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        student_perf_df: pd.DataFrame | None = None,
    ) -> "HybridRecommender":
        self.cf_model_ = ItemItemCF(signal_col=self.signal_col).fit(train_df)
        self.cb_model_ = ContentBasedRecommender(
            signal_col=self.signal_col, use_grade_profile=self.use_grade_profile
        ).fit(train_df, student_perf_df=student_perf_df)
        self.pop_model_ = PopularityBaseline(signal_col=self.signal_col).fit(train_df)
        return self

    def recommend(
        self,
        student_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> list[dict[str, Any]]:
        if self.cf_model_ is None or self.cb_model_ is None or self.pop_model_ is None:
            raise RuntimeError("HybridRecommender must be fitted first.")
        assert self.pop_model_.item_stats_ is not None

        k = max(0, int(k))
        if k == 0:
            return []

        cf_raw = self.cf_model_.score_candidates(student_id, exclude_seen=exclude_seen, exclude_completed=exclude_completed)
        cb_raw = self.cb_model_.score_candidates(student_id, exclude_seen=exclude_seen, exclude_completed=exclude_completed)
        pop_raw = self.pop_model_.score_candidates(student_id, exclude_seen=exclude_seen, exclude_completed=exclude_completed)

        # Cold-start learner (or invalid student ID) -> popularity fallback
        if not cf_raw and not cb_raw:
            return [
                {**fb, "cf_score": 0.0, "cb_score": 0.0, "source": "popularity_fallback"}
                for fb in self.pop_model_.recommend(
                    student_id, k=k, exclude_seen=exclude_seen, exclude_completed=exclude_completed
                )
            ]

        cf_norm = _min_max_normalize(cf_raw)
        cb_norm = _min_max_normalize(cb_raw)
        pop_norm = _min_max_normalize(pop_raw)
        lookup = self.pop_model_.item_stats_.set_index("content_item")

        # Determine eligible pool
        candidates = sorted(set(cf_raw.keys()) | set(cb_raw.keys()))
        scored: list[tuple[str, float, float, float, str]] = []

        has_cf = len(cf_raw) > 0
        for item in candidates:
            c_s = cf_norm.get(item, 0.0)
            b_s = cb_norm.get(item, 0.0)
            p_s = pop_norm.get(item, 0.0)
            if has_cf:
                hybrid_s = self.cf_weight * c_s + self.cb_weight * b_s
                source = "hybrid"
            else:
                # No neighbor CF signal -> content-based + tiny popularity tie-breaker
                hybrid_s = 0.95 * b_s + 0.05 * p_s
                source = "content_based_fallback"
            scored.append((item, float(hybrid_s), float(c_s), float(b_s), source))

        scored.sort(
            key=lambda x: (
                -x[1],
                -int(lookup.loc[x[0], "learner_count"]),
                -float(lookup.loc[x[0], "mean_engagement"]),
                x[0],
            )
        )

        recs: list[dict[str, Any]] = []
        added: set[str] = set()
        for item, h_score, c_score, b_score, source in scored[:k]:
            recs.append({
                "rank": len(recs) + 1,
                "content_item": item,
                "score": round(h_score, 4),
                "cf_score": round(c_score, 4),
                "cb_score": round(b_score, 4),
                "learner_count": int(lookup.loc[item, "learner_count"]),
                "mean_engagement": round(float(lookup.loc[item, "mean_engagement"]), 4),
                "source": source,
            })
            added.add(item)

        if len(recs) < k:
            for fb in self.pop_model_.recommend(
                student_id, k=k + len(added), exclude_seen=exclude_seen, exclude_completed=exclude_completed
            ):
                if fb["content_item"] in added:
                    continue
                recs.append({
                    **fb,
                    "rank": len(recs) + 1,
                    "cf_score": 0.0,
                    "cb_score": 0.0,
                    "source": "popularity_fallback",
                })
                added.add(fb["content_item"])
                if len(recs) >= k:
                    break

        return recs

    def recommend_top5(
        self,
        student_id: str,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> list[dict[str, Any]]:
        """Convenience function returning the top 5 eligible content units."""
        return self.recommend(student_id, k=5, exclude_seen=exclude_seen, exclude_completed=exclude_completed)
