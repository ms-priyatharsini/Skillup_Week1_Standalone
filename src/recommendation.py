"""Recommendation models for SkillUp Learning Platform.

Implements:
1. PopularityRecommender (baseline ranked strictly on training data,
   supporting exclusion of completed or seen items/courses)
2. UserUserCFRecommender (user-based cosine-similarity collaborative filtering
   with popularity fallback for cold-start / insufficient-history users)
3. ItemItemCFRecommender (item-based cosine-similarity collaborative filtering
   with popularity fallback for cold-start / insufficient-history users)

Supports both:
- Course-level recommendations (item_col='subject', 10 real courses)
- Content-unit recommendations (item_col='content_item', 60 subject|type units)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class PopularityRecommender:
    """Non-personalized baseline recommending most popular unseen items.

    Ranks items using training data ONLY by interaction count (primary),
    breaking ties by mean engagement score (secondary).
    """

    def __init__(self, score_mode: str = "count", item_col: str = "content_item") -> None:
        if score_mode not in {"count", "weighted_engagement"}:
            raise ValueError("score_mode must be 'count' or 'weighted_engagement'")
        self.score_mode = score_mode
        self.item_col = item_col
        self.item_stats_: pd.DataFrame | None = None
        self.user_seen_: dict[str, set[str]] = {}
        self.user_completed_: dict[str, set[str]] = {}
        self.ranked_items_: list[str] = []

    def fit(self, train_df: pd.DataFrame) -> "PopularityRecommender":
        """Fit item popularity statistics strictly on training interactions."""
        required = {"student_id", self.item_col, "engagement_score"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"Missing required columns for PopularityRecommender: {sorted(missing)}")

        agg_spec: dict[str, Any] = {
            "interaction_count": ("student_id", "nunique"),
            "mean_engagement": ("engagement_score", "mean"),
            "total_engagement": ("engagement_score", "sum"),
        }
        if "completed" in train_df.columns:
            agg_spec["completion_rate"] = ("completed", "mean")
            agg_spec["completed_count"] = ("completed", "sum")

        stats = train_df.groupby(self.item_col, as_index=False).agg(**agg_spec)
        if "completion_rate" not in stats.columns:
            stats["completion_rate"] = np.nan
            stats["completed_count"] = 0
        if self.item_col != "content_item":
            stats = stats.rename(columns={self.item_col: "content_item"})

        if self.score_mode == "weighted_engagement":
            stats["popularity_score"] = stats["total_engagement"]
        else:
            stats["popularity_score"] = stats["interaction_count"].astype(float)

        stats = stats.sort_values(
            ["popularity_score", "mean_engagement", "content_item"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

        self.item_stats_ = stats
        self.ranked_items_ = stats["content_item"].tolist()
        self.user_seen_ = (
            train_df.groupby("student_id")[self.item_col]
            .apply(lambda s: set(s.tolist()))
            .to_dict()
        )
        if "completed" in train_df.columns:
            comp_df = train_df.loc[train_df["completed"] == 1]
            self.user_completed_ = (
                comp_df.groupby("student_id")[self.item_col]
                .apply(lambda s: set(s.tolist()))
                .to_dict()
            )
        else:
            self.user_completed_ = {}
        return self

    def _check_fitted(self) -> None:
        if self.item_stats_ is None:
            raise RuntimeError("PopularityRecommender must be fitted before calling recommend().")

    def _excluded_items(
        self,
        user_id: str,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
        extra_exclude: set[str] | None = None,
    ) -> set[str]:
        excluded: set[str] = set()
        if exclude_seen:
            excluded |= self.user_seen_.get(user_id, set())
        if exclude_completed:
            excluded |= self.user_completed_.get(user_id, set())
        if extra_exclude:
            excluded |= extra_exclude
        return excluded

    def recommend(
        self,
        user_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
        extra_exclude: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate Top-K popularity recommendations for a user."""
        self._check_fitted()
        assert self.item_stats_ is not None

        excluded = self._excluded_items(user_id, exclude_seen, exclude_completed, extra_exclude)
        candidates = self.item_stats_.loc[~self.item_stats_["content_item"].isin(excluded)].head(k)

        recs: list[dict[str, Any]] = []
        for rank, row in enumerate(candidates.itertuples(index=False), start=1):
            recs.append({
                "rank": rank,
                "content_item": row.content_item,
                "score": round(float(row.popularity_score), 4),
                "interaction_count": int(row.interaction_count),
                "mean_engagement": round(float(row.mean_engagement), 4),
                "source": "popularity",
            })
        return recs

    def recommend_items(
        self,
        user_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> list[str]:
        """Return Top-K recommended item/course IDs as a list of strings."""
        return [
            r["content_item"]
            for r in self.recommend(
                user_id, k=k, exclude_seen=exclude_seen, exclude_completed=exclude_completed
            )
        ]


class UserUserCFRecommender:
    """User-User Collaborative Filtering using cosine similarity.

    Features:
    - Fits strictly on training interaction matrix (zero test leakage).
    - Handles cold-start and insufficient-history users gracefully.
    - Backfills unfilled Top-K slots using PopularityRecommender trained on
      the exact same training split.
    """

    def __init__(
        self,
        min_interactions: int = 1,
        top_n_neighbors: int = 20,
        min_similarity: float = 0.0,
        score_mode: str = "weighted_sum",
        popularity_score_mode: str = "count",
        item_col: str = "content_item",
    ) -> None:
        if score_mode not in {"weighted_sum", "weighted_avg"}:
            raise ValueError("score_mode must be 'weighted_sum' or 'weighted_avg'")
        self.min_interactions = min_interactions
        self.top_n_neighbors = top_n_neighbors
        self.min_similarity = min_similarity
        self.score_mode = score_mode
        self.popularity_score_mode = popularity_score_mode
        self.item_col = item_col

        self.train_matrix_: pd.DataFrame | None = None
        self.similarity_matrix_: pd.DataFrame | None = None
        self.user_index_: dict[str, int] = {}
        self.user_seen_: dict[str, set[str]] = {}
        self.user_completed_: dict[str, set[str]] = {}
        self.popularity_fallback_: PopularityRecommender | None = None

    def fit(self, train_df: pd.DataFrame) -> "UserUserCFRecommender":
        """Build user-item matrix, cosine similarity matrix, and fallback model."""
        required = {"student_id", self.item_col, "engagement_score"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"Missing required columns for UserUserCFRecommender: {sorted(missing)}")

        matrix = train_df.pivot_table(
            index="student_id",
            columns=self.item_col,
            values="engagement_score",
            aggfunc="mean",
            fill_value=0.0,
        ).sort_index(axis=0).sort_index(axis=1)

        sim = cosine_similarity(matrix.values)
        np.fill_diagonal(sim, 0.0)

        self.train_matrix_ = matrix
        self.similarity_matrix_ = pd.DataFrame(sim, index=matrix.index, columns=matrix.index)
        self.user_index_ = {uid: i for i, uid in enumerate(matrix.index)}
        self.user_seen_ = (
            train_df.groupby("student_id")[self.item_col]
            .apply(lambda s: set(s.tolist()))
            .to_dict()
        )
        if "completed" in train_df.columns:
            comp_df = train_df.loc[train_df["completed"] == 1]
            self.user_completed_ = (
                comp_df.groupby("student_id")[self.item_col]
                .apply(lambda s: set(s.tolist()))
                .to_dict()
            )
        else:
            self.user_completed_ = {}
        self.popularity_fallback_ = PopularityRecommender(
            score_mode=self.popularity_score_mode, item_col=self.item_col
        ).fit(train_df)
        return self

    def _check_fitted(self) -> None:
        if self.train_matrix_ is None or self.similarity_matrix_ is None or self.popularity_fallback_ is None:
            raise RuntimeError("UserUserCFRecommender must be fitted before calling recommend().")

    def get_similar_users(self, user_id: str, top_n: int = 5) -> list[dict[str, Any]]:
        """Return top-N most similar training users with positive cosine similarity."""
        self._check_fitted()
        assert self.similarity_matrix_ is not None
        assert self.train_matrix_ is not None

        if user_id not in self.similarity_matrix_.index:
            return []

        sims = self.similarity_matrix_.loc[user_id]
        sims = sims[sims > self.min_similarity].sort_values(ascending=False).head(top_n)
        result: list[dict[str, Any]] = []
        for neighbor_id, sim_val in sims.items():
            shared = sorted(
                self.user_seen_.get(user_id, set()) & self.user_seen_.get(neighbor_id, set())
            )
            result.append({
                "student_id": neighbor_id,
                "cosine_similarity": round(float(sim_val), 4),
                "shared_items": shared,
                "n_shared": len(shared),
            })
        return result

    def recommend(
        self,
        user_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
        extra_exclude: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate personalized Top-K recommendations with popularity fallback."""
        self._check_fitted()
        assert self.train_matrix_ is not None
        assert self.similarity_matrix_ is not None
        assert self.popularity_fallback_ is not None

        seen: set[str] = set()
        if exclude_seen:
            seen |= self.user_seen_.get(user_id, set())
        if exclude_completed:
            seen |= self.user_completed_.get(user_id, set())
        if extra_exclude:
            seen |= extra_exclude
        user_history_len = len(self.user_seen_.get(user_id, set()))
        recs: list[dict[str, Any]] = []
        already_added: set[str] = set()

        # Collaborative filtering step (only if user has enough history)
        if user_id in self.similarity_matrix_.index and user_history_len >= self.min_interactions:
            sim_series = self.similarity_matrix_.loc[user_id]
            sim_series = sim_series[sim_series > self.min_similarity].sort_values(ascending=False)
            if self.top_n_neighbors is not None and self.top_n_neighbors > 0:
                sim_series = sim_series.head(self.top_n_neighbors)

            if not sim_series.empty:
                neighbor_ratings = self.train_matrix_.loc[sim_series.index].values
                weights = sim_series.values.reshape(-1, 1)

                weighted_scores = (neighbor_ratings * weights).sum(axis=0)
                if self.score_mode == "weighted_avg":
                    weight_sums = ((neighbor_ratings > 0).astype(float) * weights).sum(axis=0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        pred_scores = np.where(weight_sums > 0, weighted_scores / weight_sums, 0.0)
                else:
                    pred_scores = weighted_scores

                items = list(self.train_matrix_.columns)
                item_stats_lookup = (
                    self.popularity_fallback_.item_stats_.set_index("content_item")
                    if self.popularity_fallback_.item_stats_ is not None
                    else None
                )

                scored_candidates: list[tuple[str, float, int, float]] = []
                for item, score in zip(items, pred_scores):
                    if item in seen or score <= 0.0:
                        continue
                    count_val = int(item_stats_lookup.loc[item, "interaction_count"]) if item_stats_lookup is not None else 0
                    mean_eng = float(item_stats_lookup.loc[item, "mean_engagement"]) if item_stats_lookup is not None else 0.0
                    scored_candidates.append((item, float(score), count_val, mean_eng))

                # Sort by CF score descending, break ties by popularity count & mean engagement
                scored_candidates.sort(key=lambda x: (-x[1], -x[2], -x[3], x[0]))

                for item, score, count_val, mean_eng in scored_candidates[:k]:
                    recs.append({
                        "rank": len(recs) + 1,
                        "content_item": item,
                        "score": round(score, 4),
                        "interaction_count": count_val,
                        "mean_engagement": round(mean_eng, 4),
                        "source": "collaborative",
                    })
                    already_added.add(item)

        # Fallback to popularity baseline for any remaining slots
        if len(recs) < k:
            fallback_pool = self.popularity_fallback_.recommend(
                user_id=user_id,
                k=k + len(already_added),
                exclude_seen=exclude_seen,
                exclude_completed=exclude_completed,
                extra_exclude=extra_exclude,
            )
            for fb in fallback_pool:
                if fb["content_item"] in already_added:
                    continue
                recs.append({
                    "rank": len(recs) + 1,
                    "content_item": fb["content_item"],
                    "score": fb["score"],
                    "interaction_count": fb["interaction_count"],
                    "mean_engagement": fb["mean_engagement"],
                    "source": "popularity_fallback",
                })
                already_added.add(fb["content_item"])
                if len(recs) >= k:
                    break

        return recs

    def recommend_items(
        self,
        user_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> list[str]:
        """Return Top-K recommended content item/course IDs as a list of strings."""
        return [
            r["content_item"]
            for r in self.recommend(
                user_id, k=k, exclude_seen=exclude_seen, exclude_completed=exclude_completed
            )
        ]


class ItemItemCFRecommender:
    """Item-Item Collaborative Filtering using cosine similarity.

    Recommended complement to User-User CF for next-course recommendation
    because course catalogs are much smaller than user pools (10 real courses
    vs 459 learners), giving dense co-occurrence vectors between courses.
    Falls back cleanly to PopularityRecommender when a learner has no history
    or insufficient item-neighbor signal.
    """

    def __init__(
        self,
        min_interactions: int = 1,
        min_similarity: float = 0.0,
        popularity_score_mode: str = "count",
        item_col: str = "subject",
    ) -> None:
        self.min_interactions = min_interactions
        self.min_similarity = min_similarity
        self.popularity_score_mode = popularity_score_mode
        self.item_col = item_col

        self.train_matrix_: pd.DataFrame | None = None
        self.item_similarity_: pd.DataFrame | None = None
        self.user_seen_: dict[str, set[str]] = {}
        self.user_completed_: dict[str, set[str]] = {}
        self.popularity_fallback_: PopularityRecommender | None = None

    def fit(self, train_df: pd.DataFrame) -> "ItemItemCFRecommender":
        """Build user-item matrix, item-item cosine similarity matrix, and fallback."""
        required = {"student_id", self.item_col, "engagement_score"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"Missing required columns for ItemItemCFRecommender: {sorted(missing)}")

        matrix = train_df.pivot_table(
            index="student_id",
            columns=self.item_col,
            values="engagement_score",
            aggfunc="mean",
            fill_value=0.0,
        ).sort_index(axis=0).sort_index(axis=1)

        sim = cosine_similarity(matrix.values.T)
        np.fill_diagonal(sim, 0.0)

        self.train_matrix_ = matrix
        self.item_similarity_ = pd.DataFrame(sim, index=matrix.columns, columns=matrix.columns)
        self.user_seen_ = (
            train_df.groupby("student_id")[self.item_col]
            .apply(lambda s: set(s.tolist()))
            .to_dict()
        )
        if "completed" in train_df.columns:
            comp_df = train_df.loc[train_df["completed"] == 1]
            self.user_completed_ = (
                comp_df.groupby("student_id")[self.item_col]
                .apply(lambda s: set(s.tolist()))
                .to_dict()
            )
        else:
            self.user_completed_ = {}
        self.popularity_fallback_ = PopularityRecommender(
            score_mode=self.popularity_score_mode, item_col=self.item_col
        ).fit(train_df)
        return self

    def _check_fitted(self) -> None:
        if self.train_matrix_ is None or self.item_similarity_ is None or self.popularity_fallback_ is None:
            raise RuntimeError("ItemItemCFRecommender must be fitted before calling recommend().")

    def get_similar_items(self, item_id: str, top_n: int = 5) -> list[dict[str, Any]]:
        """Return top-N most similar courses/items by cosine similarity."""
        self._check_fitted()
        assert self.item_similarity_ is not None
        if item_id not in self.item_similarity_.index:
            return []
        sims = self.item_similarity_.loc[item_id]
        sims = sims[sims > self.min_similarity].sort_values(ascending=False).head(top_n)
        return [
            {"content_item": str(other), "cosine_similarity": round(float(val), 4)}
            for other, val in sims.items()
        ]

    def recommend(
        self,
        user_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
        extra_exclude: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate personalized Top-K recommendations via item-item similarity."""
        self._check_fitted()
        assert self.train_matrix_ is not None
        assert self.item_similarity_ is not None
        assert self.popularity_fallback_ is not None

        excluded: set[str] = set()
        if exclude_seen:
            excluded |= self.user_seen_.get(user_id, set())
        if exclude_completed:
            excluded |= self.user_completed_.get(user_id, set())
        if extra_exclude:
            excluded |= extra_exclude

        recs: list[dict[str, Any]] = []
        already_added: set[str] = set()
        user_history_len = len(self.user_seen_.get(user_id, set()))

        if user_id in self.train_matrix_.index and user_history_len >= self.min_interactions:
            user_vec = self.train_matrix_.loc[user_id].values
            sim_mat = np.where(self.item_similarity_.values > self.min_similarity, self.item_similarity_.values, 0.0)
            pred_scores = sim_mat @ user_vec

            items = list(self.train_matrix_.columns)
            lookup = (
                self.popularity_fallback_.item_stats_.set_index("content_item")
                if self.popularity_fallback_.item_stats_ is not None
                else None
            )

            candidates: list[tuple[str, float, int, float]] = []
            for item, score in zip(items, pred_scores):
                if item in excluded or score <= 0.0:
                    continue
                cnt = int(lookup.loc[item, "interaction_count"]) if lookup is not None else 0
                mean_eng = float(lookup.loc[item, "mean_engagement"]) if lookup is not None else 0.0
                candidates.append((item, float(score), cnt, mean_eng))

            candidates.sort(key=lambda x: (-x[1], -x[2], -x[3], x[0]))
            for item, score, cnt, mean_eng in candidates[:k]:
                recs.append({
                    "rank": len(recs) + 1,
                    "content_item": item,
                    "score": round(score, 4),
                    "interaction_count": cnt,
                    "mean_engagement": round(mean_eng, 4),
                    "source": "item_cf",
                })
                already_added.add(item)

        if len(recs) < k:
            fallback_pool = self.popularity_fallback_.recommend(
                user_id=user_id,
                k=k + len(already_added),
                exclude_seen=exclude_seen,
                exclude_completed=exclude_completed,
                extra_exclude=extra_exclude,
            )
            for fb in fallback_pool:
                if fb["content_item"] in already_added:
                    continue
                recs.append({
                    "rank": len(recs) + 1,
                    "content_item": fb["content_item"],
                    "score": fb["score"],
                    "interaction_count": fb["interaction_count"],
                    "mean_engagement": fb["mean_engagement"],
                    "source": "popularity_fallback",
                })
                already_added.add(fb["content_item"])
                if len(recs) >= k:
                    break

        return recs

    def recommend_items(
        self,
        user_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> list[str]:
        """Return Top-K recommended course/item IDs as a list of strings."""
        return [
            r["content_item"]
            for r in self.recommend(
                user_id, k=k, exclude_seen=exclude_seen, exclude_completed=exclude_completed
            )
        ]
