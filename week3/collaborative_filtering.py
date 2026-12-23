"""Week 3 Collaborative Filtering & Popularity Baseline (Actual Data Only).

Uses real columns from data/aiml_content_engagement.csv:
- User ID: student_id
- Item ID: content_item = '<subject> | <content_type>' (up to 60 real units)
- Primary signal: engagement_score (optionally combined with completed, replayed,
  liked, notes_taken via compute_interaction_strength)

Never fabricates user IDs, course IDs, ratings, or interactions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_interaction_table(
    ce_df: pd.DataFrame,
    use_composite_signal: bool = True,
) -> pd.DataFrame:
    """Aggregate real 2023-2024 engagement events to unique (student_id, content_item).

    Composite signal (bounded in (0, 1]) combines genuine interaction columns:
      0.65 * engagement_score + 0.15 * completed + 0.08 * replayed
      + 0.07 * liked + 0.05 * notes_taken
    When use_composite_signal=False, raw engagement_score is used directly.
    """
    df = ce_df.copy()
    if "content_item" not in df.columns:
        df["content_item"] = df["subject"].astype(str).str.strip() + " | " + df["content_type"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for col in ("completed", "replayed", "liked", "notes_taken"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        else:
            df[col] = 0.0

    df["engagement_score"] = pd.to_numeric(df["engagement_score"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    df["difficulty_rating"] = pd.to_numeric(df["difficulty_rating"], errors="coerce")

    agg = (
        df.groupby(["student_id", "content_item", "subject", "content_type"], as_index=False)
        .agg(
            engagement_score=("engagement_score", "mean"),
            completed=("completed", "max"),
            replayed=("replayed", "max"),
            liked=("liked", "max"),
            notes_taken=("notes_taken", "max"),
            time_spent_mins=("time_spent_mins", "sum"),
            difficulty_rating=("difficulty_rating", "mean"),
            date=("date", "max"),
            event_count=("engagement_id", "count"),
        )
    )

    if use_composite_signal:
        agg["interaction_strength"] = (
            0.65 * agg["engagement_score"]
            + 0.15 * agg["completed"]
            + 0.08 * agg["replayed"]
            + 0.07 * agg["liked"]
            + 0.05 * agg["notes_taken"]
        ).round(6)
    else:
        agg["interaction_strength"] = agg["engagement_score"].round(6)

    return agg.sort_values(["student_id", "date", "content_item"]).reset_index(drop=True)


def _extract_user_sets(train_df: pd.DataFrame) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    seen = train_df.groupby("student_id")["content_item"].apply(lambda s: set(s.tolist())).to_dict()
    comp_df = train_df.loc[train_df["completed"] == 1] if "completed" in train_df.columns else train_df.iloc[0:0]
    completed = comp_df.groupby("student_id")["content_item"].apply(lambda s: set(s.tolist())).to_dict()
    return seen, completed


class PopularityBaseline:
    """Training-only popularity baseline for cold-start fallback and benchmarking."""

    def __init__(self, signal_col: str = "interaction_strength") -> None:
        self.signal_col = signal_col
        self.item_stats_: pd.DataFrame | None = None
        self.user_seen_: dict[str, set[str]] = {}
        self.user_completed_: dict[str, set[str]] = {}

    def fit(self, train_df: pd.DataFrame) -> "PopularityBaseline":
        stats = (
            train_df.groupby("content_item", as_index=False)
            .agg(
                learner_count=("student_id", "nunique"),
                mean_signal=(self.signal_col, "mean"),
                mean_engagement=("engagement_score", "mean"),
                completion_rate=("completed", "mean") if "completed" in train_df.columns else (self.signal_col, "count"),
            )
            .sort_values(["learner_count", "mean_signal", "content_item"], ascending=[False, False, True])
            .reset_index(drop=True)
        )
        max_cnt = max(float(stats["learner_count"].max()), 1.0)
        stats["popularity_score"] = (stats["learner_count"] / max_cnt).round(6)
        self.item_stats_ = stats
        self.user_seen_, self.user_completed_ = _extract_user_sets(train_df)
        return self

    def score_candidates(
        self,
        student_id: str,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> dict[str, float]:
        if self.item_stats_ is None:
            raise RuntimeError("PopularityBaseline must be fitted first.")
        excluded: set[str] = set()
        if exclude_seen:
            excluded |= self.user_seen_.get(student_id, set())
        if exclude_completed:
            excluded |= self.user_completed_.get(student_id, set())
        eligible = self.item_stats_.loc[~self.item_stats_["content_item"].isin(excluded)]
        return dict(zip(eligible["content_item"], eligible["popularity_score"].astype(float)))

    def recommend(
        self,
        student_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> list[dict[str, Any]]:
        if self.item_stats_ is None:
            raise RuntimeError("PopularityBaseline must be fitted first.")
        k = max(0, int(k))
        if k == 0:
            return []
        excluded: set[str] = set()
        if exclude_seen:
            excluded |= self.user_seen_.get(student_id, set())
        if exclude_completed:
            excluded |= self.user_completed_.get(student_id, set())

        candidates = self.item_stats_.loc[~self.item_stats_["content_item"].isin(excluded)].head(k)
        return [
            {
                "rank": idx,
                "content_item": row.content_item,
                "score": round(float(row.popularity_score), 4),
                "learner_count": int(row.learner_count),
                "mean_engagement": round(float(row.mean_engagement), 4),
                "source": "popularity",
            }
            for idx, row in enumerate(candidates.itertuples(index=False), start=1)
        ]


class ItemItemCF:
    """Item-Item Collaborative Filtering using cosine similarity.

    Recommended for SkillUp's sparse matrix (459 learners x 60 units) because
    each learning content unit averages ~10 learners vs ~1.3 units per learner.
    """

    def __init__(
        self,
        signal_col: str = "interaction_strength",
        min_interactions: int = 1,
        min_similarity: float = 0.0,
    ) -> None:
        self.signal_col = signal_col
        self.min_interactions = min_interactions
        self.min_similarity = min_similarity

        self.train_matrix_: pd.DataFrame | None = None
        self.item_similarity_: pd.DataFrame | None = None
        self.user_seen_: dict[str, set[str]] = {}
        self.user_completed_: dict[str, set[str]] = {}
        self.popularity_fallback_: PopularityBaseline | None = None

    def fit(self, train_df: pd.DataFrame) -> "ItemItemCF":
        matrix = (
            train_df.pivot_table(
                index="student_id",
                columns="content_item",
                values=self.signal_col,
                aggfunc="mean",
                fill_value=0.0,
            )
            .sort_index(axis=0)
            .sort_index(axis=1)
        )
        sim = cosine_similarity(matrix.values.T)
        np.fill_diagonal(sim, 0.0)

        self.train_matrix_ = matrix
        self.item_similarity_ = pd.DataFrame(sim, index=matrix.columns, columns=matrix.columns)
        self.user_seen_, self.user_completed_ = _extract_user_sets(train_df)
        self.popularity_fallback_ = PopularityBaseline(signal_col=self.signal_col).fit(train_df)
        return self

    def get_similar_items(self, content_item: str, top_n: int = 5) -> list[dict[str, Any]]:
        if self.item_similarity_ is None:
            raise RuntimeError("ItemItemCF must be fitted first.")
        if content_item not in self.item_similarity_.index:
            return []
        sims = self.item_similarity_.loc[content_item]
        sims = sims[sims > self.min_similarity].sort_values(ascending=False).head(top_n)
        return [
            {"content_item": str(item), "cosine_similarity": round(float(val), 4)}
            for item, val in sims.items()
        ]

    def score_candidates(
        self,
        student_id: str,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> dict[str, float]:
        """Return raw positive CF scores for eligible unseen/uncompleted units."""
        if self.train_matrix_ is None or self.item_similarity_ is None:
            raise RuntimeError("ItemItemCF must be fitted first.")
        if not isinstance(student_id, str) or student_id not in self.train_matrix_.index:
            return {}
        if len(self.user_seen_.get(student_id, set())) < self.min_interactions:
            return {}

        excluded: set[str] = set()
        if exclude_seen:
            excluded |= self.user_seen_.get(student_id, set())
        if exclude_completed:
            excluded |= self.user_completed_.get(student_id, set())

        user_vec = self.train_matrix_.loc[student_id].values
        sim_mat = np.where(self.item_similarity_.values > self.min_similarity, self.item_similarity_.values, 0.0)
        raw_scores = sim_mat @ user_vec

        return {
            item: float(score)
            for item, score in zip(self.train_matrix_.columns, raw_scores)
            if item not in excluded and score > 0.0
        }

    def recommend(
        self,
        student_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> list[dict[str, Any]]:
        if self.popularity_fallback_ is None or self.popularity_fallback_.item_stats_ is None:
            raise RuntimeError("ItemItemCF must be fitted first.")
        k = max(0, int(k))
        if k == 0:
            return []

        lookup = self.popularity_fallback_.item_stats_.set_index("content_item")
        scores = self.score_candidates(student_id, exclude_seen=exclude_seen, exclude_completed=exclude_completed)
        ranked = sorted(
            scores.items(),
            key=lambda kv: (
                -kv[1],
                -int(lookup.loc[kv[0], "learner_count"]),
                -float(lookup.loc[kv[0], "mean_engagement"]),
                kv[0],
            ),
        )

        recs: list[dict[str, Any]] = []
        added: set[str] = set()
        for item, score in ranked[:k]:
            recs.append({
                "rank": len(recs) + 1,
                "content_item": item,
                "score": round(float(score), 4),
                "learner_count": int(lookup.loc[item, "learner_count"]),
                "mean_engagement": round(float(lookup.loc[item, "mean_engagement"]), 4),
                "source": "item_cf",
            })
            added.add(item)

        if len(recs) < k:
            for fb in self.popularity_fallback_.recommend(
                student_id, k=k + len(added), exclude_seen=exclude_seen, exclude_completed=exclude_completed
            ):
                if fb["content_item"] in added:
                    continue
                recs.append({
                    **fb,
                    "rank": len(recs) + 1,
                    "source": "popularity_fallback",
                })
                added.add(fb["content_item"])
                if len(recs) >= k:
                    break

        return recs


class UserUserCF:
    """User-User Collaborative Filtering companion using cosine similarity."""

    def __init__(
        self,
        signal_col: str = "interaction_strength",
        min_interactions: int = 1,
        min_similarity: float = 0.0,
        top_n_neighbors: int | None = 30,
    ) -> None:
        self.signal_col = signal_col
        self.min_interactions = min_interactions
        self.min_similarity = min_similarity
        self.top_n_neighbors = top_n_neighbors

        self.train_matrix_: pd.DataFrame | None = None
        self.user_similarity_: pd.DataFrame | None = None
        self.user_seen_: dict[str, set[str]] = {}
        self.user_completed_: dict[str, set[str]] = {}
        self.popularity_fallback_: PopularityBaseline | None = None

    def fit(self, train_df: pd.DataFrame) -> "UserUserCF":
        matrix = (
            train_df.pivot_table(
                index="student_id",
                columns="content_item",
                values=self.signal_col,
                aggfunc="mean",
                fill_value=0.0,
            )
            .sort_index(axis=0)
            .sort_index(axis=1)
        )
        sim = cosine_similarity(matrix.values)
        np.fill_diagonal(sim, 0.0)

        self.train_matrix_ = matrix
        self.user_similarity_ = pd.DataFrame(sim, index=matrix.index, columns=matrix.index)
        self.user_seen_, self.user_completed_ = _extract_user_sets(train_df)
        self.popularity_fallback_ = PopularityBaseline(signal_col=self.signal_col).fit(train_df)
        return self

    def score_candidates(
        self,
        student_id: str,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> dict[str, float]:
        if self.train_matrix_ is None or self.user_similarity_ is None:
            raise RuntimeError("UserUserCF must be fitted first.")
        if not isinstance(student_id, str) or student_id not in self.user_similarity_.index:
            return {}
        if len(self.user_seen_.get(student_id, set())) < self.min_interactions:
            return {}

        sims = self.user_similarity_.loc[student_id]
        sims = sims[sims > self.min_similarity].sort_values(ascending=False)
        if self.top_n_neighbors is not None:
            sims = sims.head(self.top_n_neighbors)
        if sims.empty:
            return {}

        excluded: set[str] = set()
        if exclude_seen:
            excluded |= self.user_seen_.get(student_id, set())
        if exclude_completed:
            excluded |= self.user_completed_.get(student_id, set())

        weights = sims.values.reshape(-1, 1)
        ratings = self.train_matrix_.loc[sims.index].values
        scores = (ratings * weights).sum(axis=0)
        return {
            item: float(score)
            for item, score in zip(self.train_matrix_.columns, scores)
            if item not in excluded and score > 0.0
        }

    def recommend(
        self,
        student_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> list[dict[str, Any]]:
        if self.popularity_fallback_ is None or self.popularity_fallback_.item_stats_ is None:
            raise RuntimeError("UserUserCF must be fitted first.")
        k = max(0, int(k))
        if k == 0:
            return []

        lookup = self.popularity_fallback_.item_stats_.set_index("content_item")
        scores = self.score_candidates(student_id, exclude_seen=exclude_seen, exclude_completed=exclude_completed)
        ranked = sorted(
            scores.items(),
            key=lambda kv: (
                -kv[1],
                -int(lookup.loc[kv[0], "learner_count"]),
                -float(lookup.loc[kv[0], "mean_engagement"]),
                kv[0],
            ),
        )
        recs: list[dict[str, Any]] = []
        added: set[str] = set()
        for item, score in ranked[:k]:
            recs.append({
                "rank": len(recs) + 1,
                "content_item": item,
                "score": round(float(score), 4),
                "learner_count": int(lookup.loc[item, "learner_count"]),
                "mean_engagement": round(float(lookup.loc[item, "mean_engagement"]), 4),
                "source": "user_cf",
            })
            added.add(item)

        if len(recs) < k:
            for fb in self.popularity_fallback_.recommend(
                student_id, k=k + len(added), exclude_seen=exclude_seen, exclude_completed=exclude_completed
            ):
                if fb["content_item"] in added:
                    continue
                recs.append({**fb, "rank": len(recs) + 1, "source": "popularity_fallback"})
                added.add(fb["content_item"])
                if len(recs) >= k:
                    break
        return recs
