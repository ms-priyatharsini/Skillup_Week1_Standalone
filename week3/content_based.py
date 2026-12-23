"""Week 3 Content-Based Filtering (Strictly Real Metadata Only).

Uses ONLY genuine features present in the official SkillUp datasets:
- subject           (10 real learning categories)
- content_type      (6 real content formats)
- difficulty_rating (1–5 difficulty indicator, aggregated strictly from training rows)
- grade (optional)  (genuine learner grade from aiml_student_performance.csv,
                     joined strictly on training-set student_id only)

Never fabricates course IDs, categories, skills, levels, or 400-course metadata.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .collaborative_filtering import PopularityBaseline, _extract_user_sets


class ContentBasedRecommender:
    """Content-based recommender over learning content units (`subject | content_type`)."""

    def __init__(
        self,
        signal_col: str = "interaction_strength",
        difficulty_weight: float = 0.35,
        subject_weight: float = 1.0,
        content_type_weight: float = 0.85,
        use_grade_profile: bool = False,
        grade_weight: float = 0.25,
    ) -> None:
        self.signal_col = signal_col
        self.difficulty_weight = difficulty_weight
        self.subject_weight = subject_weight
        self.content_type_weight = content_type_weight
        self.use_grade_profile = use_grade_profile
        self.grade_weight = grade_weight

        self.item_metadata_: pd.DataFrame | None = None
        self.item_features_: pd.DataFrame | None = None
        self.item_similarity_: pd.DataFrame | None = None
        self.user_profiles_: dict[str, np.ndarray] = {}
        self.user_seen_: dict[str, set[str]] = {}
        self.user_completed_: dict[str, set[str]] = {}
        self.subject_encoder_: OneHotEncoder | None = None
        self.type_encoder_: OneHotEncoder | None = None
        self.diff_scaler_: StandardScaler | None = None
        self.global_mean_difficulty_: float = 3.0
        self.popularity_fallback_: PopularityBaseline | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        student_perf_df: pd.DataFrame | None = None,
    ) -> "ContentBasedRecommender":
        """Build content feature matrix strictly from training interactions."""
        df = train_df.copy()
        if "content_item" not in df.columns:
            df["content_item"] = df["subject"].astype(str).str.strip() + " | " + df["content_type"].astype(str).str.strip()

        global_diff = pd.to_numeric(df["difficulty_rating"], errors="coerce").dropna()
        self.global_mean_difficulty_ = float(global_diff.mean()) if not global_diff.empty else 3.0

        meta = (
            df.groupby(["content_item", "subject", "content_type"], as_index=False)
            .agg(mean_difficulty=("difficulty_rating", "mean"))
            .sort_values("content_item")
            .reset_index(drop=True)
        )
        meta["mean_difficulty"] = meta["mean_difficulty"].fillna(self.global_mean_difficulty_)

        self.subject_encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.type_encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.diff_scaler_ = StandardScaler()

        subj_mat = self.subject_encoder_.fit_transform(meta[["subject"]]) * self.subject_weight
        type_mat = self.type_encoder_.fit_transform(meta[["content_type"]]) * self.content_type_weight
        diff_mat = self.diff_scaler_.fit_transform(meta[["mean_difficulty"]]) * self.difficulty_weight

        feature_blocks = [subj_mat, type_mat, diff_mat]
        feature_names = (
            [f"subj_{c}" for c in self.subject_encoder_.categories_[0]]
            + [f"type_{c}" for c in self.type_encoder_.categories_[0]]
            + ["mean_difficulty_scaled"]
        )

        # Optional genuine grade distribution strictly from training learners
        if self.use_grade_profile and student_perf_df is not None and "grade" in student_perf_df.columns:
            grades_df = student_perf_df[["student_id", "grade"]].dropna().drop_duplicates("student_id")
            merged = df[["student_id", "content_item"]].merge(grades_df, on="student_id", how="inner")
            if not merged.empty:
                grade_ct = pd.crosstab(merged["content_item"], merged["grade"], normalize="index")
                grade_ct = grade_ct.reindex(meta["content_item"], fill_value=0.0)
                feature_blocks.append(grade_ct.values * self.grade_weight)
                feature_names.extend([f"grade_{g}" for g in grade_ct.columns])

        X = np.hstack(feature_blocks)
        self.item_metadata_ = meta
        self.item_features_ = pd.DataFrame(X, index=meta["content_item"], columns=feature_names)

        sim = cosine_similarity(X)
        np.fill_diagonal(sim, 0.0)
        self.item_similarity_ = pd.DataFrame(sim, index=meta["content_item"], columns=meta["content_item"])

        self.user_seen_, self.user_completed_ = _extract_user_sets(df)
        self.popularity_fallback_ = PopularityBaseline(signal_col=self.signal_col).fit(df)

        # Build engagement-weighted learner preference profiles from training history
        self.user_profiles_ = {}
        for uid, group in df.groupby("student_id"):
            valid = group.loc[group["content_item"].isin(self.item_features_.index)]
            if valid.empty:
                continue
            weights = pd.to_numeric(valid[self.signal_col], errors="coerce").fillna(0.0).values
            if weights.sum() <= 0:
                weights = np.ones(len(valid), dtype=float)
            vecs = self.item_features_.loc[valid["content_item"]].values
            profile = (vecs * weights.reshape(-1, 1)).sum(axis=0) / weights.sum()
            self.user_profiles_[str(uid)] = profile

        return self

    def score_new_item(self, item_metadata: dict[str, Any], student_id: str) -> float | None:
        """Score a brand-new learning unit using genuine available metadata only."""
        if (
            self.subject_encoder_ is None
            or self.type_encoder_ is None
            or self.diff_scaler_ is None
            or self.item_features_ is None
        ):
            raise RuntimeError("ContentBasedRecommender must be fitted first.")
        if student_id not in self.user_profiles_:
            return None

        subj = str(item_metadata.get("subject", "")).strip()
        ctype = str(item_metadata.get("content_type", "")).strip()
        raw_diff = item_metadata.get("difficulty_rating", None)
        diff_val = float(raw_diff) if raw_diff is not None and not pd.isna(raw_diff) else self.global_mean_difficulty_

        subj_vec = self.subject_encoder_.transform(pd.DataFrame({"subject": [subj]})) * self.subject_weight
        type_vec = self.type_encoder_.transform(pd.DataFrame({"content_type": [ctype]})) * self.content_type_weight
        diff_vec = self.diff_scaler_.transform(pd.DataFrame({"mean_difficulty": [diff_val]})) * self.difficulty_weight
        blocks = [subj_vec, type_vec, diff_vec]

        expected_dim = self.item_features_.shape[1]
        cur_dim = sum(b.shape[1] for b in blocks)
        if cur_dim < expected_dim:
            blocks.append(np.zeros((1, expected_dim - cur_dim), dtype=float))

        item_vec = np.hstack(blocks)
        user_vec = self.user_profiles_[student_id].reshape(1, -1)
        return float(cosine_similarity(user_vec, item_vec)[0, 0])

    def get_similar_items(self, content_item: str, top_n: int = 5) -> list[dict[str, Any]]:
        if self.item_similarity_ is None:
            raise RuntimeError("ContentBasedRecommender must be fitted first.")
        if content_item not in self.item_similarity_.index:
            return []
        sims = self.item_similarity_.loc[content_item].sort_values(ascending=False).head(top_n)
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
        """Score all eligible units by cosine similarity to learner profile."""
        if self.item_features_ is None:
            raise RuntimeError("ContentBasedRecommender must be fitted first.")
        if not isinstance(student_id, str) or student_id not in self.user_profiles_:
            return {}

        excluded: set[str] = set()
        if exclude_seen:
            excluded |= self.user_seen_.get(student_id, set())
        if exclude_completed:
            excluded |= self.user_completed_.get(student_id, set())

        profile = self.user_profiles_[student_id].reshape(1, -1)
        sims = cosine_similarity(profile, self.item_features_.values)[0]

        # Shift cosine similarity from [-1, 1] into non-negative ranking scores
        scores: dict[str, float] = {}
        for item, sim_val in zip(self.item_features_.index, sims):
            if item in excluded:
                continue
            scores[str(item)] = float(max(sim_val, 0.0))
        return scores

    def recommend(
        self,
        student_id: str,
        k: int = 5,
        exclude_seen: bool = True,
        exclude_completed: bool = True,
    ) -> list[dict[str, Any]]:
        if self.popularity_fallback_ is None or self.popularity_fallback_.item_stats_ is None:
            raise RuntimeError("ContentBasedRecommender must be fitted first.")
        k = max(0, int(k))
        if k == 0:
            return []

        lookup = self.popularity_fallback_.item_stats_.set_index("content_item")
        scores = self.score_candidates(student_id, exclude_seen=exclude_seen, exclude_completed=exclude_completed)
        if not scores:
            return [
                {**fb, "source": "popularity_fallback"}
                for fb in self.popularity_fallback_.recommend(
                    student_id, k=k, exclude_seen=exclude_seen, exclude_completed=exclude_completed
                )
            ]

        ranked = sorted(
            scores.items(),
            key=lambda kv: (
                -kv[1],
                -int(lookup.loc[kv[0], "learner_count"]),
                -float(lookup.loc[kv[0], "mean_engagement"]),
                kv[0],
            ),
        )
        return [
            {
                "rank": idx,
                "content_item": item,
                "score": round(float(score), 4),
                "learner_count": int(lookup.loc[item, "learner_count"]),
                "mean_engagement": round(float(lookup.loc[item, "mean_engagement"]), 4),
                "source": "content_based",
            }
            for idx, (item, score) in enumerate(ranked[:k], start=1)
        ]
