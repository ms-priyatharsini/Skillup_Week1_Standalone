# SkillUp Learning Platform — Week 3 Evaluation Report
## Hybrid Recommendation System (Actual Supplied Datasets Only)

> **Transparency Statement:** No ~400-course catalogue, synthetic `course_id`, fabricated `category`, `level`, or `skills` metadata exists in the project datasets, and **none were invented**. All Week 3 models, metrics, charts, and sample recommendations were produced directly from the real `2023–2024` records in `data/aiml_content_engagement.csv` (and optional genuine `grade` metadata from `data/aiml_student_performance.csv`).

---

## 1. Dataset Overview

| Property | Value |
|---|---|
| Primary source | `data/aiml_content_engagement.csv` |
| Date span | `2023-01-01` to `2024-12-31` (full 2-year window) |
| Raw interaction rows | `600` (0 missing values, 0 exact duplicate rows) |
| Unique `(student_id, content_item)` pairs | `599` (1 duplicate pair aggregated by mean/max) |
| Unique learners (`student_id`) | `459` (all present in `aiml_student_performance.csv`) |
| Learning categories (`subject`) | `10` |
| Content formats (`content_type`) | `6` |
| Learning content units (`subject \| content_type`) | `60` |
| Matrix sparsity | **`97.82%`** (`599 / 27,540` cells observed) |
| Learners with ≥2 distinct units | **`117`** (eligible for leave-last-out evaluation) |
| Learners with ≥3 distinct units | **`22`** (`4.79%` — underpowered for 3-way per-user split) |
| Fabricated 400-course catalogue used? | **No** |

Available real fields used:
- **Identifiers:** `student_id` (user), `subject | content_type` (content unit).
- **Interaction signals:** `engagement_score`, `completed` (0/1), `replayed` (0/1), `liked` (0/1), `notes_taken` (0/1), `time_spent_mins`, `date`.
- **Content metadata:** `subject` (10 learning categories), `content_type` (6 formats), `difficulty_rating` (1–5, aggregated strictly from training rows to prevent leakage), optional `grade` (only genuine values from `aiml_student_performance.csv`).

---

## 2. Preprocessing Steps

Implemented in `week3/collaborative_filtering.py` (`build_interaction_table()`):
1. Construct canonical unit key `content_item = subject | content_type`.
2. Parse `date` to datetime and validate numeric ranges (`[0, 1]` for binary flags and `engagement_score`).
3. Aggregate duplicate `(student_id, content_item)` events (`mean` engagement/difficulty, `max` completion/replay/like/notes, `sum` time spent, `max` date), yielding **599 unique learner–unit pairs**.
4. Compute genuine composite interaction strength:
   ```text
   interaction_strength = 0.65 * engagement_score
                        + 0.15 * completed
                        + 0.08 * replayed
                        + 0.07 * liked
                        + 0.05 * notes_taken
   ```
5. Exclude previously **completed** (`completed == 1`) and **seen** training units during recommendation generation.

---

## 3. Collaborative Filtering Approach (`week3/collaborative_filtering.py`)

- **Popularity Baseline (`PopularityBaseline`):** Ranks units strictly on training data by unique learner count (tie-broken by mean `interaction_strength`). Serves both as benchmark and cold-start fallback.
- **Item-Item Collaborative Filtering (`ItemItemCF`):** Computes item-item **cosine similarity** on the sparse training `learner × content_unit` matrix (diagonal zeroed). Preferred over user-user CF for sparse matrices because each unit averages ~10 learners vs ~1.3 units per learner. Cold-start/insufficient-history learners automatically receive popularity fallback.
- **User-User Collaborative Filtering (`UserUserCF`):** Included as a companion benchmark (`top_n_neighbors=30`, cosine similarity, popularity fallback).

---

## 4. Content-Based Approach (`week3/content_based.py`)

- Strictly uses real available attributes:
  - One-hot **`subject`** (`10` learning categories, weight `1.0`)
  - One-hot **`content_type`** (`6` formats, weight `0.85`)
  - Standardized training-only mean **`difficulty_rating`** (weight `0.35`)
  - Optional genuine **`grade`** distribution from `aiml_student_performance.csv` (ablated cleanly; enabled via `use_grade_profile=True`)
- Builds an `interaction_strength`-weighted learner preference profile from training history and ranks eligible unseen/uncompleted units via **cosine similarity**.
- **New/unseen unit support:** `score_new_item(item_metadata, student_id)` encodes unseen metadata safely (`handle_unknown="ignore"`, missing `difficulty_rating` imputed with training global mean).
- **Cold-start / invalid ID handling:** Returns popularity fallback recommendations without crashing.

---

## 5. Hybrid Model Explanation (`week3/hybrid_recommendation.py`)

- Combines Item-Item CF and Content-Based candidate scores after **per-user min-max normalization** onto `[0, 1]`:
  ```text
  hybrid_score = alpha * norm_cf_score + (1 - alpha) * norm_cb_score
  ```
- **Initial assumption:** `alpha = 0.70` (**70% CF / 30% Content-Based**).
- **Validation tuning:** Compared `alpha ∈ {0.0, 0.2, 0.3, 0.5, 0.7, 0.8, 1.0}` strictly on the global chronological validation set (never leaking test data).
- **Fallback logic:** Uses `"hybrid"` when CF neighbor signal exists, `"content_based_fallback"` when a warm learner lacks CF neighbor overlap, and `"popularity_fallback"` for cold-start or invalid `student_id`.
- **Top-5 API:** `HybridRecommender.recommend_top5(student_id)` always returns at most 5 unique eligible units.

---

## 6. Tools & Libraries Used

- Python `3.13` (isolated inside `SkillUp_Week1_Standalone/.venv`)
- `pandas`, `numpy`, `scikit-learn` (`cosine_similarity`, `OneHotEncoder`, `StandardScaler`), `matplotlib`, `seaborn`, `pytest`

---

## 7. Offline Evaluation Results (Actual, Leak-Free)

### 7.1 Metric Definitions (`@5`)
- **Hit Rate@5:** `1` if the held-out unit appears in the Top-5 recommendations, else `0` (averaged across learners).
- **NDCG@5:** `DCG@5 / IDCG@5` with `DCG@5 = Σ rel_i / log2(i + 2)` — rewards placing relevant units higher in the ranking.
- **Precision@5:** `hits / 5`.
- **Recall@5:** `hits / |relevant|` (equals Hit Rate@5 when 1 unit is held out per learner).

### 7.2 Primary Protocol — Per-User Chronological Leave-Last-Out (`n = 117`, `0` overlap)

| Model | Hits | Hit Rate@5 | NDCG@5 | Precision@5 | Recall@5 | Coverage@5 | Fallback | Random HR@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity Baseline | 9/117 | 0.0769 | 0.0488 | 0.0154 | 0.0769 | 10.00% | 0.00% | 0.0850 |
| Item-Item CF (Cosine) | 10/117 | 0.0855 | 0.0467 | 0.0171 | 0.0855 | 51.67% | 80.00% | 0.0850 |
| User-User CF (Cosine) | 10/117 | 0.0855 | 0.0478 | 0.0171 | 0.0855 | 51.67% | 80.00% | 0.0850 |
| **Content-Based (`subj+type+diff`)** | **10/117** | **0.0855** | **0.0526** | **0.0171** | **0.0855** | **100.00%** | 0.00% | 0.0850 |
| Content-Based (`+grade profile`) | 10/117 | 0.0855 | 0.0526 | 0.0171 | 0.0855 | 100.00% | 0.00% | 0.0850 |
| Hybrid (`70% CF / 30% CB` initial) | 7/117 | 0.0598 | 0.0339 | 0.0120 | 0.0598 | 100.00% | 0.00% | 0.0850 |

### 7.3 Hybrid Weight Tuning (Validation Split — `2024-05-24` to `2024-09-11`)

| CF Weight (`α`) | CB Weight (`1−α`) | Val All HR@5 (`n=84`) | Val Warm HR@5 (`n=22`) | Val Warm NDCG@5 | Per-User HR@5 (`n=117`) | Per-User NDCG@5 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.0 | 0.0595 | 0.0909 | 0.0455 | **0.0855** | **0.0526** |
| **0.2 (Selected)** | **0.8** | **0.0595** | **0.0909** | **0.0682** | **0.0855** | **0.0526** |
| 0.3 | 0.7 | 0.0595 | 0.0909 | 0.0682 | 0.0769 | 0.0493 |
| 0.5 | 0.5 | 0.0595 | 0.0909 | 0.0483 | 0.0684 | 0.0404 |
| 0.7 (Initial) | 0.3 | 0.0595 | 0.0909 | 0.0423 | 0.0598 | 0.0339 |
| 0.8 | 0.2 | 0.0595 | 0.0909 | 0.0423 | 0.0598 | 0.0339 |
| 1.0 | 0.0 | 0.0595 | 0.0909 | 0.0423 | 0.0598 | 0.0339 |

### 7.4 Global Chronological Test Split (`2024-09-11` to `2024-12-31`, fit on `train + val`)

| Subset | Model | Hits | Hit Rate@5 | NDCG@5 | Precision@5 | Recall@5 | Coverage@5 | Fallback |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All (`n=83`, 66 cold*) | Popularity Baseline | 8/83 | 0.0964 | 0.0536 | 0.0193 | 0.0964 | 10.00% | 0.00% |
| All (`n=83`) | **Item-Item CF (Cosine)** | **11/83** | **0.1325** | **0.0740** | **0.0265** | **0.1265** | 61.67% | 80.48% |
| All (`n=83`) | Content-Based | 10/83 | 0.1205 | 0.0659 | 0.0241 | 0.1205 | 86.67% | 74.70% |
| All (`n=83`) | Hybrid (`70/30` initial) | 9/83 | 0.1084 | 0.0656 | 0.0217 | 0.1084 | 80.00% | 74.70% |
| All (`n=83`) | Hybrid (`20/80` val-tuned) | 10/83 | 0.1205 | 0.0659 | 0.0241 | 0.1205 | **88.33%** | 74.70% |
| Warm (`n=21`) | Popularity Baseline | 0/21 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 10.00% | 0.00% |
| Warm (`n=21`) | **Item-Item CF (Cosine)** | **3/21** | **0.1429** | **0.0806** | **0.0286** | **0.1190** | 61.67% | 22.86% |
| Warm (`n=21`) | Content-Based | 2/21 | 0.0952 | 0.0485 | 0.0190 | 0.0952 | 85.00% | 0.00% |
| Warm (`n=21`) | Hybrid (`70/30` initial) | 1/21 | 0.0476 | 0.0476 | 0.0095 | 0.0476 | 78.33% | 0.00% |
| Warm (`n=21`) | Hybrid (`20/80` val-tuned) | 2/21 | 0.0952 | 0.0485 | 0.0190 | 0.0952 | **86.67%** | 0.00% |

*\*62 cold-start / 22 warm in Val; 66 cold-start / 17 warm vs `train`, and 21 warm vs `train + val` in Test.*

---

## 8. Which Model Performs Best (Honest Analysis)

- **On the primary comparable per-user split (`n = 117`):** **Content-Based Filtering (`subject + content_type + difficulty_rating`)** achieves the **highest NDCG@5 (`0.0526`)**, ties for **highest Hit Rate@5 (`0.0855`, 10/117)**, and delivers **100% catalog coverage** with **0% fallback**.
- **On the validation-tuned hybrid comparison:** Tuning shifted weights from the initial `70/30` assumption to **`20% CF / 80% CB`**, improving per-user HR@5 from `0.0598 → 0.0855` (+43% relative), NDCG@5 from `0.0339 → 0.0526`, and warm global-test HR@5 from `0.0476 → 0.0952`.
- **On the global chronological test window (`n = 83`):** **Item-Item CF** edged all models (`HR@5 = 0.1325`, `NDCG@5 = 0.0740`), though with only `21` warm learners each hit moves warm HR@5 by `±4.76%` — too small to declare a statistically decisive winner.

---

## 9. Challenges, Limitations & Solutions

1. **No 400-course catalogue / missing metadata:** Solved by transparently modeling the real `60` `subject | content_type` units using only `subject`, `content_type`, `difficulty_rating`, and optional genuine `grade`.
2. **Severe sparsity (`97.82%`):** Solved via Item-Item CF (denser item vectors), Content-Based similarity (0% fallback for warm users), and Popularity fallback for cold-start learners.
3. **Why three-way per-user evaluation is NOT reliable here:** Only **`22 / 459` learners (`4.79%`)** have `≥3` distinct units; 1 single hit shifts HR@5 by **`±4.55%`**. Documented honestly rather than overclaiming significance.
4. **70/30 initial weight underperformed due to missing CF neighbor signal:** Solved by adding validation-based weight tuning, which identified `20% CF / 80% CB` as stronger on this sparse dataset.

---

## 10. Evidence & Verification Checklist

- [x] Source code: `week3/collaborative_filtering.py`, `week3/content_based.py`, `week3/hybrid_recommendation.py`, `week3/evaluation.py`, `week3/run_week3.py`
- [x] Evaluation CSV/JSON: `week3/reports/week3_model_comparison.csv`, `week3/reports/week3_weight_tuning.csv`, `week3/reports/week3_sample_recommendations.csv`, `week3/reports/week3_metrics_summary.json`
- [x] Visualizations: `week3/visualizations/w3_content_feature_matrix.png`, `w3_model_comparison_per_user.png`, `w3_hybrid_weight_tuning.png`, `w3_global_chronological_eval.png`
- [x] Unit & regression tests: `18 passed` (`tests/test_project.py` + `tests/test_week3.py`, 0 warnings)
- [ ] Manual browser screenshots (if required by submission portal) — capture from `streamlit run app.py` and attach generated PNGs above.
