# SkillUp Learning Platform – EDA + Baseline Model
## Formal Technical Project Report (Week 1 AI/ML Internship)

**Repository:** `https://github.com/ms-priyatharsini/Skillup_Week1_Standalone.git`  
**Project Mode:** Standalone, Strictly Isolated  
**Official Datasets:** `aiml_student_performance.csv`, `aiml_content_engagement.csv`, `aiml_edtech_tests.json`

---

## 1. Introduction

Modern e-learning platforms generate two core analytical opportunities: (1) helping learners discover relevant learning content efficiently through personalized recommendation systems, and (2) identifying students who are academically at risk early enough for targeted intervention.

This project implements the complete **SkillUp Week 1 AI/ML Internship milestone** (`EDA + Baseline Model`) as a clean, isolated, reproducible software package. All metrics, visualizations, trained models, and test results are computed directly from the three official datasets without fabrication, data leakage, or hardcoded predictions.

---

## 2. Problem Statement

The SkillUp platform requires:

1. **A reliable content recommendation pipeline** built on `aiml_content_engagement.csv`, progressing from thorough Exploratory Data Analysis (EDA) to a Popularity-Based Baseline and a User-User Collaborative Filtering recommender evaluated with strict, leak-free ranking metrics.
   - *Prior rejection context:* The previous submission was rejected because **Hit Rate@5 was 0.0**. Fixing this properly requires correcting the item-definition/splitting methodology rather than artificially inflating metrics.
2. **A separate Student At-Risk Prediction module** built on `aiml_student_performance.csv` to classify learners (`label_at_risk ∈ {0, 1}`), persist the best trained pipeline, and validate it against all 50 external test cases in `aiml_edtech_tests.json`.

---

## 3. Objectives

- Inspect, validate, and clean all three official datasets inside an isolated project directory.
- Perform comprehensive EDA covering interaction distributions, popularity, subjects, content types, engagement scores, activity trends, and matrix sparsity.
- Construct a canonical user-item interaction matrix and quantify sparsity.
- Build and compare a **Popularity-Based Baseline** and **User-User Collaborative Filtering** (cosine similarity with popularity fallback for cold-start/insufficient-history users).
- Fix the broken `Hit Rate@5 = 0.0` evaluation with a proper **per-user holdout split**, zero train-test overlap assertions, multi-seed robustness checking, and transparent limitation reporting.
- Train, evaluate, compare, and persist a **separate Student At-Risk classification pipeline** and run all 50 official JSON test cases honestly.
- Deliver reproducible Jupyter notebooks, automated `pytest` tests, and an interactive 10-section Streamlit dashboard.

---

## 4. Dataset Description

### 4.1 `aiml_student_performance.csv`
- **Dimensions:** `1,000` rows × `16` columns (matches expected)
- **Missing values:** `0` | **Exact duplicate rows:** `0` | **Unique `student_id`:** `1,000`
- **Target column:** `label_at_risk` — `0`: **850 (85.0%)**, `1`: **150 (15.0%)**
- **Categorical columns:** `grade` (8 levels), `subject` (10 subjects), `device` (`Mobile`: 511, `Tablet`: 248, `Desktop`: 241)
- **Numeric columns:** `pre_test_score`, `post_test_score`, `score_improvement`, `lessons_completed`, `total_lessons` (constant `40`), `completion_pct`, `avg_time_per_lesson_mins`, `quiz_attempts`, `best_quiz_score`, `streak_days`, `platform_sessions`
- **Key data quality findings:**
  - `score_improvement == post_test_score - pre_test_score` holds for **1,000/1,000** rows.
  - `completion_pct` matches `lessons_completed / total_lessons * 100` for only **28/1,000** rows. Rather than silently overwriting the raw field, both `completion_pct` and an engineered `computed_completion_pct` feature are preserved.
  - All `150` at-risk records satisfy `post_test_score < 50` and `pre_test_score <= 52` (pearson correlation with `label_at_risk`: `post_test_score = -0.5929`, `pre_test_score = -0.4483`, `score_improvement = -0.3673`).

### 4.2 `aiml_content_engagement.csv`
- **Dimensions:** `600` rows × `13` columns (matches expected)
- **Missing values:** `0` | **Exact duplicate rows:** `0`
- **Unique `engagement_id`:** `600` | **Unique `student_id`:** `459` (all 459 appear in `aiml_student_performance.csv`)
- **Date range:** `2023-01-01` to `2024-12-31`
- **Subjects:** 10 distinct subjects | **Content types:** 6 (`Reading`, `Video`, `Assignment`, `Practice Problem`, `Quiz`, `Live Session`)
- **Item identifier note:** No explicit `content_id` column exists in the raw file, so canonical items are constructed as `content_item = subject | content_type` (`10 × 6 = 60` unique catalog items).
- **Repeated pair:** Exactly **1** repeated `(student_id, content_item)` pair exists (`STU-00205`, `Design Thinking | Reading`: `ENG-00167` on `2023-01-16` with score `0.17` and `ENG-00398` on `2023-09-29` with score `0.22`).

### 4.3 `aiml_edtech_tests.json`
- **Count:** `50` test cases (`ET-TC-001` through `ET-TC-050`), target = `at_risk_prediction`
- **Input schema:** **4** behavioral features only: `lessons_completed`, `avg_time_per_lesson_mins`, `quiz_attempts`, `streak_days`
- **Expected label distribution (`expected_label_at_risk`):** `1`: **30 (60.0%)**, `0`: **20 (40.0%)**
- **Critical schema observation:** The JSON test cases omit `pre_test_score` and `post_test_score` — the primary drivers of `label_at_risk` in `aiml_student_performance.csv` — and carry a 60% positive rate vs 15% in the training dataset.

---

## 5. Data Preprocessing

Implemented cleanly in `src/data_preprocessing.py`:
1. Whitespace stripping across string columns and datetime parsing for `date`.
2. Automated missing-value handling (median for numeric, mode for categorical/date).
3. Exact duplicate row removal (0 removed in both official CSVs).
4. Construction of canonical `content_item = f"{subject} | {content_type}"`.
5. Safe aggregation of repeated `(student_id, content_item)` interactions via `aggregate_interactions()` (mean `engagement_score`, latest `date`, sum `time_spent_mins`, max binary flags), reducing 600 raw events to **599 unique user-item pairs**.
6. Strict zero-leakage train/test splitting in `src/evaluation.py` with explicit set-intersection assertions (`overlap == 0`).

---

## 6. Exploratory Data Analysis

All EDA charts are saved in `visualizations/`:
- `01_student_interaction_distribution.png` — Of 1,000 students in the platform table, 541 have 0 logged engagement events, **342 have 1 interaction**, **94 have 2**, **22 have 3**, and **1 has 4** (**117 eval-eligible users with ≥2 interactions**).
- `02_content_popularity_analysis.png` — Interaction counts across the 60 catalog items range from **4** (least popular) to **17** (most popular), averaging **9.983** interactions per item.
- `03_subject_wise_analysis.png` — Balanced coverage across all 10 subjects (`48` to `69` interactions each), led by Mathematics and Data Science (`69` each).
- `04_content_type_analysis.png` — Balanced distribution across 6 formats (`Reading`: 107, `Video`: 107, `Assignment`: 101, `Practice Problem`: 99, `Quiz`: 96, `Live Session`: 90); mean completion rate is `68.5%`, like rate `33.2%`, replay rate `27.8%`, notes-taken rate `32.5%`.
- `05_engagement_score_distribution.png` — Nearly uniform engagement score distribution spanning `0.10` to `1.00` (mean = `0.544`).
- `06_user_activity_analysis.png` — Monthly interaction activity spans evenly across 2023–2024 alongside a 10×6 Subject × Content Type heatmap.
- `07_interaction_matrix_sparsity.png` — Visual spy plot and cell density breakdown.
- `08_student_performance_eda.png` — Risk target distribution, `pre_test_score` vs `post_test_score` separation boundary (`post_test = 50`), and full numeric correlation heatmap.

---

## 7. Interaction Matrix Sparsity

| Metric | Value |
|---|---:|
| Unique Users (Rows) | 459 |
| Unique Content Items (Columns) | 60 |
| Total Matrix Cells | 27,540 |
| Observed Non-Zero Interactions | 599 |
| Empty (Zero) Cells | 26,941 |
| **Sparsity** | **97.82%** |
| **Density** | **2.18%** |
| Avg Interactions per User | 1.305 (max: 4) |
| Avg Interactions per Item | 9.983 (min: 4, max: 17) |
| Eval-Eligible Users (≥2 items) | 117 |

This high sparsity is the central reason why recommendation evaluation requires careful per-user splitting and a popularity fallback mechanism.

---

## 8. Recommendation Algorithms

Both recommenders are implemented as clean, reusable, scikit-learn-style classes in `src/recommendation.py` with strict `.fit(train_df)` and `.recommend(user_id, k=5, exclude_seen=True)` interfaces.

---

## 9. Baseline Model (Popularity-Based Recommendation)

- Ranks all 60 catalog items strictly on **training interactions only** by unique user count (`interaction_count`), breaking ties by `mean_engagement`.
- Excludes items the target user has already interacted with in training data.
- Serves both as the Week 1 baseline and as the cold-start fallback for collaborative filtering.

---

## 10. Collaborative Filtering (User-User Cosine Similarity)

- Builds the `user × item` `engagement_score` matrix strictly from `train_df`.
- Computes pairwise **cosine similarity** across users (`diagonal = 0` to prevent self-recommendation).
- Selects up to top `20` positive-similarity neighbors and scores unseen items via similarity-weighted sum (`sum(sim × engagement_score)`).
- **Cold-start & insufficient-history handling:** Whenever a user is new, has no positive-similarity neighbors, or receives fewer than `k` collaborative candidates, remaining slots are filled seamlessly using the training-only `PopularityRecommender` fallback, tagging each recommendation's `source` as `"collaborative"` or `"popularity_fallback"`.

---

## 11. Evaluation Metrics & Root-Cause Fix for `Hit Rate@5 = 0.0`

### Why previous submissions hit `0.0`
Common pipeline defects that guarantee `Hit Rate@5 = 0.0` on this dataset include:
1. Treating unique `engagement_id` values as item IDs (zero overlap possible between train and test).
2. Using a global random row split that leaves single-interaction users without training context or evaluates users with no ground truth.
3. Mismatched item string formats or failing to exclude seen items properly.

### Our leak-free per-user holdout design
- Aggregated `599` unique `(student_id, content_item)` interactions across `459` users.
- Selected all **`117` eligible users** with `≥ 2` distinct content interactions (`342` single-interaction users kept in training only).
- **Primary split (chronological):** Held out each eligible user's **most recent** interaction (`482` train / `117` test interactions).
- **Leakage assertion:** Verified `0` overlapping `(student_id, content_item)` pairs between `train_df` and `test_df`.
- Computed **Hit Rate@5**, **Precision@5**, **Recall@5**, **NDCG@5**, **Catalog Coverage@5**, and **Fallback Share**.
- Added a **5-seed random holdout robustness check** (seeds `7, 21, 42, 84, 123`) plus the theoretical random expectation (`5 / (60 - avg_train_items) ≈ 0.0850`).

---

## 12. Model Comparison (Recommendation System)

### 12.1 Next-Course Evaluation (`subject`, 10 Real Courses — Zero Invented IDs)

No literal `course_id` column exists in the official CSVs; `subject` (10 courses) is used as the real course-level identifier, with `completed == 1` used to exclude already-completed courses.

- **Learner–Course Interaction Matrix (All Interactions):** `459 learners × 10 courses = 4,590 possible`, **`588` observed**, **`87.19%` sparsity** (`12.81%` density). `459/459` learners share ≥1 course with another learner; `106/459` (23.1%) share ≥2 courses.
- **Learner–Course Interaction Matrix (Completed Only):** `346 learners × 10 courses = 3,460 possible`, **`405` observed**, **`88.29%` sparsity** (`11.71%` density).
- **Neighbor-cap fix:** During validation, `top_n_neighbors=20` on the 10-course matrix caused identical single-course neighbors (`cosine_similarity = 1.0`) to crowd out multi-course neighbors (leaving `0.18%` CF share). Setting `top_n_neighbors=None` raised true User-Based CF share to **`63.27%`** (matching Item-Based CF exactly).

| Cohort | Model | Hit Rate@5 | NDCG@5 | Precision@5 | Recall@5 | Hits | Coverage@5 | CF Share | Fallback | Random HR@5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All Courses (`n=110`) | **Popularity Baseline** | **0.5909** | 0.3307 | **0.1182** | **0.5909** | 65/110 | 70.0% | 0.00% | 0.00% | 0.5664 |
| All Courses (`n=110`) | User-Based CF (Cosine) | 0.5545 | 0.3303 | 0.1109 | 0.5545 | 61/110 | **100.0%** | 63.27% | 36.73% | 0.5664 |
| All Courses (`n=110`) | Item-Based CF (Cosine) | 0.5455 | **0.3316** | 0.1091 | 0.5455 | 60/110 | **100.0%** | 63.27% | 36.73% | 0.5664 |
| Completed Only (`n=55`) | **Popularity Baseline** | **0.6727** | **0.4100** | **0.1345** | **0.6727** | 37/55 | 70.0% | 0.00% | 0.00% | 0.5601 |
| Completed Only (`n=55`) | User-Based CF (Cosine) | 0.6182 | 0.3883 | 0.1236 | 0.6182 | 34/55 | **90.0%** | 13.09% | 86.91% | 0.5601 |
| Completed Only (`n=55`) | Item-Based CF (Cosine) | 0.6182 | 0.3883 | 0.1236 | 0.6182 | 34/55 | **90.0%** | 13.09% | 86.91% | 0.5601 |

> **Important interpretation:** Because recommending 5 out of ~8.9 unseen courses yields a theoretical random `Hit Rate@5 ≈ 0.56`, raw scores around `0.55–0.67` must always be read relative to that random expectation. **Popularity Baseline** beats both CF models on HR@5 (`+0.0245` above random on all courses; `+0.1126` on completed-only), while **User-Based CF** and **Item-Based CF** deliver superior catalog coverage (`100%` / `90%` vs `70%`).

Dedicated output artifacts saved in `reports/`:
- `interaction_matrix_analysis.json`, `learner_course_matrix_sample.csv`, `course_popularity_and_completion.csv`
- `hit_rate_at_5_results.csv`, `ndcg_at_5_results.csv`, `course_recommendation_comparison.csv`, `course_recommendation_evaluation.json`
- New charts: `visualizations/12_course_level_matrix_and_completion.png`, `visualizations/13_course_recommender_comparison.png`

### 12.2 Content-Unit Evaluation (`subject | content_type`, 60 Items, `n = 117` users)

| Model | Hit Rate@5 | Precision@5 | Recall@5 | NDCG@5 | Hits | Catalog Coverage@5 | Fallback Share | Evaluated Users |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity-Based Baseline | 0.0769 | 0.0154 | 0.0769 | **0.0488** | 9/117 | 10.00% (6/60) | 0.00% | 117 |
| User-User Collaborative Filtering | **0.0855** | **0.0171** | **0.0855** | 0.0456 | 10/117 | **51.67% (31/60)** | 80.51% | 117 |

### 5-Seed Random Holdout Robustness

| Metric | Popularity Baseline | User-User CF | Random Expectation |
|---|---:|---:|---:|
| Mean Hit Rate@5 ± Std | `0.0804 ± 0.0293` | `0.0786 ± 0.0273` | `~0.0850` |
| Mean NDCG@5 | `0.0487` | `0.0459` | — |

### Explanation of Performance Differences
- **Accuracy parity at extreme sparsity:** Because the synthetic engagement matrix is `97.82%` sparse with nearly uniform item sampling, neither popularity nor cosine-similarity CF has strong co-occurrence signals — both legitimately track near the theoretical random baseline (`~8.5%`).
- **Diversity advantage of CF:** Popularity recommends only **6 of 60 items (10.0% coverage)** across all 117 users, whereas User-User CF recommends **31 of 60 items (51.67% coverage)** — over **5× higher catalog diversity** — while gracefully invoking fallback for `80.51%` of slots where neighbor overlap is absent.
- **Ranking order (NDCG@5):** Popularity slightly edges CF on NDCG@5 (`0.0488` vs `0.0456`) because hits from the popularity list tend to land slightly higher in ranks 1–3, while CF surfaces a broader tail of personalized items.

---

## 13. Student At-Risk Prediction (Separate ML Module)

Implemented independently in `src/risk_prediction.py`:
- **Feature engineering:** `computed_completion_pct`, `score_ratio`, `study_time_total_mins`, `engagement_intensity`, `quiz_efficiency` (alongside raw features; `student_id` and constant `total_lessons` excluded).
- **Preprocessing:** `ColumnTransformer` with `StandardScaler` on numeric features and `OneHotEncoder(handle_unknown="ignore")` on `grade`, `subject`, and `device`.
- **Split:** Stratified 80/20 split (`800` train / `200` test; `30` positive / `170` negative in test).
- **Validation:** 5-fold Stratified Cross-Validation F1 + holdout test metrics.

### Classifier Comparison (`n_test = 200`)

| Model | CV F1 (5-fold) | CV F1 Std | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (Best)** | **0.8132** | 0.0323 | **0.9550** | 0.7692 | **1.0000** | **0.8696** | 0.9818 |
| Decision Tree | 0.7861 | 0.0545 | 0.9550 | 0.7838 | 0.9667 | 0.8657 | 0.9611 |
| Logistic Regression | 0.7481 | 0.0369 | 0.9350 | 0.7073 | 0.9667 | 0.8169 | 0.9724 |
| Gradient Boosting | 0.7485 | 0.0646 | 0.9350 | 0.7576 | 0.8333 | 0.7937 | **0.9824** |
| SVM (RBF, calibrated) | 0.6093 | 0.0777 | 0.9150 | **0.8095** | 0.5667 | 0.6667 | 0.9690 |

- **Selected Model Confusion Matrix (`Random Forest`):**
  - True Negatives: `161` | False Positives: `9`
  - False Negatives: **`0`** | True Positives: **`30`**
- **Top Predictive Features:** `post_test_score` (`0.4896`), `pre_test_score` (`0.1920`), `score_improvement` (`0.1203`), `score_ratio` (`0.0641`).
- **Persistence:** Saved to `models/best_risk_model.joblib` with metadata in `models/risk_model_metadata.json` and reusable `predict_student_risk()` helper.

---

## 14. Results — Official JSON Test Cases & Limitations

### 14.1 Evaluation on All 50 Cases (`aiml_edtech_tests.json`)

Every prediction was produced genuinely by the trained scikit-learn model(s) — zero hardcoded outputs. Full per-case table saved at `reports/json_test_results.csv`.

| Model Evaluated | Passed / Total | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---|
| Full Random Forest (training-median imputation) | `20 / 50` | `0.4000` | `0.0000` | `0.0000` | `0.0000` | `[[20, 0], [30, 0]]` |
| Companion 4-Feature Random Forest | `27 / 50` | `0.5400` | `0.7692` | `0.3333` | `0.4651` | `[[17, 3], [20, 10]]` |

- **Why full model scored 40%:** When `pre_test_score` and `post_test_score` are absent from the JSON inputs, training medians (`50.0` and `66.0`) are imputed. Because `post_test_score = 66.0` is safely above the `< 50` risk threshold, the model legitimately predicts `0` for all 50 rows, passing all 20 negative cases and failing the 30 positive cases.
- **Why companion 4-feature model scored 54%:** Even trained directly on the 4 supplied behavioral features (`lessons_completed`, `avg_time_per_lesson_mins`, `quiz_attempts`, `streak_days`), those features have near-zero correlation (`|r| < 0.04`) with `label_at_risk` in `aiml_student_performance.csv` (holdout F1 = `0.2529`).
- **Failed case counts:** Full model failed **30** cases (all 30 positive IDs listed in `reports/json_test_summary.json`); companion 4-feature model failed **23** cases.

### 14.2 Limitations & Recommendations for Production
1. **Recommendation sparsity (97.82%):** Collecting denser interaction logs and explicit content IDs/metadata (enabling content-based or hybrid filtering) would meaningfully raise Hit Rate@5 above the uniform-sampling baseline.
2. **Small evaluation cohort (`n = 117`):** Each additional hit changes Hit Rate@5 by `±0.85%`. Multi-seed reporting is essential for honest interpretation.
3. **JSON test schema mismatch:** Aligning the evaluation schema in production so inference receives `pre_test_score` and `post_test_score` (or training on matched behavioral labels) would resolve the external test discrepancy.

### 14.3 Verification Summary
- End-to-end pipeline (`run_pipeline.py`) executed cleanly with zero errors.
- All **10** automated tests (`tests/test_project.py`) passed via `pytest` with **0 warnings** (`14.81s`).
- All **13** visualizations generated and verified in `visualizations/`.
- All **3** Jupyter notebooks generated in `notebooks/` (`01_data_exploration.ipynb`, `02_recommendation_system.ipynb`, `03_student_risk_prediction.ipynb`).
- Existing student at-risk prediction model and 50 JSON test case evaluations remain intact and verified.
- 10-section Streamlit dashboard (`app.py`) syntax-verified and ready to launch via `streamlit run app.py`.
