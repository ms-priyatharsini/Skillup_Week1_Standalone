# SkillUp Learning Platform – EDA + Baseline Model

**SkillUp Week 1 AI/ML Internship (Standalone Project)**  
Repository: `https://github.com/ms-priyatharsini/Skillup_Week1_Standalone.git`

This repository is a completely independent, self-contained project using **only** the three official SkillUp datasets.

---

## Project Structure

```text
SkillUp_Week1_Standalone/
├── data/
│   ├── aiml_student_performance.csv     # 1,000 rows × 16 columns
│   ├── aiml_content_engagement.csv      # 600 rows × 13 columns
│   └── aiml_edtech_tests.json           # 50 test cases
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_recommendation_system.ipynb
│   └── 03_student_risk_prediction.ipynb
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── recommendation.py
│   ├── risk_prediction.py
│   └── evaluation.py
├── models/
│   ├── best_risk_model.joblib
│   ├── risk_model_4feat.joblib
│   └── risk_model_metadata.json
├── visualizations/                      # 13 generated PNG charts
├── reports/
│   ├── project_report.md                # Full formal project report
│   ├── pipeline_summary.json
│   ├── interaction_matrix_analysis.json
│   ├── course_popularity_and_completion.csv
│   ├── learner_course_matrix_sample.csv
│   ├── hit_rate_at_5_results.csv
│   ├── ndcg_at_5_results.csv
│   ├── course_recommendation_comparison.csv
│   ├── course_recommendation_evaluation.json
│   ├── recommendation_comparison.csv
│   ├── recommendation_evaluation.json
│   ├── eval_popularity_per_user.csv
│   ├── eval_cf_per_user.csv
│   ├── risk_model_comparison.csv
│   ├── json_test_results.csv
│   └── json_test_summary.json
├── tests/
│   └── test_project.py
├── app.py                               # 10-section Streamlit dashboard
├── run_pipeline.py                      # End-to-end execution script
├── build_notebooks.py                   # Notebook generator (nbformat)
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Verified Key Results

### 1. Next-Course Recommendation System (Real `subject` Field = 10 Courses)

No literal `course_id` column exists in the official CSVs; **no synthetic IDs were invented**. Both course-level (`subject`, 10 courses) and finer content-unit (`subject | content_type`, 60 units) evaluations exclude completed/seen courses strictly on training data with zero leakage.

- **Learner–Course Matrix (All Interactions):** `459 learners × 10 courses` (`588 / 4,590` observed, **87.19% sparsity**, `110` eval-eligible learners with ≥2 courses).
- **Learner–Course Matrix (Completed Only):** `346 learners × 10 courses` (`405 / 3,460` observed, **88.29% sparsity**, `55` eval-eligible learners with ≥2 completed courses).
- **Content-Unit Matrix (60 items):** `459 users × 60 items` (`599 / 27,540` observed, **97.82% sparsity**, `117` eval-eligible users).

| Granularity / Cohort | Model | Hit Rate@5 | NDCG@5 | Hits | Coverage@5 | CF Share | Random HR@5 |
|---|---|---:|---:|---:|---:|---:|---:|
| All Courses (`subject`, n=110) | **Popularity Baseline** | **0.5909** | 0.3307 | 65/110 | 70.0% | 0.00% | 0.5664 |
| All Courses (`subject`, n=110) | User-Based CF (Cosine) | 0.5545 | 0.3303 | 61/110 | **100.0%** | 63.27% | 0.5664 |
| All Courses (`subject`, n=110) | Item-Based CF (Cosine) | 0.5455 | **0.3316** | 60/110 | **100.0%** | 63.27% | 0.5664 |
| Completed Only (`n=55`) | **Popularity Baseline** | **0.6727** | **0.4100** | 37/55 | 70.0% | 0.00% | 0.5601 |
| Completed Only (`n=55`) | User-Based CF (Cosine) | 0.6182 | 0.3883 | 34/55 | **90.0%** | 13.09% | 0.5601 |
| Completed Only (`n=55`) | Item-Based CF (Cosine) | 0.6182 | 0.3883 | 34/55 | **90.0%** | 13.09% | 0.5601 |
| Content Unit (`60 items`, n=117) | Popularity Baseline | 0.0769 | **0.0488** | 9/117 | 10.0% | 0.00% | 0.0850 |
| Content Unit (`60 items`, n=117) | User-Based CF (Cosine) | **0.0855** | 0.0456 | 10/117 | **51.67%** | 19.49% | 0.0850 |

- **5-Seed Random Holdout (Content-Unit, 60 items):** Popularity `0.0804 ± 0.0293` | User-Based CF `0.0786 ± 0.0273` | Theoretical random `HR@5 ≈ 0.0850`.
- **Neighbor-cap fix:** Setting `top_n_neighbors=None` for the 10-course catalog prevented identical single-course neighbors (`sim = 1.0`) from masking multi-course neighbors, raising true User-Based CF share from `0.18%` to `63.27%` (matching Item-Based CF).

### 2. Student At-Risk Prediction (Stratified 80/20 Split, `n_test = 200`, 5-fold CV)

| Model | CV F1 (5-fold) | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest (Selected)** | **0.8132** | **0.9550** | 0.7692 | **1.0000** | **0.8696** | 0.9818 |
| Decision Tree | 0.7861 | 0.9550 | 0.7838 | 0.9667 | 0.8657 | 0.9611 |
| Logistic Regression | 0.7481 | 0.9350 | 0.7073 | 0.9667 | 0.8169 | 0.9724 |
| Gradient Boosting | 0.7485 | 0.9350 | 0.7576 | 0.8333 | 0.7937 | **0.9824** |
| SVM (RBF, calibrated) | 0.6093 | 0.9150 | **0.8095** | 0.5667 | 0.6667 | 0.9690 |

- Best model confusion matrix: `[[161, 9], [0, 30]]` (zero false negatives on the holdout test set).

### 3. Official JSON Test Suite (`aiml_edtech_tests.json`, 50 cases)

- **Schema note:** The JSON file provides only 4 behavioral features (`lessons_completed`, `avg_time_per_lesson_mins`, `quiz_attempts`, `streak_days`) and omits `pre_test_score`/`post_test_score`, with a 60% positive label rate (vs 15% in the training CSV). No labels are hardcoded.
- **Full Random Forest (training-median imputation):** `20/50` passed (`40.0%` accuracy).
- **Companion 4-Feature Random Forest:** `27/50` passed (`54.0%` accuracy, Precision `0.7692`, Recall `0.3333`, F1 `0.4651`).

---

## Quickstart

```bash
# 1. Navigate inside the standalone project folder
cd SkillUp_Week1_Standalone

# 2. Install dependencies (if using a fresh environment)
pip install -r requirements.txt

# 3. Run the complete end-to-end pipeline
python run_pipeline.py

# 4. Run automated verification tests
pytest tests/test_project.py -v

# 5. Launch the Streamlit dashboard
streamlit run app.py
```

See [reports/project_report.md](reports/project_report.md) for the complete technical report.

---

## Week 3 Milestone — Hybrid Recommendation System

A separate, non-destructive Week 3 implementation lives inside [week3/](week3/) using **only** the real `2023–2024` datasets (no fabricated 400-course catalogue or synthetic metadata).

- **Modules:** `week3/collaborative_filtering.py` (`PopularityBaseline`, `ItemItemCF`, `UserUserCF`), `week3/content_based.py` (`subject`, `content_type`, `difficulty_rating`, optional `grade`), `week3/hybrid_recommendation.py` (configurable weighted blend + fallback + `recommend_top5()`), `week3/evaluation.py`.
- **Tests:** `tests/test_week3.py` — **18/18 total tests passing** (10 Week 1 + 8 Week 3).
- **Documentation & Report:** [week3/README.md](week3/README.md) and [week3/reports/week3_evaluation_report.md](week3/reports/week3_evaluation_report.md).

```bash
python -m week3.run_week3
pytest tests -v
```
