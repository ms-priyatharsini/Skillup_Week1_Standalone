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
├── visualizations/                      # 11 generated PNG charts
├── reports/
│   ├── project_report.md                # Full formal project report
│   ├── pipeline_summary.json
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

### 1. Recommendation System (Leak-Free Chronological Per-User Split, `n = 117` users)

- **Catalog Definition:** `content_item = subject | content_type` (10 subjects × 6 types = **60 unique items**)
- **Interaction Matrix:** `459 users × 60 items` (`599` non-zero interactions, **97.82% sparsity**)
- **Train / Test Overlap:** **0** `(student_id, content_item)` pairs

| Model | Hit Rate@5 | Precision@5 | Recall@5 | NDCG@5 | Hits | Coverage@5 | Fallback Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Popularity-Based Baseline** | **0.0769** | 0.0154 | 0.0769 | **0.0488** | 9/117 | 10.00% | 0.00% |
| **User-User Collaborative Filtering** | **0.0855** | **0.0171** | **0.0855** | 0.0456 | 10/117 | **51.67%** | 80.51% |

- **5-Seed Random Holdout Robustness:** Popularity `0.0804 ± 0.0293` | User-User CF `0.0786 ± 0.0273` | Theoretical random `HR@5 ≈ 0.0850`.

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
