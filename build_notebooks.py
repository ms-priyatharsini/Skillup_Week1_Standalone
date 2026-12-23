"""Generate the three official SkillUp Week 1 Jupyter notebooks via nbformat."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def save_nb(cells: list, filename: str) -> Path:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.13"}
    out = NOTEBOOKS_DIR / filename
    with out.open("w", encoding="utf-8") as fh:
        nbf.write(nb, fh)
    return out


def build_nb1() -> Path:
    cells = [
        md("""
# 01 – Data Exploration & Preprocessing
**Project:** SkillUp Learning Platform – EDA + Baseline Model (Week 1 Standalone)

Inspects all three official datasets, validates schemas, handles missing values & duplicates, constructs the `459 × 60` user-item interaction matrix, analyzes matrix sparsity, and saves publication-quality EDA visualizations in `../visualizations/`.
"""),
        code("""
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    load_student_performance, load_content_engagement, load_json_tests,
    inspect_dataframe, clean_student_performance, clean_content_engagement,
    aggregate_interactions, build_interaction_matrix, generate_eda_visualizations,
)
"""),
        md("## 1. Load & Inspect Official Datasets"),
        code("""
sp_raw = load_student_performance()
ce_raw = load_content_engagement()
json_tests = load_json_tests()

print("Student Performance:", inspect_dataframe(sp_raw, "aiml_student_performance.csv"))
print("Content Engagement :", inspect_dataframe(ce_raw, "aiml_content_engagement.csv"))
print("JSON Test Cases    :", len(json_tests))
display(sp_raw.head())
display(ce_raw.head())
"""),
        md("## 2. Data Cleaning & Quality Audit"),
        code("""
sp_clean, sp_report = clean_student_performance(sp_raw)
ce_clean, ce_report = clean_content_engagement(ce_raw)

print("Student Performance Report:", sp_report)
print("Content Engagement Report :", ce_report)
"""),
        md("""
### Key Findings
- **Zero missing values** and **zero exact row duplicates** across both CSV datasets.
- **Data quality anomaly:** `completion_pct` matches `lessons_completed / total_lessons * 100` for only `28/1000` rows, whereas `score_improvement == post_test_score - pre_test_score` matches for all `1000/1000` rows.
- **Constructed item ID:** `aiml_content_engagement.csv` lacks an explicit `content_id` column, so canonical items are constructed as `subject | content_type` (`10 × 6 = 60` catalog items).
- **Repeated interaction:** `STU-00205` interacted twice with `Design Thinking | Reading` (`ENG-00167`, `ENG-00398`), which is safely aggregated by mean `engagement_score`.
"""),
        md("## 3. User-Item Interaction Matrix & Sparsity"),
        code("""
ce_agg = aggregate_interactions(ce_clean)
ui_matrix, sparsity_stats = build_interaction_matrix(ce_agg)
print("Interaction Matrix Sparsity Stats:")
for k, v in sparsity_stats.items():
    print(f"  {k}: {v}")
display(ui_matrix.iloc[:10, :6].round(2))
"""),
        md("## 4. Generate & Save All EDA Visualizations"),
        code("""
saved = generate_eda_visualizations(sp_clean, ce_clean, ui_matrix)
print(f"Saved {len(saved)} charts:")
for path in saved:
    print(" -", Path(path).name)
"""),
        md("## 5. Summary Distributions"),
        code("""
display(ce_clean.groupby("subject")["engagement_score"].agg(["count", "mean", "median"]).sort_values("count", ascending=False))
display(ce_clean.groupby("content_type")[["time_spent_mins", "completed", "liked", "engagement_score"]].mean().round(3))
"""),
    ]
    return save_nb(cells, "01_data_exploration.ipynb")


def build_nb2() -> Path:
    cells = [
        md("""
# 02 – Recommendation System (Popularity Baseline & User-User CF)
**Project:** SkillUp Learning Platform – EDA + Baseline Model (Week 1 Standalone)

Implements and evaluates:
1. **Popularity-Based Baseline** (ranked strictly on training data)
2. **User-User Collaborative Filtering** (cosine similarity + popularity fallback)
3. **Leak-Free Per-User Evaluation** fixing the previous `Hit Rate@5 = 0.0` issue.
"""),
        code("""
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import load_content_engagement, clean_content_engagement
from src.evaluation import per_user_train_test_split, run_recommendation_evaluation
from src.recommendation import PopularityRecommender, UserUserCFRecommender
"""),
        md("## 1. Load Cleaned Engagement Data & Run Per-User Split"),
        code("""
ce_clean, ce_report = clean_content_engagement(load_content_engagement())
train_df, test_df, split_info = per_user_train_test_split(
    ce_clean, min_interactions=2, test_strategy="latest", random_state=42
)
print("Split Info:", split_info)
"""),
        md("## 2. Popularity-Based Baseline (Training Data Only)"),
        code("""
pop_model = PopularityRecommender(score_mode="count").fit(train_df)
sample_user = test_df["student_id"].iloc[0]
print(f"Sample user: {sample_user}")
print("Seen in train:", sorted(train_df.loc[train_df["student_id"] == sample_user, "content_item"].tolist()))
display(pd.DataFrame(pop_model.recommend(sample_user, k=5, exclude_seen=True)))
"""),
        md("## 3. User-User Collaborative Filtering (Cosine Similarity + Fallback)"),
        code("""
cf_model = UserUserCFRecommender(min_interactions=1, top_n_neighbors=20, score_mode="weighted_sum").fit(train_df)
print("Personalized Top-5 Recommendations:")
display(pd.DataFrame(cf_model.recommend(sample_user, k=5, exclude_seen=True)))
print("Top Similar Users:")
display(pd.DataFrame(cf_model.get_similar_users(sample_user, top_n=5)))

print("Cold-Start Fallback Verification:")
display(pd.DataFrame(cf_model.recommend("STU-COLD-99999", k=5, exclude_seen=True)))
"""),
        md("## 4. Full Leak-Free Evaluation & 5-Seed Robustness Check"),
        code("""
results = run_recommendation_evaluation(ce_clean, k=5, test_strategy="latest", random_state=42, save_outputs=True)
print("=== Model Comparison (Chronological Holdout) ===")
display(results["comparison_df"])
print("=== 5-Seed Random Holdout Robustness ===")
print(results["robustness_5seed"])
print("=== Evaluation Limitations ===")
for lim in results["limitations"]:
    print(" -", lim)
"""),
    ]
    return save_nb(cells, "02_recommendation_system.ipynb")


def build_nb3() -> Path:
    cells = [
        md("""
# 03 – Student At-Risk Prediction & Official JSON Test Suite
**Project:** SkillUp Learning Platform – EDA + Baseline Model (Week 1 Standalone)

**Separate ML module** using `aiml_student_performance.csv` for binary classification (`label_at_risk`) and evaluating all 50 official test cases in `aiml_edtech_tests.json` without any hardcoding.
"""),
        code("""
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import load_student_performance, clean_student_performance, load_json_tests
from src.risk_prediction import (
    train_and_evaluate_risk_models,
    predict_student_risk,
    evaluate_json_tests,
)
"""),
        md("## 1. Load & Inspect Target Balance"),
        code("""
sp_clean, sp_report = clean_student_performance(load_student_performance())
print("Cleaning Report:", sp_report)
display(sp_clean["label_at_risk"].value_counts().rename({0: "Not At Risk (0)", 1: "At Risk (1)"}))
"""),
        md("## 2. Feature Engineering, Stratified Split & 5-Model Comparison"),
        code("""
trained = train_and_evaluate_risk_models(sp_clean, test_size=0.2, random_state=42, save_outputs=True)
display(trained["comparison_df"])
print("Best Model:", trained["metadata"]["best_model_name"])
print("Confusion Matrix:\n", trained["confusion_matrix"])
print("\nTop 10 Features:")
display(pd.DataFrame(trained["metadata"]["feature_importance_top15"]).head(10))
"""),
        md("## 3. Reusable Single-Student Prediction Function"),
        code("""
sample_pred = predict_student_risk({
    "grade": "Grade 8",
    "subject": "Physics",
    "device": "Mobile",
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
}, model_bundle=trained["bundle"])
print(sample_pred)
"""),
        md("## 4. Evaluation on All 50 Official JSON Test Cases (`aiml_edtech_tests.json`)"),
        code("""
json_tests = load_json_tests()
je = evaluate_json_tests(
    json_tests=json_tests,
    model_bundle=trained["bundle"],
    bundle_4feat=trained["bundle_4feat"],
    save_outputs=True,
)
print("Schema Note:", je["schema_note"])
print("\nFull Model Summary (training-median imputation):", je["full_model_summary"])
print("4-Feature Companion Model Summary:", je["companion_4feat_summary"])
print(f"\nFailed IDs (Full Model, n={len(je['full_model_failed_ids'])}):", je["full_model_failed_ids"])
display(je["results_df"].head(15))
"""),
    ]
    return save_nb(cells, "03_student_risk_prediction.ipynb")


def main() -> None:
    paths = [build_nb1(), build_nb2(), build_nb3()]
    for p in paths:
        print("Created notebook:", p)


if __name__ == "__main__":
    main()
