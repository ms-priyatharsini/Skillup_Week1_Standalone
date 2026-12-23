"""End-to-end pipeline runner for SkillUp Week 1 Standalone project.

Executes:
1. Data loading, inspection, and cleaning for all 3 official datasets
2. User-item interaction matrix construction & sparsity analysis
3. All EDA visualizations saved to visualizations/
4. Leak-free recommendation evaluation (Popularity vs User-User CF)
5. Student at-risk classification model training, comparison & persistence
6. Evaluation of all 50 official JSON test cases (no hardcoding)
7. Saves consolidated summary JSON to reports/pipeline_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    REPORTS_DIR,
    aggregate_interactions,
    build_interaction_matrix,
    clean_content_engagement,
    clean_student_performance,
    ensure_directories,
    generate_eda_visualizations,
    inspect_dataframe,
    load_content_engagement,
    load_json_tests,
    load_student_performance,
)
from src.evaluation import run_course_level_evaluation, run_recommendation_evaluation
from src.risk_prediction import evaluate_json_tests, train_and_evaluate_risk_models


def main() -> None:
    ensure_directories()

    print("=== 1. Loading & Inspecting Official Datasets ===")
    sp_raw = load_student_performance()
    ce_raw = load_content_engagement()
    json_tests = load_json_tests()

    sp_inspect = inspect_dataframe(sp_raw, "aiml_student_performance.csv")
    ce_inspect = inspect_dataframe(ce_raw, "aiml_content_engagement.csv")

    print(f"Student Performance: {sp_inspect['rows']} rows x {sp_inspect['columns']} cols | Missing: {sp_inspect['missing_values_total']} | Dups: {sp_inspect['exact_duplicate_rows']}")
    print(f"Content Engagement : {ce_inspect['rows']} rows x {ce_inspect['columns']} cols | Missing: {ce_inspect['missing_values_total']} | Dups: {ce_inspect['exact_duplicate_rows']}")
    print(f"JSON Test Cases    : {len(json_tests)} cases")

    print("\n=== 2. Cleaning & Preprocessing ===")
    sp_clean, sp_report = clean_student_performance(sp_raw)
    ce_clean, ce_report = clean_content_engagement(ce_raw)
    ce_agg = aggregate_interactions(ce_clean)
    user_item_matrix, sparsity_stats = build_interaction_matrix(ce_agg)

    print(f"Unique content items (subject | content_type): {ce_report['unique_content_items']}")
    print(f"Duplicate (student_id, content_item) pairs   : {ce_report['duplicate_user_item_interactions']}")
    print(f"Interaction Matrix: {sparsity_stats['n_users']} users x {sparsity_stats['n_items']} items | "
          f"Sparsity: {sparsity_stats['sparsity_pct']}% | Density: {sparsity_stats['density_pct']}%")
    print(f"Eligible users (>=2 interactions): {sparsity_stats['eligible_users_ge2']}")

    print("\n=== 3. Generating EDA Visualizations ===")
    saved_charts = generate_eda_visualizations(sp_clean, ce_clean, user_item_matrix)
    print(f"Saved {len(saved_charts)} EDA charts to visualizations/")

    print("\n=== 4. Running Leak-Free Recommendation Evaluation ===")
    rec_results = run_recommendation_evaluation(ce_clean, k=5, test_strategy="latest", random_state=42, save_outputs=True)
    print(rec_results["comparison_df"].to_string(index=False))
    print(f"5-seed random holdout HR@5: "
          f"Popularity = {rec_results['robustness_5seed']['pop_hr_mean']:.4f} ± {rec_results['robustness_5seed']['pop_hr_std']:.4f} | "
          f"CF = {rec_results['robustness_5seed']['cf_hr_mean']:.4f} ± {rec_results['robustness_5seed']['cf_hr_std']:.4f} | "
          f"Random ≈ {rec_results['robustness_5seed']['expected_random_hit_rate@5']:.4f}")

    print("\n=== 4b. Running Course-Level Next-Course Evaluation (subject = 10 real courses) ===")
    course_results = run_course_level_evaluation(ce_clean, k=5, test_strategy="latest", random_state=42, save_outputs=True)
    ca = course_results["matrix_analysis"]["course_all_interactions"]
    cc = course_results["matrix_analysis"]["course_completed_only"]
    print(f"Course Matrix (All)      : {ca['n_learners']} learners x {ca['n_courses']} courses | "
          f"Observed: {ca['observed_interactions']}/{ca['possible_interactions']} | Sparsity: {ca['sparsity_pct']}%")
    print(f"Course Matrix (Completed): {cc['n_learners']} learners x {cc['n_courses']} courses | "
          f"Observed: {cc['observed_interactions']}/{cc['possible_interactions']} | Sparsity: {cc['sparsity_pct']}%")
    print(course_results["comparison_df"].to_string(index=False))

    print("\n=== 5. Training Student At-Risk Prediction Models ===")
    risk_results = train_and_evaluate_risk_models(sp_clean, test_size=0.2, random_state=42, save_outputs=True)
    print(risk_results["comparison_df"].to_string(index=False))
    print(f"Best model selected: {risk_results['metadata']['best_model_name']}")
    print(f"Best model confusion matrix:\n{risk_results['confusion_matrix']}")
    print(f"4-feature companion metrics: {risk_results['metadata']['companion_4feat_model_metrics']}")

    print("\n=== 6. Evaluating All 50 Official JSON Test Cases ===")
    json_eval = evaluate_json_tests(
        json_tests=json_tests,
        model_bundle=risk_results["bundle"],
        bundle_4feat=risk_results["bundle_4feat"],
        save_outputs=True,
    )
    print("Full model (imputed missing features):", json_eval["full_model_summary"])
    print("4-feature companion model           :", json_eval["companion_4feat_summary"])
    print(f"Failed IDs (full model, n={len(json_eval['full_model_failed_ids'])}):", json_eval["full_model_failed_ids"][:10], "..." if len(json_eval["full_model_failed_ids"]) > 10 else "")

    summary = {
        "datasets": {
            "student_performance": {"inspection": sp_inspect, "cleaning_report": sp_report},
            "content_engagement": {"inspection": ce_inspect, "cleaning_report": ce_report},
            "json_tests": {"count": len(json_tests)},
        },
        "interaction_matrix_sparsity": sparsity_stats,
        "eda_charts": [Path(p).name for p in saved_charts],
        "recommendation": {
            "split_info": rec_results["split_info"],
            "popularity_metrics": rec_results["popularity_metrics"],
            "cf_metrics": rec_results["cf_metrics"],
            "robustness_5seed": rec_results["robustness_5seed"],
            "limitations": rec_results["limitations"],
        },
        "course_level_recommendation": {
            "matrix_analysis": course_results["matrix_analysis"],
            "all_interactions_cohort": course_results["all_interactions_cohort"],
            "completed_only_cohort": course_results["completed_only_cohort"],
            "limitations": course_results["limitations"],
        },
        "risk_prediction": risk_results["metadata"],
        "json_tests_evaluation": {
            "schema_note": json_eval["schema_note"],
            "full_model_summary": json_eval["full_model_summary"],
            "companion_4feat_summary": json_eval["companion_4feat_summary"],
            "full_model_failed_count": len(json_eval["full_model_failed_ids"]),
            "companion_4feat_failed_count": len(json_eval["companion_4feat_failed_ids"]),
        },
    }
    summary_path = REPORTS_DIR / "pipeline_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSaved complete summary to {summary_path}")


if __name__ == "__main__":
    main()
