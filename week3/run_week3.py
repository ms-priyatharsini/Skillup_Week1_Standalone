"""End-to-end runner for SkillUp Week 3 Hybrid Recommendation System."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

WEEK3_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEEK3_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from week3.evaluation import DATA_DIR, run_week3_evaluation


def main() -> None:
    ce_df = pd.read_csv(DATA_DIR / "aiml_content_engagement.csv")
    sp_df = pd.read_csv(DATA_DIR / "aiml_student_performance.csv")

    print("=== Running Week 3 Hybrid Recommendation Evaluation (Actual Data Only) ===")
    out = run_week3_evaluation(ce_df, sp_df=sp_df, k=5, save_outputs=True)
    s = out["summary"]

    print("\nData Scope:", s["data_scope"])
    print("Per-User Split Info:", s["per_user_split_info"])
    print("Global Chrono Split Info:", s["global_chrono_split_info"])
    print("Best Validation Weights:", s["best_validation_weights"])
    print("3-Way Per-User Audit:", s["per_user_3way_feasibility_audit"])

    print("\n=== Model Comparison ===")
    print(out["comparison_df"].to_string(index=False))

    print("\n=== Hybrid Weight Tuning Grid ===")
    print(out["tuning_df"].to_string(index=False))

    print("\n=== Sample Top-5 Recommendations (Hybrid 70/30) ===")
    print(out["sample_df"].to_string(index=False))


if __name__ == "__main__":
    main()
