# SkillUp Week 3 — Hybrid Recommendation System

Separate, self-contained **Week 3 Milestone** implementation inside `SkillUp_Week1_Standalone/week3/`.  
All **Week 1** files, notebooks, models, reports, and tests remain **100% preserved and passing**.

> **Real-Data Constraint:** This implementation uses **ONLY** `data/aiml_content_engagement.csv` (`2023-01-01` → `2024-12-31`, 600 events / 599 unique pairs) and optional genuine `grade` metadata from `data/aiml_student_performance.csv`. No 400-course catalogue, fake `course_id`, invented categories, skills, or levels were created.

---

## Architecture

```text
week3/
├── __init__.py
├── collaborative_filtering.py   # PopularityBaseline, ItemItemCF, UserUserCF (cosine)
├── content_based.py             # ContentBasedRecommender (subject, content_type, difficulty_rating, optional grade)
├── hybrid_recommendation.py     # HybridRecommender (configurable CF/CB weights + fallbacks + recommend_top5)
├── evaluation.py                # Leak-free chronological evaluation, weight tuning & charts
├── run_week3.py                 # End-to-end runner
├── README.md
├── reports/
│   ├── week3_evaluation_report.md
│   ├── week3_metrics_summary.json
│   ├── week3_model_comparison.csv
│   ├── week3_weight_tuning.csv
│   └── week3_sample_recommendations.csv
└── visualizations/
    ├── w3_content_feature_matrix.png
    ├── w3_model_comparison_per_user.png
    ├── w3_hybrid_weight_tuning.png
    └── w3_global_chronological_eval.png
```

---

## Methodology

1. **Data Preparation:** Uses `student_id` as user ID and `subject | content_type` (10 learning categories × 6 formats = **60 real units**) as item ID. Builds a genuine composite `interaction_strength` from `engagement_score` (0.65), `completed` (0.15), `replayed` (0.08), `liked` (0.07), and `notes_taken` (0.05).
2. **Collaborative Filtering:** Item-Item cosine similarity on the sparse training matrix (`459 × 60`, **97.82% sparsity**) plus User-User CF companion and Popularity fallback.
3. **Content-Based Filtering:** Encodes genuine `subject`, `content_type`, and training-only mean `difficulty_rating` (plus optional genuine `grade` profile). Scores unseen/new items via cosine similarity against engagement-weighted learner profiles.
4. **Hybrid Model:** Per-user min-max normalized weighted blend (`alpha * CF + (1 - alpha) * CB`), starting from `70/30` and tuned on validation data (`20% CF / 80% CB` performed best on validation). Falls back to Content-Based (if warm without CF overlap) or Popularity (if cold-start or invalid ID).
5. **Completed-Content Exclusion:** Excludes `completed == 1` and training-seen units from recommendations.

---

## Key Verified Results

### Per-User Chronological Leave-Last-Out (`n = 117`, zero overlap, random `HR@5 ≈ 0.0850`)

| Model | Hit Rate@5 | NDCG@5 | Precision@5 | Recall@5 | Coverage@5 | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| Popularity Baseline | 0.0769 | 0.0488 | 0.0154 | 0.0769 | 10.00% | 0.00% |
| Item-Item CF (Cosine) | 0.0855 | 0.0467 | 0.0171 | 0.0855 | 51.67% | 80.00% |
| User-User CF (Cosine) | 0.0855 | 0.0478 | 0.0171 | 0.0855 | 51.67% | 80.00% |
| **Content-Based (`subj+type+diff`)** | **0.0855** | **0.0526** | **0.0171** | **0.0855** | **100.00%** | 0.00% |
| Hybrid (`70/30` initial) | 0.0598 | 0.0339 | 0.0120 | 0.0598 | 100.00% | 0.00% |
| Hybrid (`20/80` val-tuned) | **0.0855** | **0.0526** | **0.0171** | **0.0855** | **100.00%** | 0.00% |

### Global Chronological Test Split (`2024-09-11` → `2024-12-31`, `n = 83`, 62/66 cold-start)

| Model | All HR@5 (`n=83`) | All NDCG@5 | Warm HR@5 (`n=21`) | Warm NDCG@5 |
|---|---:|---:|---:|---:|
| Popularity Baseline | 0.0964 | 0.0536 | 0.0000 | 0.0000 |
| **Item-Item CF (Cosine)** | **0.1325** | **0.0740** | **0.1429** | **0.0806** |
| Content-Based | 0.1205 | 0.0659 | 0.0952 | 0.0485 |
| Hybrid (`70/30` initial) | 0.1084 | 0.0656 | 0.0476 | 0.0476 |
| Hybrid (`20/80` val-tuned) | 0.1205 | 0.0659 | 0.0952 | 0.0485 |

---

## Assumptions, Limitations & Future Improvements

- **Limitations:** No ~400-course catalogue or `category`/`level`/`skills` metadata exists; `97.82%` sparsity; only **22** learners have `≥3` distinct units (making 3-way per-user evaluation statistically underpowered at `±4.55%` per hit).
- **Future Improvements:** Collect explicit `course_id`, syllabus text/skills, prerequisites, and denser learner histories to unlock TF-IDF/embedding content models, sequential recommenders, and statistically powered A/B testing.

---

## How to Run & Verify

```powershell
cd SkillUp_Week1_Standalone
.\.venv\Scripts\python.exe -m week3.run_week3
.\.venv\Scripts\python.exe -m pytest tests -v
```

See [reports/week3_evaluation_report.md](reports/week3_evaluation_report.md) for the complete Week 3 evaluation report.
