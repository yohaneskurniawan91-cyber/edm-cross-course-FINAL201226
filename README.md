# Exploratory Cross-Course Transfer of Multi-Source Early-Warning Models: A Three-Course Study in Learning Analytics

Official code, leakage-controlled validation pipelines, statistical audit outputs (`Tables 1–25`, `Supplementary Tables S1–S3`), publication-grade 300-DPI figures (`Figs. 1–5`, `Supplementary Figure S1`), variable dictionary, and UU PDP $k$-anonymity compliance routines supporting:

> **Kurniawan, Y., Payong, M. R., Jelatu, S., Jundu, R., Nendi, F., & Pantaleon, K. V. (2026).** *Exploratory Cross-Course Transfer of Multi-Source Early-Warning Models: A Three-Course Study in Learning Analytics.* Universitas Katolik Indonesia Santu Paulus Ruteng, Indonesia.

- **GitHub Repository:** `https://github.com/yohaneskurniawan91-cyber/edm-cross-course-FINAL`
- **Corresponding Author:** Yohanes Kurniawan (`yohaneskurniawan91@gmail.com` | ORCID: `0000-0003-0326-0177`)
- **License:** MIT License

---

## 1. Study Overview & Dataset Scope

This repository implements a leakage-controlled multi-source Learning Analytics (LA) evaluation framework across a **25-credit (SKS)** undergraduate teaching load collected during Odd Semester 2025/2026 in the Department of Elementary School Teacher Education (PGSD), Universitas Katolik Indonesia Santu Paulus Ruteng, spanning **10 parallel classes** (`KLS_01`–`KLS_10`) and **3 distinct courses** ($N = 435$ unique students, zero student overlap across courses):

| Course Code | Course Title (Indonesian Title) | Classes | Credits (SKS) | Sample ($n$) | Semester Cohort | Weighted Grade Risk ($<65.0$) | Uncoupled Exam Risk ($<65.0$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MK_1` | Educational Research (*Penelitian Pendidikan*) | `KLS_01`–`KLS_05` (5) | 3 SKS/class (15 SKS) | 215 | Semester 5 | 21.86% (47/215) | 48.37% (104/215) |
| `MK_2` | Basic Concepts of Elementary Physics (*Konsep Dasar Fisika SD*) | `KLS_06`–`KLS_08` (3) | 2 SKS/class (6 SKS) | 132 | Semester 3 | 35.61% (47/132) | 58.33% (77/132) |
| `MK_3` | Educational Communication (*Komunikasi Pendidikan*) | `KLS_09`–`KLS_10` (2) | 2 SKS/class (4 SKS) | 88 | Semester 1 | 45.45% (40/88) | 65.91% (58/88) |
| **Total** | **Overall Departmental Portfolio** | **10 Classes** | **25 SKS** | **435** | **Sem. 1, 3, 5** | **30.80% (134/435)** | **54.94% (239/435)** |

---

## 2. Core Methodological & Statistical Architecture

1. **Leakage-Controlled Multi-Source Feature Engineering (`Tables 1–2`, `Fig. 1`):**
   - Strictly restricted to pre-Final Exam (pre-UAS) instructional records across 11 sessions (Kaufman et al., 2012).
   - **Formative Assessments (`3` features):** Mid-Term Exam (`mid_exam_score`), mean assignment score (`assignment_avg`), and mean quiz score (`quiz_avg`), standardized inside folds into `mid_exam_z`, `assignment_z`, and `quiz_z` (pooled source-only Z-scores as the primary, deployable regime; within-course Z-scores as the transductive sensitivity analysis. The code's default was within-course; the source-only regime is the primary analysis, and both are reported).
   - **Engagement Index, EI (`4` features; legacy repository label: Edlink Student Engagement Score):** Composite `student_engagement_score` (`0.30 * Interaction + 0.30 * Feedback + 0.40 * Attendance`) and its three institutional sub-components (`ses_interaction_pct`, `ses_feedback_pct`, `ses_attendance_pct`).
   - **LMS Temporal Dynamics & Raw Activity (`5` features):** Inter-access interval irregularity (`access_interval_std_days`), mean assignment submission lead time (`avg_hours_before_deadline`), on-time submission ratio (`on_time_submission_ratio`), login frequency (`lms_login_freq`), and total activity clicks (`lms_total_clicks`).
2. **Hierarchical Within-Program & Cross-Course Validation (`Tables 3–5`, `Figs. 2–3`):**
   - Benchmarked across **Stratified 5-Fold CV**, canonical class-grouped **10-Fold GroupKFold** (`KLS_01`–`KLS_10`, audited via exact two-sided Wilcoxon signed-rank tests), and **Leave-One-Course-Out Cross-Validation (LOCO-CV)**.
   - Compares L2-regularized linear estimators (`LogisticRegression` `C=1.0` / `Ridge` `alpha=1.0`), `RandomForest` (`n_estimators=200`, primary `max_depth=8` plus depth-matched `max_depth=4` equivalence check), and `HistGradientBoosting` (`max_iter=150`, `learning_rate=0.05`, `max_depth=4`, `l2_regularization=1.0`).
   - Prioritizes the **algebraically uncoupled Final Exam failure target** (`final_exam_score < 65.0`, prevalence `61.38%`) alongside continuous Final Exam regression and secondary institutional weighted Final Grade reconstruction (`final_grade < 65.0`, prevalence `31.26%`).
   - Evaluates cross-course differences via **2,000-iteration course-stratified paired bootstrap** 95% confidence intervals and **Holm-Bonferroni** family-wise error rate correction.
3. **Bayesian Prior-Odds Recalibration, Murphy Decomposition & Operational EWS (`Tables 6–8`, `Figs. 4–5`):**
   - Target-label-free Bayesian prior-odds recalibration (Saerens et al., 2002) using training-cohort pooled priors, plus fixed `0.30` and historical departmental summary sensitivity checks.
   - Complete **10-bin Murphy (1973) Brier score decomposition** (`Brier = Reliability − Resolution + Uncertainty + Within-Bin residual`) comparing Within-Course Z vs. Source-Only Z normalization.
   - Operational Early Warning System (EWS) threshold sweep ($\tau \in [0.30, 0.60]$), strictly out-of-sample nested inner-LOCO threshold selection, and descriptive/semi-out-of-sample conjunctive triage evaluation (`mid_exam_z < 0`, `SES < 60.0%`, `access_interval_std_days > 2.5` days).
4. **Out-of-Fold Explainable AI & Covariate-Controlled Observational Modeling (`Tables 9–12`, `Fig. 6`):**
   - Simultaneous domain block and individual predictor out-of-fold permutation importance (`OOF ΔR² ± SD`, 5-Fold CV, 30 repeats), Partial Dependence & Individual Conditional Expectation (ICE $\pm 1\text{ SD}$) curves, $3 \times 3$ Edlink SES $\times$ Access Regularity stratification with Holm-adjusted Welch's $t$-tests, and HC3 covariate-controlled OLS regressions with Variance Inflation Factor (VIF) diagnostics.
5. **Ethics Governance & Indonesia UU PDP Compliance (`Table 13`):**
   - Authorized under Institutional Quality Assurance Governance Charter & Dean's Exemption Decree No. `114/FKIP-UKISPR/IX/2024` (September 18, 2024), complying with Indonesia's Personal Data Protection Law (**UU No. 27 Tahun 2022 / UU PDP**).
   - Non-reversible student pseudonymization (`MHS_001`–`MHS_435`) and 30-cell quasi-identifier $k$-anonymity verification (`course_id × class_id × ses_stratum`, $\min k = 7 \ge 5$).

---

## 3. Repository Structure & Manuscript Mapping

```text
edm-cross-course-edlink-ses/
├── README.md
├── DATA_DICTIONARY.md
├── CITATION.cff
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   └── README.md
├── src/
│   ├── utils.py                                   # Shared preprocessing, Bayes calibration, Murphy Brier, bootstrap & Holm helpers
│   ├── 01_descriptive_and_correlations.py         # Step 1: Table 1 cohort overview & Fig. 1 bivariate correlations
│   ├── 02_hierarchical_cv_benchmarks.py           # Step 2: Table 3 (5-Fold CV & 10-Class GroupKFold) + exact Wilcoxon tests
│   ├── 03_loco_cv_ablations_and_calibration.py    # Step 3: Tables 4–8 (LOCO-CV baselines, ablations, bootstrap/Holm, Murphy, EWS)
│   ├── 04_xai_stratification_and_ols.py           # Step 4: Tables 9–12 & Fig. 6A (OOF XAI permutation, Welch-Holm, HC3 OLS & VIF)
│   ├── 05_privacy_k_anonymity_audit.py            # Step 5: Table 13 (30-cell quasi-identifier k-anonymity audit, min k = 7)
│   ├── 06_generate_figures.py                     # Step 6: Reproduce publication-grade 300-DPI Figs. 1–6
│   └── run_all.py                                 # Master deterministic entrypoint (random_state=42, n_jobs=1)
└── results/
    ├── figures/
    │   ├── Fig1.png                               # Exploratory grade distributions, at-risk rates, access SD scatter & correlation matrix
    │   ├── Fig2.png                               # Cross-context accuracy, per-course LOCO-CV & stepwise ablation bars
    │   ├── Fig3.png                               # 5-Fold CV ROC curve, confusion matrix, predicted vs. actual UAS & residual distribution
    │   ├── Fig4.png                               # Per-course LOCO-CV reliability diagrams (Within-Course Z vs. Source-Only Z)
    │   ├── Fig5.png                               # Stepwise RMSE reduction, block permutation ΔR², Brier calibration & EWS threshold curves
    │   └── Fig6.png                               # Individual OOF XAI importance, PDP/ICE access regularity curve & 3x3 SES x Access heatmap
    ├── tables/
    │   ├── table01_descriptive_cohort_overview.csv
    │   ├── table02_feature_domains_and_ablations.csv
    │   ├── table03_hierarchical_cv_benchmarks.csv
    │   ├── table04_loco_cv_ablations_uncoupled.csv
    │   ├── table05_per_course_loco_cv_breakdown.csv
    │   ├── table06_loco_calibration_and_regression.csv
    │   ├── table07_normalization_sensitivity_murphy.csv
    │   ├── table08_ews_threshold_sensitivity.csv
    │   ├── table09_oof_domain_permutation_importance.csv
    │   ├── table10_ses_by_access_regularity_matrix.csv
    │   ├── table11_welch_holm_pairwise_contrasts.csv
    │   ├── table12_ols_hc3_covariate_models.csv
    │   ├── table13_privacy_k_anonymity_audit.csv
    │   ├── xai_oof_permutation_importance.csv
    │   └── archive_v4/
    │       ├── table3_loco_cv_and_ablations.csv
    │       ├── table3_loco_macro_summary.csv
    │       └── table4_behavioral_interaction_matrix.csv
    └── logs/
        └── run_pipeline_latest.log
```

---

## 4. Dataset Placement & Execution Instructions

1. **Place the de-identified CSV dataset** in `data/dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv`:
   - **Dimensions:** `435` student records $\times$ `10` parallel classes (`KLS_01`–`KLS_10`)
   - **Expected SHA-256:** `5b2894f28f8447059d8e6a0a038de07c09d872e1e8224da14650244f272f8d7d`

2. **Install dependencies and execute the full deterministic pipeline:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/run_all.py
```

---

## 5. Citation

```bibtex
@article{kurniawan2026cross,
  title   = {Exploratory Cross-Course Transfer of Multi-Source Early-Warning Models: A Three-Course Study in Learning Analytics},
  author  = {Kurniawan, Yohanes and Payong, Marselus Ruben and Jelatu, Silfanus and Jundu, Ricardus and Nendi, Fransiskus and Pantaleon, Kristianus Viktor},
  year    = {2026},
  note    = {GitHub: https://github.com/yohaneskurniawan91-cyber/edm-cross-course-FINAL}
}
```

## Reproducibility notes

**Status.** The pipeline runs end to end (`python -I src/run_all.py`, Python 3.11, pinned requirements). The dataset file is unchanged (SHA-256 `5b2894f2…f8d7d`). `results/tables/reconciliation_manuscript_vs_reproduced.csv` lists 34 manuscript claims, and all of them match the pipeline output.

**SES is derived, not platform-recorded.** The CSV has no platform SES columns. SES is computed in `utils.load_and_harmonize_dataset` from ESS scores, on-time submission, quiz average, access-interval SD, and login frequency (formula and diagnostics in `results/tables/ses_derivation_diagnostics.csv`).

**Table name mapping.** Outputs use manuscript-style names: `table01` cohort, `table03` hierarchical CV, `table03b` exact Wilcoxon, `table04` LOCO ablations, `table04b` bootstrap/Holm, `table04c` full models vs Baseline 2 (mid-exam only; post hoc secondary contrast), `table05` per course, `table06` secondary target and calibration, `table07` Murphy decomposition, `table08` and `table08b` thresholds and triage, `table09` and `xai_oof_permutation_importance.csv` importance, `table10`/`table11` SES by access regularity, `table12` OLS, `table13` k-anonymity, and `reconciliation_manuscript_vs_reproduced.csv`. Superseded static tables are in `results/tables/superseded_static_v4/`.

**Implementation notes.**
- The training-cohort prior control is not part of the analysis. Recalibrating from the training prior to itself is an identity transformation, so it cannot show calibration gains.
- Archival course priors (0.225, 0.350, 0.450) are hardcoded and unverified. Treat them as sensitivity inputs only. They differ from the reproduced per-course weighted-grade prevalences by 1.6–2.7 percentage points.
- Baseline 1 is a constant predictor: the training-fold majority class for classification and the training mean for regression.
- Minimum quasi-identifier cell size is k = 7 (30 cells).
- Wilcoxon tests use the exact two-sided enumeration (`exact_wilcoxon_two_sided`).

**Archive.** `CITATION.cff` carries no DOI; add one only if an archive is created later.

## Supplementary analyses (stage 8)

`src/08_supplementary_analyses.py` adds analyses that do not change stages 1-7:
`table14` (manuscript Table 4d; source-only normalization contrasts, primary deployable analysis), `table15` (manuscript Table 6b; calibration slope and intercept), `table16`, `table16b` (manuscript Table 8c sensitivity rows; three-criterion nested triage), `table16c` and `table16d` (manuscript Table 8c primary rows; two-criterion nested triage), and `table17` (manuscript Table 2b; Riley et al. 2020 criterion 1 sample size).
Run it after `python src/run_all.py`:

    python src/08_supplementary_analyses.py

Note on leakage: in the primary LOCO-CV analysis (stage 3), the held-out course's formative z-scores are computed from
that course's own pre-final scores. This is transductive and is available only once all pre-final scores are recorded.
The source-only variant (table 14) uses source-course statistics alone and is the appropriate basis for prospective deployment.

### Stage 9: decomposition of the source-only gain (`src/09_regularity_ei_decomposition.py`)

Separates the source-only LOCO-CV gain into timing (Ablation 6), EI and its components (Ablation 5), and their combination, for three model families. Outputs: `table20_regularity_ei_scenarios.csv` and `table20b_regularity_ei_contrasts.csv`, which become manuscript Table 9 (decomposition) in the revised draft. Run from the repository root with `python src/09_regularity_ei_decomposition.py` (about two minutes). The full-vs-formative contrast reproduces `table14` exactly.

## Stage 10 (robustness checks)

`src/10_robustness_checks.py` writes:
- `table21_hyperparameter_robustness.csv`: source-only LOCO-CV gain over nine alternative hyperparameter settings (logistic C = 0.1, 1, 10; random forest depth 4, 8, 12; HistGB depth 3, 4, 6), with paired-bootstrap CIs.
- `table22_net_benefit.csv`: decision-curve net benefit for the full logistic model, formative-only model and treat-all, thresholds 0.05 to 0.80.
- `table22b_triage_identity.csv`: flags under two-criterion and three-criterion triage, showing that the access-SD criterion changed no flag in any held-out course.
- `table14c_holm_by_family.csv`: Holm correction applied within the primary (9) and post hoc (4) contrast families.

## Stage 11: additional checks (src/11_additional_checks.py)

Run in the pinned environment (Python 3.11, scikit-learn 1.4.0), with `python -I`.
Outputs in `results/tables/`:
- `table23_quiz_free_ei.csv`: source-only LOCO-CV with a quiz-free engagement index (EI without the quiz term).
- `table23b_quiz_free_contrasts.csv`: paired bootstrap contrasts for the quiz-free and quiz-containing index.
- `table24_source_only_mid_baseline.csv`: like-for-like RQ2 contrast, both arms source-only.
- `table25_per_course_calibration.csv`: per-course calibration intercept and slope (source-only, uncoupled target).
- `table26_class_sizes.csv`: students per class (41–46 in all ten classes).

## Bootstrap p-value floor

The two-sided bootstrap p-value floor is 2/2,000 = 0.001, because the smallest non-zero value of p = 2 min{Pr(Δ* ≤ 0), Pr(Δ* ≥ 0)} is 2/B. `python src/run_all.py` runs all twelve stages, including the additional reanalysis in `src/12_additional_reanalysis.py`.
