"""
Step 7 (added in revision): manuscript-vs-pipeline reconciliation.

Compares every numeric claim the manuscript makes against the values this pipeline
actually produces from the archived CSV. Writes results/tables/reconciliation_manuscript_vs_reproduced.csv.
No value is tuned to match the manuscript: mismatches are reported as MISMATCH.
"""

import os
import re
import pandas as pd


def _cell_num(x):
    return float(re.findall(r"-?\d+(?:\.\d+)?", str(x))[0])


def run_reconciliation(tables_dir: str = "results/tables") -> pd.DataFrame:
    T = lambda n: pd.read_csv(os.path.join(tables_dir, n))
    t1 = T("table01_descriptive_cohort_overview.csv")
    t3 = T("table03_hierarchical_cv_benchmarks.csv")
    t3b = T("table03b_groupkfold_wilcoxon_exact.csv")
    t4 = T("table04_loco_cv_ablations_uncoupled.csv")
    t4b = T("table04b_loco_bootstrap_holm.csv")
    t7 = T("table07_normalization_sensitivity_murphy.csv")
    t8 = T("table08_ews_threshold_sensitivity.csv")
    t8b = T("table08b_triage_conjunctive.csv")
    t9 = T("table09_oof_domain_permutation_importance.csv")
    t12 = T("table12_ols_hc3_covariate_models.csv")
    t13 = T("table13_privacy_k_anonymity_audit.csv")
    xai = T("xai_oof_permutation_importance.csv")

    tot = t1[t1["course_id"] == "TOTAL"].iloc[0]
    def r3(scheme, fset, tgt, model, col="fold_mean_acc_pct"):
        m = (t3.scheme == scheme) & (t3.feature_set == fset) & (t3.target == tgt) & (t3.model == model)
        return float(t3.loc[m, col].iloc[0])
    def r4(sc, col):
        return float(t4.loc[t4.scenario == sc, col].iloc[0])
    def b4(cmp_, col):
        return float(t4b.loc[t4b.comparison == cmp_, col].iloc[0])
    def ews(label_start, field):
        row = t8[t8.iloc[:, 0].astype(str).str.startswith(label_start)].iloc[0]
        return _cell_num(str(row.iloc[1]).split("/")[field]) if field >= 0 else None
    def t12v(model, pred, col="beta"):
        return float(t12.loc[(t12.model == model) & (t12.predictor == pred), col].iloc[0])

    # Table numbers in the labels refer to the submitted manuscript.
    # Tolerances: 0.00005 for 4-decimal values, 0.005 for percentages, 0.0005 for the 3-decimal
    # coefficients and R2 as displayed in the manuscript.
    claims = [
        # (item, manuscript value, pipeline value, tolerance)
        ("Table1 SES mean (total)", 59.32, float(tot["ses_mean"]), 0.005),
        ("Table1 Active SES % (total)", 49.66, float(tot["active_ses_pct"]), 0.005),
        ("Table1 weighted grade risk % (total)", 31.26, float(tot["weighted_grade_risk_pct"]), 0.005),
        ("Table1 uncoupled exam risk % (total)", 61.38, float(tot["uncoupled_exam_risk_pct"]), 0.005),
        ("Table4 (manuscript) 5-Fold logistic full acc %", 87.13,
         r3("Stratified_5Fold", "Full_MultiSource", "Uncoupled_Final_Exam_Risk", "Logistic_Ridge"), 0.005),
        ("Table4 (manuscript) 5-Fold RF full acc %", 85.29,
         r3("Stratified_5Fold", "Full_MultiSource", "Uncoupled_Final_Exam_Risk", "Random_Forest_d8"), 0.005),
        ("Table4 (manuscript) GroupKFold HistGB full acc %", 86.16,
         r3("GroupKFold_10Class", "Full_MultiSource", "Uncoupled_Final_Exam_Risk", "HistGradientBoosting_d4"), 0.005),
        ("Table4 (manuscript) GroupKFold RF full acc %", 82.64,
         r3("GroupKFold_10Class", "Full_MultiSource", "Uncoupled_Final_Exam_Risk", "Random_Forest_d8"), 0.005),
        ("Table6 (manuscript) Full logistic macro AUC (within-course)", 0.9458, r4("Full_MultiSource_Logistic_L2", "macro_auc"), 0.00005),
        ("Table6 (manuscript) Full RF d8 macro F1 (within-course)", 0.8224, r4("Full_MultiSource_RF_d8", "macro_f1"), 0.00005),
        ("Table6 (manuscript) Full HistGB d4 macro F1 (within-course)", 0.8118, r4("Full_MultiSource_HistGB_d4", "macro_f1"), 0.00005),
        ("Table6 (manuscript) Baseline 1 macro acc % (within-course)", 63.53, r4("Baseline_1_Majority_Mean", "macro_acc_pct"), 0.005),
        ("Table6 (manuscript) Formative logistic pooled OOF AUC (within-course)", 0.9000, r4("Ablation_3a_Formative_Only_Linear", "pooled_oof_auc"), 0.00005),
        ("Table6 (manuscript) Full logistic pooled OOF AUC (within-course)", 0.9208, r4("Full_MultiSource_Logistic_L2", "pooled_oof_auc"), 0.00005),
        ("Sec3.2 bootstrap dPooled AUC Logistic (point, within-course sensitivity)", 0.0207, b4("Full_vs_Formative (Logistic_L2)", "delta_pooled_auc_point"), 0.00005),
        ("Table7 (manuscript) depth-matched RF minus HistGB pooled dAUC (within-course)", 0.0126, b4("Depth_matched_RF_d4_minus_HistGB_d4", "delta_pooled_auc_point"), 0.00005),
        ("Sec3.2 Wilcoxon primary W (counts)", 2.5, float(t3b.loc[0, "wilcoxon_w_counts"]), 0.05),
        ("Sec3.2 Wilcoxon primary exact p (counts)", 0.0391, float(t3b.loc[0, "exact_p_counts"]), 0.00005),
        ("Sec3.2 Wilcoxon weighted exact p (counts)", 0.0156, float(t3b.loc[1, "exact_p_counts"]), 0.00005),
        ("Table19 (manuscript) descriptive triage flagged %", 36.55, float(t8b.loc[0, "flagged_pct"]), 0.005),
        ("Table19 (manuscript) descriptive triage precision %", 96.23, float(t8b.loc[0, "precision"]), 0.005),
        ("Table19 (manuscript) semi-OOS flagged %", 33.56, float(t8b.loc[1, "flagged_pct"]), 0.005),
        ("Table18 (manuscript) EWS tau=0.40 F1 (uncoupled)", 0.8685, ews("τ = 0.40", 3), 0.00005),
        ("Table21 (manuscript) block ΔR2 formative", 0.7264,
         float(t9.loc[t9.domain == "Formative_Assessments", "oof_delta_r2_mean"].iloc[0]), 0.00005),
        ("Table21 (manuscript) block ΔR2 EI domain", 0.1165,
         float(t9.loc[t9.domain == "Edlink_SES_Domain", "oof_delta_r2_mean"].iloc[0]), 0.00005),
        ("Table21 (manuscript) block ΔR2 temporal", 0.0394,
         float(t9.loc[t9.domain == "Temporal_LMS_Dynamics", "oof_delta_r2_mean"].iloc[0]), 0.00005),
        ("Table21 (manuscript) mid_exam_z individual ΔR2", 0.2530,
         float(xai.loc[xai.feature_id == "mid_exam_z", "oof_delta_r2_mean"].iloc[0]), 0.00005),
        ("Table24 (manuscript) Model 1 (EI) SES beta", 0.843, t12v("Model1_Without_Formative", "student_engagement_score"), 0.0005),
        ("Table24 (manuscript) Model 2 (EI + formative) SES beta", 0.059, t12v("Model2_With_Formative", "student_engagement_score"), 0.0005),
        ("Table24 (manuscript) Model 2 R2", 0.829,
         float(t12.loc[t12.model == "Model2_With_Formative", "r2"].iloc[0]), 0.0005),
        ("Table17 (manuscript) Murphy pooled Brier, within-course Z (weighted target)", 0.1151,
         float(t7.loc[(t7.scheme == "Within-Course Z (Raw)") & (t7.scope == "Pooled_OOF"), "brier"].iloc[0]), 0.00005),
        ("Table25 (manuscript) min k-anonymity cell", 7,
         int(t13[["Low_SES_le_52.0", "Moderate_SES_52.1_59.9", "Active_SES_ge_60.0"]].min().min()), 0),
        ("Table25 (manuscript) Low EI n", 123, int(t13["Low_SES_le_52.0"].sum()), 0),
        ("Table25 (manuscript) Active EI n", 216, int(t13["Active_SES_ge_60.0"].sum()), 0),
    ]

    rows = []
    for item, man, rep, tol in claims:
        if rep is None or pd.isna(rep):
            status, diff = "ERROR (not extracted)", None
        else:
            diff = round(float(rep) - float(man), 6)
            status = "MATCH" if abs(diff) <= tol else "MISMATCH"
        rows.append({"item": item, "manuscript": man, "pipeline": rep, "difference": diff, "status": status})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(tables_dir, "reconciliation_manuscript_vs_reproduced.csv"), index=False)
    n_match = int((out.status == "MATCH").sum())
    print(f"[Step 7] Manuscript reconciliation: {n_match}/{len(out)} claims MATCH the pipeline output.")
    return out


if __name__ == "__main__":
    run_reconciliation()
