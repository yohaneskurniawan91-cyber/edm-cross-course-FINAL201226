"""
Step 3: Leave-One-Course-Out Cross-Validation (LOCO-CV), Domain Reference Baselines (1-3),
Stepwise Ablations (1-7), Depth-Matched Ensemble Control (RF depth=4 vs HistGB depth=4),
Source-Only Normalization Sensitivity, Course-Stratified Paired Bootstrap + Holm-Bonferroni
Correction, Bayesian Prior-Odds Recalibration, 10-Bin Murphy Brier Decomposition,
Nested Inner-LOCO EWS Thresholding, and Conjunctive Triage Evaluation (Tables 4-8 & Figs. 2, 4, 5).
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import (
    ALL_BEHAVIORAL_FEATURES,
    FORMATIVE_Z,
    FULL_12_FEATURES,
    RANDOM_STATE,
    SES_FEATURES,
    TEMPORAL_FEATURES,
    VOLUME_FEATURES,
    bayes_prior_odds_recalibrate,
    course_stratified_paired_bootstrap,
    fold_standardize_formative,
    holm_bonferroni_adjust,
    load_and_harmonize_dataset,
    murphy_brier_decomposition,
)

COURSES = ["MK_1", "MK_2", "MK_3"]
ARCHIVAL_COURSE_PRIORS = {
    "MK_1": 0.225,
    "MK_2": 0.350,
    "MK_3": 0.450,
}

TABLE6_DISPLAY_MAP = {
    "Ablation_3a_Formative_Only_Linear": "Ablation 3: Formative Only (Logistic / Ridge)",
    "Ablation_3b_Formative_Only_RF_d8": "Ablation 3b: Formative Only (RF, depth = 8)",
    "Ablation_3c_Formative_Only_RF_d4": "Ablation 3c: Formative Only (RF, depth = 4)",
    "Ablation_4_Formative_Only_HistGB_d4": "Ablation 4: Formative Only (HistGB)",
    "Ablation_5_Formative_Plus_SES_HistGB_d4": "Ablation 5: Formative + Edlink SES (HistGB)",
    "Ablation_6_Formative_Plus_Timestamp_HistGB_d4": "Ablation 6: Formative + Timestamp (HistGB)",
    "Ablation_7_Formative_SES_Timestamp_NoClicks_HistGB_d4": "Ablation 7: Formative + SES + Timestamp (HistGB)",
    "Full_MultiSource_Logistic_L2": "Full Multi-Source Logistic (L2) / Ridge (L2)",
    "Full_MultiSource_RF_d8": "Full Multi-Source Random Forest (depth = 8)",
    "Full_MultiSource_HistGB_d4": "Full Multi-Source HistGB (depth = 4)",
    "Sensitivity_SourceOnly_Full_Logistic_L2": "Sensitivity: Source-Only Norm (Logistic / Ridge)",
    "Sensitivity_SourceOnly_Full_HistGB_d4": "Sensitivity: Source-Only Norm (HistGB)",
}


def get_classifier(model_key: str):
    if model_key == "Logistic_L2":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE))
    if model_key == "RF_d8":
        return RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1)
    if model_key == "RF_d4":
        return RandomForestClassifier(n_estimators=200, max_depth=4, random_state=RANDOM_STATE, n_jobs=1)
    if model_key == "HistGB_d4":
        return HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
        )
    raise ValueError(f"Unknown classifier: {model_key}")


def get_regressor(model_key: str):
    if model_key == "Ridge_L2":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=RANDOM_STATE))
    if model_key == "RF_d8":
        return RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1)
    if model_key == "RF_d4":
        return RandomForestRegressor(n_estimators=200, max_depth=4, random_state=RANDOM_STATE, n_jobs=1)
    if model_key == "HistGB_d4":
        return HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
        )
    raise ValueError(f"Unknown regressor: {model_key}")


def macro_f1_score_fn(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(f1_score(y_true, (y_prob >= 0.50).astype(int), average="macro"))


def rmse_metric_fn(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def format_ews_row(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    acc = accuracy_score(y_true, y_pred) * 100.0
    ppv = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    flagged = float(np.mean(y_pred) * 100.0)
    return f"{acc:.2f}% / {ppv:.4f} / {rec:.4f} / {f1:.4f} / {flagged:.2f}%"


def run_loco_cv_suite(df: pd.DataFrame, out_dir: str = "results/tables") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    df = df.sort_values(["course_id", "class_id", "student_id"]).reset_index(drop=True)

    scenarios = [
        ("Baseline_1_Majority_Mean", [], "Constant", "within_course_loco"),
        ("Baseline_2_MidExam_Only_Linear", ["mid_exam_z"], "Logistic_L2", "within_course_loco"),
        ("Baseline_3a_Behavioral_Only_Linear", ALL_BEHAVIORAL_FEATURES, "Logistic_L2", "within_course_loco"),
        ("Baseline_3b_Behavioral_Only_GB", ALL_BEHAVIORAL_FEATURES, "HistGB_d4", "within_course_loco"),
        ("Ablation_1_Clicks_Login_Only_GB", VOLUME_FEATURES, "HistGB_d4", "within_course_loco"),
        ("Ablation_2_Timestamp_SES_NoGrades_GB", SES_FEATURES + TEMPORAL_FEATURES, "HistGB_d4", "within_course_loco"),
        ("Ablation_3a_Formative_Only_Linear", FORMATIVE_Z, "Logistic_L2", "within_course_loco"),
        ("Ablation_3b_Formative_Only_RF_d8", FORMATIVE_Z, "RF_d8", "within_course_loco"),
        ("Ablation_3c_Formative_Only_RF_d4", FORMATIVE_Z, "RF_d4", "within_course_loco"),
        ("Ablation_4_Formative_Only_HistGB_d4", FORMATIVE_Z, "HistGB_d4", "within_course_loco"),
        ("Ablation_5_Formative_Plus_SES_HistGB_d4", FORMATIVE_Z + SES_FEATURES, "HistGB_d4", "within_course_loco"),
        ("Ablation_6_Formative_Plus_Timestamp_HistGB_d4", FORMATIVE_Z + TEMPORAL_FEATURES, "HistGB_d4", "within_course_loco"),
        (
            "Ablation_7_Formative_SES_Timestamp_NoClicks_HistGB_d4",
            FORMATIVE_Z + SES_FEATURES + TEMPORAL_FEATURES,
            "HistGB_d4",
            "within_course_loco",
        ),
        ("Full_MultiSource_Logistic_L2", FULL_12_FEATURES, "Logistic_L2", "within_course_loco"),
        ("Full_MultiSource_RF_d8", FULL_12_FEATURES, "RF_d8", "within_course_loco"),
        ("Full_MultiSource_RF_d4", FULL_12_FEATURES, "RF_d4", "within_course_loco"),
        ("Full_MultiSource_HistGB_d4", FULL_12_FEATURES, "HistGB_d4", "within_course_loco"),
        ("Sensitivity_SourceOnly_Formative_Logistic_L2", FORMATIVE_Z, "Logistic_L2", "source_only_pooled"),
        ("Sensitivity_SourceOnly_Formative_RF_d8", FORMATIVE_Z, "RF_d8", "source_only_pooled"),
        ("Sensitivity_SourceOnly_Formative_RF_d4", FORMATIVE_Z, "RF_d4", "source_only_pooled"),
        ("Sensitivity_SourceOnly_Formative_HistGB_d4", FORMATIVE_Z, "HistGB_d4", "source_only_pooled"),
        ("Sensitivity_SourceOnly_Full_Logistic_L2", FULL_12_FEATURES, "Logistic_L2", "source_only_pooled"),
        ("Sensitivity_SourceOnly_Full_RF_d8", FULL_12_FEATURES, "RF_d8", "source_only_pooled"),
        ("Sensitivity_SourceOnly_Full_RF_d4", FULL_12_FEATURES, "RF_d4", "source_only_pooled"),
        ("Sensitivity_SourceOnly_Full_HistGB_d4", FULL_12_FEATURES, "HistGB_d4", "source_only_pooled"),
    ]

    oof_store = {}
    summary_rows = []
    per_course_rows = []
    cal_reg_rows = []

    y_all_u = df["final_exam_risk"].values
    y_all_w = df["weighted_grade_risk"].values
    y_all_reg = df["final_exam_score"].values
    c_arr = df["course_id"].values

    for sc_name, feat_cols, model_key, norm_mode in scenarios:
        oof_prob_unc = np.zeros(len(df))
        oof_prob_wgt_raw = np.zeros(len(df))
        oof_prob_wgt_fixed30 = np.zeros(len(df))
        oof_prob_wgt_archival = np.zeros(len(df))
        oof_pred_reg = np.zeros(len(df))

        course_unc_metrics = []
        course_wgt_metrics = []
        course_reg_metrics = []

        for held_out in COURSES:
            te_mask = (df["course_id"] == held_out).values
            tr_df, te_df = fold_standardize_formative(df[~te_mask], df[te_mask], mode=norm_mode)

            if model_key == "Constant":
                p_u = np.ones(len(te_df))
                p_w = np.zeros(len(te_df))
                pred_r = np.full(len(te_df), tr_df["final_exam_score"].mean())
            else:
                X_tr, X_te = tr_df[feat_cols].values, te_df[feat_cols].values

                clf_u = get_classifier(model_key)
                clf_u.fit(X_tr, tr_df["final_exam_risk"].values)
                p_u = clf_u.predict_proba(X_te)[:, 1]

                clf_w = get_classifier(model_key)
                clf_w.fit(X_tr, tr_df["weighted_grade_risk"].values)
                p_w = clf_w.predict_proba(X_te)[:, 1]

                reg_key = "Ridge_L2" if model_key == "Logistic_L2" else model_key
                reg = get_regressor(reg_key)
                reg.fit(X_tr, tr_df["final_exam_score"].values)
                pred_r = reg.predict(X_te)

            oof_prob_unc[te_mask] = p_u
            oof_prob_wgt_raw[te_mask] = p_w
            oof_pred_reg[te_mask] = pred_r

            src_prior = float(tr_df["weighted_grade_risk"].mean())
            p_w_f30 = bayes_prior_odds_recalibrate(p_w, src_prior, 0.30)
            p_w_arch = bayes_prior_odds_recalibrate(p_w, src_prior, ARCHIVAL_COURSE_PRIORS[held_out])

            oof_prob_wgt_fixed30[te_mask] = p_w_f30
            oof_prob_wgt_archival[te_mask] = p_w_arch

            y_u = te_df["final_exam_risk"].values
            yh_u = (p_u >= 0.50).astype(int)
            c_acc = accuracy_score(y_u, yh_u) * 100.0
            c_f1 = f1_score(y_u, yh_u, average="macro")
            c_auc = roc_auc_score(y_u, p_u)
            c_brier = brier_score_loss(y_u, p_u)
            course_unc_metrics.append({"acc": c_acc, "f1": c_f1, "auc": c_auc, "brier": c_brier})

            per_course_rows.append({
                "scenario": sc_name,
                "normalization": norm_mode,
                "held_out_course": held_out,
                "n_students": int(len(te_df)),
                "unc_acc_pct": round(float(c_acc), 2),
                "unc_macro_f1": round(float(c_f1), 4),
                "unc_auc_roc": round(float(c_auc), 4),
                "unc_brier": round(float(c_brier), 4),
            })

            y_w = te_df["weighted_grade_risk"].values
            course_wgt_metrics.append({
                "raw_acc": accuracy_score(y_w, (p_w >= 0.50).astype(int)) * 100.0,
                "raw_f1": f1_score(y_w, (p_w >= 0.50).astype(int), average="macro"),
                "raw_brier": brier_score_loss(y_w, p_w),
                "f30_f1": f1_score(y_w, (p_w_f30 >= 0.50).astype(int), average="macro"),
                "f30_brier": brier_score_loss(y_w, p_w_f30),
                "arch_acc": accuracy_score(y_w, (p_w_arch >= 0.50).astype(int)) * 100.0,
                "arch_f1": f1_score(y_w, (p_w_arch >= 0.50).astype(int), average="macro"),
                "arch_brier": brier_score_loss(y_w, p_w_arch),
                "auc": roc_auc_score(y_w, p_w),
            })

            y_reg = te_df["final_exam_score"].values
            course_reg_metrics.append({
                "rmse": np.sqrt(mean_squared_error(y_reg, pred_r)),
                "r2": r2_score(y_reg, pred_r),
            })

        oof_store[sc_name] = {
            "unc_prob": oof_prob_unc,
            "wgt_raw": oof_prob_wgt_raw,
            "wgt_fixed30": oof_prob_wgt_fixed30,
            "wgt_archival": oof_prob_wgt_archival,
            "pred_reg": oof_pred_reg,
        }

        summary_rows.append({
            "scenario": sc_name,
            "normalization": norm_mode,
            "macro_acc_pct": round(float(np.mean([m["acc"] for m in course_unc_metrics])), 2),
            "macro_f1": round(float(np.mean([m["f1"] for m in course_unc_metrics])), 4),
            "macro_auc": round(float(np.mean([m["auc"] for m in course_unc_metrics])), 4),
            "macro_brier": round(float(np.mean([m["brier"] for m in course_unc_metrics])), 4),
            "pooled_oof_auc": round(float(roc_auc_score(y_all_u, oof_prob_unc)), 4),
        })

        if sc_name in TABLE6_DISPLAY_MAP:
            rmse_boot = course_stratified_paired_bootstrap(
                y_all_reg, c_arr, oof_pred_reg, y_all_reg, rmse_metric_fn
            )
            macro_rmse = float(np.mean([m["rmse"] for m in course_reg_metrics]))
            macro_r2 = float(np.mean([m["r2"] for m in course_reg_metrics]))
            raw_str = (
                f"{np.mean([m['raw_acc'] for m in course_wgt_metrics]):.2f}% / "
                f"{np.mean([m['raw_f1'] for m in course_wgt_metrics]):.4f} / "
                f"{np.mean([m['raw_brier'] for m in course_wgt_metrics]):.4f}"
            )
            is_src_only = norm_mode == "source_only_pooled"
            f30_str = "—" if is_src_only else (
                f"{np.mean([m['f30_f1'] for m in course_wgt_metrics]):.4f} / "
                f"{np.mean([m['f30_brier'] for m in course_wgt_metrics]):.4f}"
            )
            arch_str = "—" if is_src_only else (
                f"{np.mean([m['arch_acc'] for m in course_wgt_metrics]):.2f}% / "
                f"{np.mean([m['arch_f1'] for m in course_wgt_metrics]):.4f} / "
                f"{np.mean([m['arch_brier'] for m in course_wgt_metrics]):.4f}"
            )
            pooled_raw = roc_auc_score(y_all_w, oof_prob_wgt_raw)
            pooled_arch = roc_auc_score(y_all_w, oof_prob_wgt_archival)
            pooled_str = f"{pooled_raw:.4f} (raw)" if is_src_only else f"{pooled_raw:.4f} → {pooled_arch:.4f}"

            cal_reg_rows.append({
                "LOCO-CV Model / Ablation": TABLE6_DISPLAY_MAP[sc_name],
                "Raw Acc / F1 / Brier": raw_str,
                "Fixed 0.30 Prior F1 / Brier": f30_str,
                "Archival Acc / F1 / Brier": arch_str,
                "Macro AUC": round(float(np.mean([m["auc"] for m in course_wgt_metrics])), 4),
                "Pooled AUC (Raw→Arch.)": pooled_str,
                "Macro RMSE [95% CI] / R²": (
                    f"{macro_rmse:.2f} [{rmse_boot['ci_low']:.2f}, {rmse_boot['ci_high']:.2f}] / {macro_r2:.4f}"
                ),
            })

    # Course-stratified paired bootstrap + Holm-Bonferroni correction across primary families
    primary_pairs = [
        ("Logistic_L2", "Full_MultiSource_Logistic_L2", "Ablation_3a_Formative_Only_Linear"),
        ("RF_d8", "Full_MultiSource_RF_d8", "Ablation_3b_Formative_Only_RF_d8"),
        ("HistGB_d4", "Full_MultiSource_HistGB_d4", "Ablation_4_Formative_Only_HistGB_d4"),
    ]
    auc_boots, f1_boots = [], []
    for fam_label, full_k, form_k in primary_pairs:
        b_auc = course_stratified_paired_bootstrap(
            y_all_u, c_arr, oof_store[full_k]["unc_prob"], oof_store[form_k]["unc_prob"], roc_auc_score
        )
        b_f1 = course_stratified_paired_bootstrap(
            y_all_u, c_arr, oof_store[full_k]["unc_prob"], oof_store[form_k]["unc_prob"], macro_f1_score_fn
        )
        auc_boots.append((fam_label, b_auc))
        f1_boots.append((fam_label, b_f1))

    p_auc_holm = holm_bonferroni_adjust([x[1]["p_value"] for x in auc_boots])
    p_f1_holm = holm_bonferroni_adjust([x[1]["p_value"] for x in f1_boots])

    boot_rows = []
    for (fam_label, b_auc), ph_auc, (_, b_f1), ph_f1 in zip(auc_boots, p_auc_holm, f1_boots, p_f1_holm):
        boot_rows.append({
            "comparison": f"Full_vs_Formative ({fam_label})",
            "delta_pooled_auc_point": round(b_auc["point_diff"], 4),
            "delta_pooled_auc_boot_mean": round(b_auc["boot_mean"], 4),
            "auc_ci_95": f"[{b_auc['ci_low']:.4f}, {b_auc['ci_high']:.4f}]",
            "auc_p_raw": round(b_auc["p_value"], 4),
            "auc_p_holm": round(ph_auc, 4),
            "delta_macro_f1_point": round(b_f1["point_diff"], 4),
            "delta_macro_f1_boot_mean": round(b_f1["boot_mean"], 4),
            "f1_ci_95": f"[{b_f1['ci_low']:.4f}, {b_f1['ci_high']:.4f}]",
            "f1_p_raw": round(b_f1["p_value"], 4),
            "f1_p_holm": round(ph_f1, 4),
        })

    # Standalone depth-matched equivalence check (RF_d4 vs HistGB_d4)
    eq_auc = course_stratified_paired_bootstrap(
        y_all_u, c_arr, oof_store["Full_MultiSource_RF_d4"]["unc_prob"], oof_store["Full_MultiSource_HistGB_d4"]["unc_prob"], roc_auc_score
    )
    eq_f1 = course_stratified_paired_bootstrap(
        y_all_u, c_arr, oof_store["Full_MultiSource_RF_d4"]["unc_prob"], oof_store["Full_MultiSource_HistGB_d4"]["unc_prob"], macro_f1_score_fn
    )
    print(
        f"[Step 3] Depth-Matched Equivalence (RF_d4 vs HistGB_d4): "
        f"ΔPooled AUC point = {eq_auc['point_diff']:+.4f}, boot mean = {eq_auc['boot_mean']:+.4f}, "
        f"95% CI [{eq_auc['ci_low']:+.4f}, {eq_auc['ci_high']:+.4f}], p = {eq_auc['p_value']:.4f}; "
        f"ΔMacro F1 point = {eq_f1['point_diff']:+.4f}, boot mean = {eq_f1['boot_mean']:+.4f}, "
        f"95% CI [{eq_f1['ci_low']:+.4f}, {eq_f1['ci_high']:+.4f}], p = {eq_f1['p_value']:.4f}"
    )

    # Contrasts against the strongest single-source baseline (Baseline 2, mid-exam z only).
    # These are a separate pre-specified family (Holm applied within this family of 2 contrasts).
    bl2_key = "Baseline_2_MidExam_Only_Linear"
    base_rows = []
    for full_k in ["Full_MultiSource_Logistic_L2", "Full_MultiSource_RF_d8"]:
        if full_k not in oof_store or bl2_key not in oof_store:
            continue
        b_auc = course_stratified_paired_bootstrap(
            y_all_u, c_arr, oof_store[full_k]["unc_prob"], oof_store[bl2_key]["unc_prob"], roc_auc_score
        )
        b_f1 = course_stratified_paired_bootstrap(
            y_all_u, c_arr, oof_store[full_k]["unc_prob"], oof_store[bl2_key]["unc_prob"], macro_f1_score_fn
        )
        base_rows.append({"contrast": f"{full_k} minus {bl2_key}",
                          "delta_pooled_auc_point": round(b_auc["point_diff"], 4),
                          "auc_ci_95": f"[{b_auc['ci_low']:.4f}, {b_auc['ci_high']:.4f}]",
                          "auc_p_raw": round(b_auc["p_value"], 4),
                          "delta_macro_f1_point": round(b_f1["point_diff"], 4),
                          "f1_ci_95": f"[{b_f1['ci_low']:.4f}, {b_f1['ci_high']:.4f}]",
                          "f1_p_raw": round(b_f1["p_value"], 4)})
    if base_rows:
        bdf = pd.DataFrame(base_rows)
        bdf["auc_p_holm"] = holm_bonferroni_adjust(list(bdf["auc_p_raw"].values))
        bdf.to_csv(os.path.join(out_dir, "table04c_full_vs_baseline2_bootstrap.csv"), index=False)
        print("[Step 3] Full vs Baseline 2 contrasts written to table04c.")

    # 10-bin Murphy Brier Decomposition (Table 7)
    murphy_rows = []
    for scheme_lbl, sc_key in [
        ("Within-Course Z (Raw)", "Full_MultiSource_Logistic_L2"),
        ("Source-Only Z (Raw)", "Sensitivity_SourceOnly_Full_Logistic_L2"),
    ]:
        probs_w = oof_store[sc_key]["wgt_raw"]
        for c_id in COURSES:
            m_mask = (df["course_id"] == c_id).values
            dec = murphy_brier_decomposition(y_all_w[m_mask], probs_w[m_mask], n_bins=10)
            murphy_rows.append({"scheme": scheme_lbl, "scope": c_id, **{k: round(v, 4) for k, v in dec.items()}})
        dec_pool = murphy_brier_decomposition(y_all_w, probs_w, n_bins=10)
        murphy_rows.append({"scheme": scheme_lbl, "scope": "Pooled_OOF", **{k: round(v, 4) for k, v in dec_pool.items()}})

    for scheme_lbl, sc_key in [
        ("Within-Course Z (Raw)", "Full_MultiSource_HistGB_d4"),
        ("Source-Only Z (Raw)", "Sensitivity_SourceOnly_Full_HistGB_d4"),
    ]:
        dec_pool = murphy_brier_decomposition(y_all_w, oof_store[sc_key]["wgt_raw"], n_bins=10)
        murphy_rows.append({"scheme": f"{scheme_lbl} [HistGB]", "scope": "Pooled_OOF", **{k: round(v, 4) for k, v in dec_pool.items()}})

    # Dual-Target EWS Threshold Sensitivity + Flag-All + Nested Inner-LOCO Threshold Selection (Table 8)
    ews_rows = []
    p_hgb_u = oof_store["Full_MultiSource_HistGB_d4"]["unc_prob"]
    p_hgb_w = oof_store["Full_MultiSource_HistGB_d4"]["wgt_raw"]
    grid_taus = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    tau_labels = {
        0.30: "τ = 0.30 (Broad Screening)",
        0.35: "τ = 0.35",
        0.40: "τ = 0.40 (High-Recall EWS)",
        0.45: "τ = 0.45",
        0.50: "τ = 0.50 (Default Cutoff)",
        0.55: "τ = 0.55",
        0.60: "τ = 0.60 (High-Precision)",
    }
    for tau in grid_taus:
        pred_u = (p_hgb_u >= tau).astype(int)
        pred_w = (p_hgb_w >= tau).astype(int)
        ews_rows.append({
            "Decision Threshold (τ)": tau_labels[tau],
            "Primary Uncoupled Exam Risk: Acc / PPV / Rec / F1 / Flagged": format_ews_row(y_all_u, pred_u),
            "Secondary Weighted Grade Risk: Acc / PPV / Rec / F1 / Flagged": format_ews_row(y_all_w, pred_w),
        })

    # Flag-All Baseline
    ones_pred = np.ones(len(df), dtype=int)
    ews_rows.append({
        "Decision Threshold (τ)": "Flag-All Baseline (Predict All At-Risk)",
        "Primary Uncoupled Exam Risk: Acc / PPV / Rec / F1 / Flagged": format_ews_row(y_all_u, ones_pred),
        "Secondary Weighted Grade Risk: Acc / PPV / Rec / F1 / Flagged": format_ews_row(y_all_w, ones_pred),
    })

    # Strictly out-of-sample nested LOCO threshold selection for both targets
    nested_pred_u = np.zeros(len(df), dtype=int)
    nested_pred_w = np.zeros(len(df), dtype=int)
    for held_out in COURSES:
        tr_mask = (df["course_id"] != held_out).values
        te_mask = ~tr_mask
        best_tau_u = max(
            grid_taus,
            key=lambda t: f1_score(y_all_u[tr_mask], (p_hgb_u[tr_mask] >= t).astype(int)),
        )
        best_tau_w = max(
            grid_taus,
            key=lambda t: f1_score(y_all_w[tr_mask], (p_hgb_w[tr_mask] >= t).astype(int)),
        )
        nested_pred_u[te_mask] = (p_hgb_u[te_mask] >= best_tau_u).astype(int)
        nested_pred_w[te_mask] = (p_hgb_w[te_mask] >= best_tau_w).astype(int)

    ews_rows.append({
        "Decision Threshold (τ)": "Nested LOCO Selected τ (Out-of-Sample)",
        "Primary Uncoupled Exam Risk: Acc / PPV / Rec / F1 / Flagged": format_ews_row(y_all_u, nested_pred_u),
        "Secondary Weighted Grade Risk: Acc / PPV / Rec / F1 / Flagged": format_ews_row(y_all_w, nested_pred_w),
    })

    # Descriptive Conjunctive Triage Heuristic (Discussion 4.3)
    df_full_z, _ = fold_standardize_formative(df, df, mode="within_course_in_sample")
    triage_full = (
        (df_full_z["mid_exam_z"] < 0.0)
        & (df_full_z["student_engagement_score"] < 60.0)
        & (df_full_z["access_interval_std_days"] > 2.5)
    ).astype(int)
    print(
        f"[Step 3] Descriptive Conjunctive Triage: Flagged = {triage_full.mean()*100:.2f}% ({triage_full.sum()}/{len(df)}), "
        f"PPV = {precision_score(y_all_u, triage_full)*100:.2f}%, Recall = {recall_score(y_all_u, triage_full)*100:.2f}%, "
        f"F1 = {f1_score(y_all_u, triage_full):.4f}"
    )
    from utils import semi_oos_triage
    _tri_semi = semi_oos_triage(df)
    _tri_rows = [
        {"evaluation": "descriptive_full_sample", "flagged_n": int(triage_full.sum()),
         "flagged_pct": round(100 * triage_full.mean(), 2),
         "precision": round(100 * precision_score(y_all_u, triage_full), 2),
         "recall": round(100 * recall_score(y_all_u, triage_full), 2),
         "f1": round(f1_score(y_all_u, triage_full), 4),
         "accuracy": round(100 * accuracy_score(y_all_u, triage_full), 2),
         "tp": int(((triage_full == 1) & (y_all_u == 1)).sum()),
         "fp": int(((triage_full == 1) & (y_all_u == 0)).sum()),
         "fn": int(((triage_full == 0) & (y_all_u == 1)).sum()),
         "tn": int(((triage_full == 0) & (y_all_u == 0)).sum())},
        dict({"evaluation": "semi_oos_loco_mid_z_from_training_courses"}, **_tri_semi),
    ]
    pd.DataFrame(_tri_rows).to_csv(os.path.join(out_dir, "table08b_triage_conjunctive.csv"), index=False)
    print(f"[Step 3] Semi-OOS triage (LOCO): {_tri_semi}")

    loco_df = pd.DataFrame(summary_rows)
    per_course_df = pd.DataFrame(per_course_rows)
    cal_reg_df = pd.DataFrame(cal_reg_rows)
    murphy_df = pd.DataFrame(murphy_rows)
    ews_df = pd.DataFrame(ews_rows)
    boot_df = pd.DataFrame(boot_rows)

    loco_df.to_csv(os.path.join(out_dir, "table04_loco_cv_ablations_uncoupled.csv"), index=False)
    per_course_df.to_csv(os.path.join(out_dir, "table05_per_course_loco_cv_breakdown.csv"), index=False)
    cal_reg_df.to_csv(os.path.join(out_dir, "table06_loco_calibration_and_regression.csv"), index=False)
    murphy_df.to_csv(os.path.join(out_dir, "table07_normalization_sensitivity_murphy.csv"), index=False)
    ews_df.to_csv(os.path.join(out_dir, "table08_ews_threshold_sensitivity.csv"), index=False)
    _depth_row = {
        "comparison": "Depth_matched_RF_d4_minus_HistGB_d4",
        "delta_pooled_auc_point": round(eq_auc["point_diff"], 4),
        "delta_pooled_auc_boot_mean": round(eq_auc["boot_mean"], 4),
        "auc_ci_95": f"[{eq_auc['ci_low']:.4f}, {eq_auc['ci_high']:.4f}]",
        "auc_p_raw": round(eq_auc["p_value"], 4),
        "auc_p_holm": np.nan,
        "delta_macro_f1_point": round(eq_f1["point_diff"], 4),
        "delta_macro_f1_boot_mean": round(eq_f1["boot_mean"], 4),
        "f1_ci_95": f"[{eq_f1['ci_low']:.4f}, {eq_f1['ci_high']:.4f}]",
        "f1_p_raw": round(eq_f1["p_value"], 4),
        "f1_p_holm": np.nan,
    }
    boot_df = pd.concat([boot_df, pd.DataFrame([_depth_row])], ignore_index=True)
    boot_df.to_csv(os.path.join(out_dir, "table04b_loco_bootstrap_holm.csv"), index=False)

    print("[Step 3] LOCO-CV, ablations, bootstrap/Holm tests, calibration, Murphy & EWS saved.")
    return {
        "loco": loco_df,
        "per_course": per_course_df,
        "cal_reg": cal_reg_df,
        "murphy": murphy_df,
        "ews": ews_df,
        "bootstrap": boot_df,
    }


if __name__ == "__main__":
    data = load_and_harmonize_dataset()
    run_loco_cv_suite(data)
