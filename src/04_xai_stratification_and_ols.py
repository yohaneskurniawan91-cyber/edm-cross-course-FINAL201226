"""
Step 4: Out-of-Fold Explainable AI (Simultaneous Domain Block & Individual Predictor
Permutation Importance), 3x3 Edlink SES x Access Regularity Stratification,
Uniform Pairwise Welch's t-Tests with Holm-Bonferroni Correction, and
HC3 Covariate-Controlled OLS Regression Models with VIF Diagnostics (Tables 9-12 & Fig. 6).
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import ttest_ind
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from utils import (
    FORMATIVE_Z,
    FULL_12_FEATURES,
    RANDOM_STATE,
    SES_FEATURES,
    TEMPORAL_FEATURES,
    VOLUME_FEATURES,
    fold_standardize_formative,
    load_and_harmonize_dataset,
)


def run_xai_and_observational_models(df: pd.DataFrame, out_dir: str = "results/tables") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    df = df.sort_values(["class_id", "student_id"]).reset_index(drop=True)
    course_dummies = pd.get_dummies(df["course_id"], prefix="course", dtype=float)
    df_enc = pd.concat([df, course_dummies], axis=1)
    course_cols = ["course_MK_2", "course_MK_3"]
    feature_cols = FULL_12_FEATURES + course_cols

    # 1. Out-of-Fold Permutation Importance (5-Fold CV, 30 repeats) — Domain Block & Individual
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    domain_blocks = {
        "Formative_Assessments": FORMATIVE_Z,
        "Temporal_LMS_Dynamics": TEMPORAL_FEATURES,
        "Edlink_SES_Domain": SES_FEATURES,
        "Curricular_Context": course_cols,
        "Raw_Clicks_Logins": VOLUME_FEATURES,
    }

    rng = np.random.default_rng(RANDOM_STATE)
    block_drops = {k: [] for k in domain_blocks}
    indiv_drops = {c: [] for c in feature_cols}

    for tr_idx, te_idx in skf.split(df_enc, df_enc["final_exam_risk"]):
        tr_df, te_df = fold_standardize_formative(
            df_enc.iloc[tr_idx], df_enc.iloc[te_idx], mode="within_course_in_sample"
        )
        X_tr, y_tr = tr_df[feature_cols].values, tr_df["final_exam_score"].values
        X_te_df, y_te = te_df[feature_cols].copy(), te_df["final_exam_score"].values

        reg = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
        )
        reg.fit(X_tr, y_tr)
        base_r2 = r2_score(y_te, reg.predict(X_te_df.values))

        for dom_name, cols in domain_blocks.items():
            for _ in range(30):
                X_perm = X_te_df.copy()
                perm_idx = rng.permutation(len(X_perm))
                X_perm[cols] = X_perm[cols].values[perm_idx]
                perm_r2 = r2_score(y_te, reg.predict(X_perm.values))
                block_drops[dom_name].append(base_r2 - perm_r2)

        for col in feature_cols:
            for _ in range(30):
                X_perm = X_te_df.copy()
                X_perm[col] = rng.permutation(X_perm[col].values)
                perm_r2 = r2_score(y_te, reg.predict(X_perm.values))
                indiv_drops[col].append(base_r2 - perm_r2)

    perm_block_df = pd.DataFrame([
        {
            "domain": k,
            "oof_delta_r2_mean": round(float(np.mean(v)), 4),
            "oof_delta_r2_sd": round(float(np.std(v, ddof=1)), 4),
        }
        for k, v in block_drops.items()
    ]).sort_values("oof_delta_r2_mean", ascending=False)

    indiv_means = {k: max(float(np.mean(v)), 0.0) for k, v in indiv_drops.items()}
    total_indiv = sum(indiv_means.values()) if sum(indiv_means.values()) > 0 else 1.0
    perm_indiv_df = pd.DataFrame([
        {
            "feature_id": k,
            "oof_delta_r2_mean": round(float(np.mean(v)), 4),
            "oof_delta_r2_sd": round(float(np.std(v, ddof=1)), 4),
            "share_of_summed_delta_r2_pct": round(indiv_means[k] / total_indiv * 100.0, 2),
        }
        for k, v in indiv_drops.items()
    ]).sort_values("oof_delta_r2_mean", ascending=False)

    # 2. 3x3 SES x Access Regularity Stratification & Uniform Welch + Holm Contrasts (Tables 10-11)
    def ses_tier(val):
        if val <= 52.0:
            return "Low_SES_le_52.0"
        if val < 60.0:
            return "Moderate_SES_52.1_59.9"
        return "Active_SES_ge_60.0"

    def reg_tier(val):
        if val <= 2.5:
            return "Regular_le_2.5d"
        if val <= 3.5:
            return "Moderate_2.5_3.5d"
        return "Irregular_gt_3.5d"

    df["ses_stratum"] = df["student_engagement_score"].apply(ses_tier)
    df["reg_stratum"] = df["access_interval_std_days"].apply(reg_tier)

    matrix_rows = []
    for s_tier in ["Low_SES_le_52.0", "Moderate_SES_52.1_59.9", "Active_SES_ge_60.0"]:
        row_dict = {"ses_stratum": s_tier}
        for r_tier in ["Regular_le_2.5d", "Moderate_2.5_3.5d", "Irregular_gt_3.5d"]:
            vals = df[(df["ses_stratum"] == s_tier) & (df["reg_stratum"] == r_tier)]["final_exam_score"]
            if len(vals) == 0:
                row_dict[r_tier] = "N/A (n=0)"
            elif len(vals) == 1:
                row_dict[r_tier] = f"{vals.mean():.2f} +/- N/A (n=1)"
            else:
                row_dict[r_tier] = f"{vals.mean():.2f} +/- {vals.std(ddof=1):.2f} (n={len(vals)})"
        matrix_rows.append(row_dict)
    matrix_df = pd.DataFrame(matrix_rows)

    contrast_rows = []
    raw_pvals = []
    for s_tier in ["Low_SES_le_52.0", "Moderate_SES_52.1_59.9", "Active_SES_ge_60.0"]:
        sub = df[df["ses_stratum"] == s_tier]
        for r1, r2_lbl in [
            ("Regular_le_2.5d", "Moderate_2.5_3.5d"),
            ("Moderate_2.5_3.5d", "Irregular_gt_3.5d"),
            ("Regular_le_2.5d", "Irregular_gt_3.5d"),
        ]:
            g1 = sub[sub["reg_stratum"] == r1]["final_exam_score"].values
            g2 = sub[sub["reg_stratum"] == r2_lbl]["final_exam_score"].values
            if len(g1) >= 2 and len(g2) >= 2:
                _, p_raw = ttest_ind(g1, g2, equal_var=False)
                raw_pvals.append(float(p_raw))
                contrast_rows.append({
                    "ses_stratum": s_tier,
                    "contrast": f"{r1} vs {r2_lbl}",
                    "n1": int(len(g1)),
                    "n2": int(len(g2)),
                    "mean_diff": round(float(np.mean(g1) - np.mean(g2)), 2),
                    "raw_p": float(p_raw),
                })

    if raw_pvals:
        _, p_holm, _, _ = multipletests(raw_pvals, method="holm")
        for row, ph in zip(contrast_rows, p_holm):
            row["holm_p"] = round(float(ph), 4)
            row["raw_p"] = round(row["raw_p"], 4)
    contrasts_df = pd.DataFrame(contrast_rows)

    # 3. HC3 Covariate-Controlled OLS Regression Models (Model 1, Model 2, & Interaction Check)
    df_ols, _ = fold_standardize_formative(df_enc, df_enc, mode="within_course_in_sample")
    df_ols["formative_mean_z"] = df_ols[FORMATIVE_Z].mean(axis=1)
    df_ols["ses_x_access_sd"] = df_ols["student_engagement_score"] * df_ols["access_interval_std_days"]

    m1_cols = [
        "access_interval_std_days",
        "student_engagement_score",
        "lms_total_clicks",
        "lms_login_freq",
        "course_MK_2",
        "course_MK_3",
    ]
    m2_cols = ["access_interval_std_days", "student_engagement_score", "formative_mean_z"] + m1_cols[2:]
    m3_cols = m2_cols + ["ses_x_access_sd"]

    ols_rows = []
    for m_name, cols in [
        ("Model1_Without_Formative", m1_cols),
        ("Model2_With_Formative", m2_cols),
        ("Model3_Interaction_Check", m3_cols),
        # Non-SES models: SES contains the access-regularity term (1 - SD/6), so models that
        # include SES cannot separate access regularity from SES. These models give the
        # access-regularity association without that circularity.
        ("Model0_No_SES_No_Formative", ["access_interval_std_days"] + m1_cols[2:]),
        ("Model4_No_SES_With_Formative", ["access_interval_std_days", "formative_mean_z"] + m1_cols[2:]),
    ]:
        X_ols = sm.add_constant(df_ols[cols])
        fit = sm.OLS(df_ols["final_exam_score"], X_ols).fit(cov_type="HC3")
        for idx_c, col_name in enumerate(X_ols.columns):
            vif_val = np.nan if col_name == "const" else variance_inflation_factor(X_ols.values, idx_c)
            ols_rows.append({
                "model": m_name,
                "predictor": col_name,
                "beta": round(float(fit.params[col_name]), 4),
                "se_hc3": round(float(fit.bse[col_name]), 4),
                "z_stat": round(float(fit.tvalues[col_name]), 2),
                "p_value": round(float(fit.pvalues[col_name]), 4),
                "vif": round(float(vif_val), 2) if not np.isnan(vif_val) else np.nan,
                "r2": round(float(fit.rsquared), 4),
                "adj_r2": round(float(fit.rsquared_adj), 4),
            })

    ols_df = pd.DataFrame(ols_rows)
    perm_block_df.to_csv(os.path.join(out_dir, "table09_oof_domain_permutation_importance.csv"), index=False)
    perm_indiv_df.to_csv(os.path.join(out_dir, "xai_oof_permutation_importance.csv"), index=False)
    matrix_df.to_csv(os.path.join(out_dir, "table10_ses_by_access_regularity_matrix.csv"), index=False)
    contrasts_df.to_csv(os.path.join(out_dir, "table11_welch_holm_pairwise_contrasts.csv"), index=False)
    ols_df.to_csv(os.path.join(out_dir, "table12_ols_hc3_covariate_models.csv"), index=False)

    print("[Step 4] Out-of-fold XAI importance, 3x3 stratification, Welch-Holm contrasts, and HC3 OLS saved.")
    return {
        "perm_block": perm_block_df,
        "perm_indiv": perm_indiv_df,
        "matrix": matrix_df,
        "contrasts": contrasts_df,
        "ols": ols_df,
    }


if __name__ == "__main__":
    data = load_and_harmonize_dataset()
    run_xai_and_observational_models(data)
