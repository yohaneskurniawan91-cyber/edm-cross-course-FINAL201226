"""
Additional re-analysis: behavioural baseline and quiz-free EI, Holm family for Table 23, correlations, Final Exam threshold sensitivity, and Wilcoxon and EI-to-timing values.

Runs locally on the archived dataset (student data: do not send to external services).
Reuses the repository's own functions from src/utils.py so that results are comparable
with the published tables. Each block first reproduces a value already reported in the manuscript
(validation), then computes the new quantity.

Outputs (CSV/JSON) go to results/tables/.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(REPO, "results", "tables")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "src"))
os.chdir(REPO)

from utils import (  # noqa: E402
    ALL_BEHAVIORAL_FEATURES,
    FORMATIVE_Z,
    FULL_12_FEATURES,
    RANDOM_STATE,
    SES_FEATURES,
    TEMPORAL_FEATURES,
    VOLUME_FEATURES,
    fold_standardize_formative,
    load_and_harmonize_dataset,
)

COURSES = ["MK_1", "MK_2", "MK_3"]
N_BOOT = 2000


def get_clf(key):
    if key == "Logistic_L2":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE))
    if key == "RF_d8":
        return RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1)
    if key == "HistGB_d4":
        return HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
        )
    raise ValueError(key)


def quiz_free_frame(df):
    """Same definition as src/11_additional_checks.py: feedback = ESS motivation only; EI recomputed."""
    d = df.copy()
    base_fb = np.clip((d["ess_motivation_score"] - 1.0) / 4.0 * 100.0, 0.0, 100.0)
    d["ses_feedback_pct"] = base_fb
    d["student_engagement_score"] = np.clip(
        0.30 * d["ses_interaction_pct"] + 0.30 * d["ses_feedback_pct"] + 0.40 * d["ses_attendance_pct"],
        0.0,
        100.0,
    )
    return d


def loco_oof(df, feats, model, mode, target="final_exam_risk"):
    """Leave-one-course-out out-of-fold probabilities with the repository's fold-wise standardisation."""
    oof = np.zeros(len(df))
    c = df["course_id"].values
    for held in COURSES:
        te = c == held
        tr_df, te_df = fold_standardize_formative(df[~te], df[te], mode=mode)
        clf = get_clf(model)
        clf.fit(tr_df[feats].values, tr_df[target].values)
        oof[te] = clf.predict_proba(te_df[feats].values)[:, 1]
    return oof


def pooled_auc(y, s, c):
    return roc_auc_score(y, s)


def macro_auc(y, s, c):
    vals = []
    for k in COURSES:
        m = c == k
        if len(np.unique(y[m])) == 2:
            vals.append(roc_auc_score(y[m], s[m]))
    return float(np.mean(vals))


def paired_bootstrap(y, c, sa, sb, metric, n=N_BOOT, seed=RANDOM_STATE):
    """Course-stratified paired bootstrap, same resampling order as utils.course_stratified_paired_bootstrap."""
    rng = np.random.default_rng(seed)
    idx = {k: np.where(c == k)[0] for k in np.unique(c)}
    point = metric(y, sa, c) - metric(y, sb, c)
    diffs = np.empty(n)
    for b in range(n):
        si = np.concatenate([rng.choice(v, size=len(v), replace=True) for v in idx.values()])
        diffs[b] = metric(y[si], sa[si], c[si]) - metric(y[si], sb[si], c[si])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided floor 2/n (smallest non-zero two-sided value with n replicates)
    p = max(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)), 2.0 / n)
    return {"delta": float(point), "ci_low": float(lo), "ci_high": float(hi), "p_boot": float(min(p, 1.0))}


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj


def main():
    report = {}
    df = load_and_harmonize_dataset("data/dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv", verify_hash=True)
    df = df.sort_values(["course_id", "class_id", "student_id"]).reset_index(drop=True)
    y = df["final_exam_risk"].values
    c = df["course_id"].values
    dq = quiz_free_frame(df)

    # ------------------------------------------------------------------
    # Validation: reproduce values already in the manuscript before using new results
    # ------------------------------------------------------------------
    val = {}
    s_full_src = loco_oof(df, FULL_12_FEATURES, "Logistic_L2", "source_only_pooled")
    val["full_logistic_source_pooled_AUC (expect 0.9429)"] = round(pooled_auc(y, s_full_src, c), 4)
    s_form_src = loco_oof(df, FORMATIVE_Z, "Logistic_L2", "source_only_pooled")
    val["formative_logistic_source_pooled_AUC (expect 0.9174)"] = round(pooled_auc(y, s_form_src, c), 4)
    s_mid_src = loco_oof(df, ["mid_exam_z"], "Logistic_L2", "source_only_pooled")
    val["midexam_logistic_source_pooled_AUC (expect 0.8967)"] = round(pooled_auc(y, s_mid_src, c), 4)
    s_b3a_within = loco_oof(df, ALL_BEHAVIORAL_FEATURES, "Logistic_L2", "within_course_loco")
    val["baseline3a_within_macro_AUC (expect 0.9196)"] = round(macro_auc(y, s_b3a_within, c), 4)
    val["baseline3a_within_pooled_AUC (expect 0.9063)"] = round(pooled_auc(y, s_b3a_within, c), 4)
    s_mid_within = loco_oof(df, ["mid_exam_z"], "Logistic_L2", "within_course_loco")
    val["baseline2_within_macro_AUC (expect 0.9027)"] = round(macro_auc(y, s_mid_within, c), 4)
    val["baseline2_within_pooled_AUC (expect 0.8748)"] = round(pooled_auc(y, s_mid_within, c), 4)
    report["validation"] = val

    # ------------------------------------------------------------------
    # Behavioural-only baseline (as defined) and quiz-free version
    # ------------------------------------------------------------------
    s_b3a_src = loco_oof(df, ALL_BEHAVIORAL_FEATURES, "Logistic_L2", "source_only_pooled")
    s_b3a_qf_src = loco_oof(dq, ALL_BEHAVIORAL_FEATURES, "Logistic_L2", "source_only_pooled")
    s_b3a_qf_within = loco_oof(dq, ALL_BEHAVIORAL_FEATURES, "Logistic_L2", "within_course_loco")
    s_abl1_src = loco_oof(df, VOLUME_FEATURES, "HistGB_d4", "source_only_pooled")
    s_abl1_within = loco_oof(df, VOLUME_FEATURES, "HistGB_d4", "within_course_loco")

    scen = []

    def add_scen(name, norm, s):
        scen.append({
            "scenario": name,
            "normalization": norm,
            "pooled_AUC": round(pooled_auc(y, s, c), 4),
            "macro_AUC": round(macro_auc(y, s, c), 4),
        })

    add_scen("Formative only (logistic)", "source_only", s_form_src)
    add_scen("Mid-exam only (logistic)", "source_only", s_mid_src)
    add_scen("Behavioural as defined, Baseline 3a (logistic)", "source_only", s_b3a_src)
    add_scen("Behavioural quiz-free (logistic)", "source_only", s_b3a_qf_src)
    add_scen("Clicks and logins only, Ablation 1 (HistGB)", "source_only", s_abl1_src)
    add_scen("Full 12 (logistic)", "source_only", s_full_src)
    add_scen("Mid-exam only (logistic)", "within_course", s_mid_within)
    add_scen("Behavioural as defined, Baseline 3a (logistic)", "within_course", s_b3a_within)
    add_scen("Behavioural quiz-free (logistic)", "within_course", s_b3a_qf_within)
    add_scen("Clicks and logins only, Ablation 1 (HistGB)", "within_course", s_abl1_within)
    scen_df = pd.DataFrame(scen)
    scen_df.to_csv(os.path.join(OUT, "supp_quiz_free_scenario_metrics.csv"), index=False)

    contrasts = [
        ("Behavioural as defined minus mid-exam only", "source_only", s_b3a_src, s_mid_src),
        ("Behavioural as defined minus formative only", "source_only", s_b3a_src, s_form_src),
        ("Behavioural quiz-free minus mid-exam only", "source_only", s_b3a_qf_src, s_mid_src),
        ("Behavioural quiz-free minus formative only", "source_only", s_b3a_qf_src, s_form_src),
        ("Full 12 minus mid-exam only", "source_only", s_full_src, s_mid_src),
        ("Behavioural as defined minus Baseline 2 (within-course)", "within_course", s_b3a_within, s_mid_within),
        ("Behavioural quiz-free minus Baseline 2 (within-course)", "within_course", s_b3a_qf_within, s_mid_within),
        ("Behavioural as defined minus Baseline 2 (within-course), Ablation 1 HistGB", "within_course", s_abl1_within, s_mid_within),
    ]
    crow = []
    for name, norm, sa, sb in contrasts:
        for mname, mfn in [("pooled_AUC", pooled_auc), ("macro_AUC", macro_auc)]:
            r = paired_bootstrap(y, c, sa, sb, mfn)
            crow.append({"contrast": name, "normalization": norm, "metric": mname, **{k: round(v, 4) for k, v in r.items()}})
    crow_df = pd.DataFrame(crow)
    # Holm across the pooled-AUC contrasts computed here (family = these 8 contrasts)
    pooled_rows = crow_df.index[crow_df["metric"] == "pooled_AUC"]
    crow_df.loc[pooled_rows, "p_holm_pooled_family"] = np.round(holm(crow_df.loc[pooled_rows, "p_boot"].values), 4)
    crow_df.to_csv(os.path.join(OUT, "supp_quiz_free_contrasts.csv"), index=False)

    # ------------------------------------------------------------------
    # Holm family used for Table 23 (Welch contrasts, 7 across strata)
    # ------------------------------------------------------------------
    raw = np.array([0.5594, 0.3896, 0.0939, 0.9787, 0.0006, 0.2567, 0.0054])
    holm7 = holm(raw)
    holm3 = holm(raw[4:7])
    report["holm_table23"] = {
        "raw_p": raw.tolist(),
        "holm_family_of_7": np.round(holm7, 4).tolist(),
        "holm_family_of_3_active_only": np.round(holm3, 4).tolist(),
        "reported_in_table_11": [0.4695, 1.0, 1.0, 1.0, 0.0044, 1.0, 0.0327],
    }

    # ------------------------------------------------------------------
    # Correlations quoted in Figure 1C and Section 3.9
    # ------------------------------------------------------------------
    r_sd_exam = float(np.corrcoef(df["access_interval_std_days"], df["final_exam_score"])[0, 1])
    r_ontime_sd = float(np.corrcoef(df["on_time_submission_ratio"], df["access_interval_std_days"])[0, 1])
    r_ei_sd = float(np.corrcoef(df["student_engagement_score"], df["access_interval_std_days"])[0, 1])
    report["correlations"] = {
        "r_access_sd_vs_final_exam_score": round(r_sd_exam, 4),
        "r_on_time_ratio_vs_access_sd": round(r_ontime_sd, 4),
        "r_ei_vs_access_sd": round(r_ei_sd, 4),
    }

    # ------------------------------------------------------------------
    # Sensitivity of the Final Exam threshold (60, 65, 70)
    # ------------------------------------------------------------------
    thr_rows = []
    for thr in [60, 65, 70]:
        tgt = f"tgt_{thr}"
        dfx = df.copy()
        dfx[tgt] = (dfx["final_exam_score"] < thr).astype(int)
        yy = dfx[tgt].values
        prev = float(yy.mean())
        for model in ["Logistic_L2", "RF_d8"]:
            s_f = loco_oof(dfx, FORMATIVE_Z, model, "source_only_pooled", target=tgt)
            s_u = loco_oof(dfx, FULL_12_FEATURES, model, "source_only_pooled", target=tgt)
            r = paired_bootstrap(yy, c, s_u, s_f, pooled_auc)
            thr_rows.append({
                "threshold": f"< {thr}",
                "prevalence_pct": round(100 * prev, 2),
                "model": model,
                "pooled_AUC_formative": round(pooled_auc(yy, s_f, c), 4),
                "pooled_AUC_full": round(pooled_auc(yy, s_u, c), 4),
                "delta_pooled": round(r["delta"], 4),
                "ci_low": round(r["ci_low"], 4),
                "ci_high": round(r["ci_high"], 4),
                "p_boot": round(r["p_boot"], 4),
                "macro_AUC_formative": round(macro_auc(yy, s_f, c), 4),
                "macro_AUC_full": round(macro_auc(yy, s_u, c), 4),
            })
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(os.path.join(OUT, "supp_threshold_sensitivity.csv"), index=False)

    # ------------------------------------------------------------------
    # Values needed to describe the Wilcoxon test and the EI-to-timing differences
    # ------------------------------------------------------------------
    t20 = pd.read_csv("results/tables/table20_regularity_ei_scenarios.csv") if os.path.exists(
        "results/tables/table20_regularity_ei_scenarios.csv") else None
    report["note"] = (
        "Wilcoxon in src/02 compares HistGB d4 vs RF d8 (full 12-predictor models) on the 10 GroupKFold classes, "
        "using counts of correct classifications (W = 2.5, p = 0.0391 uncoupled) and class accuracy proportions "
        "(p = 0.0312). Weighted target: W = 2.0, p = 0.0156 (counts)."
    )
    if t20 is not None:
        report["table20_columns"] = list(t20.columns)

    with open(os.path.join(OUT, "supp_summary.json"), "w") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)

    print("VALIDATION")
    for k, v in val.items():
        print(f"  {k}: {v}")
    print("\nSCENARIOS")
    print(scen_df.to_string(index=False))
    print("\nCONTRASTS")
    print(crow_df.to_string(index=False))
    print("\nTHRESHOLD SENSITIVITY")
    print(thr_df.to_string(index=False))
    print("\nHolm (table 23)")
    print(json.dumps(report["holm_table23"], indent=2))
    print("\nCorrelations")
    print(json.dumps(report["correlations"], indent=2))


if __name__ == "__main__":
    main()
