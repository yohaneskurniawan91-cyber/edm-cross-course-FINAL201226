"""
Stage 11: additional checks (quiz-free EI, source-only mid-exam baseline, per-course calibration, class sizes).

Outputs (repository tables):
  table23_quiz_free_ei.csv         EI with the quiz term removed from the Feedback component.
  table23b_quiz_free_contrasts.csv Paired contrasts for the quiz-free scenarios.
  table24_source_only_mid_baseline.csv  RQ2 with the mid-exam-only baseline under source-only normalization.
  table25_per_course_calibration.csv    Per-course calibration-in-the-large and slope (source-only, logistic).
  table26_class_sizes.csv          Class sizes (quasi-identifier context).

Usage (from repository root):  python src/11_additional_checks.py
"""
import os
import sys
from importlib import import_module

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (  # noqa: E402
    FORMATIVE_Z, FULL_12_FEATURES, SES_FEATURES, TEMPORAL_FEATURES,
    load_and_harmonize_dataset,
)

s08 = import_module("08_supplementary_analyses")
loco_oof = s08.loco_oof
pooled_auc = s08.pooled_auc
macro_auc = s08.macro_auc
macro_f1 = s08.macro_f1
paired_bootstrap = s08.paired_bootstrap
CSV = s08.CSV
OUT = s08.OUT
NORM = "source_only_pooled"
FAMILIES = [("Logistic (L2)", "Logistic_L2"), ("Random Forest (depth 8)", "RF_d8"), ("HistGB (depth 4)", "HistGB_d4")]
METRICS = [("pooled_AUC", pooled_auc), ("macro_AUC", macro_auc), ("macro_F1_0.50", macro_f1)]


def clip01_100(x):
    return np.clip(x, 0.0, 100.0)


def quiz_free_frame(df):
    """Feedback = ESS motivation rescale only (quiz term removed); EI recomputed from its components."""
    d = df.copy()
    base_fb = clip01_100((d["ess_motivation_score"] - 1.0) / 4.0 * 100.0)
    d["ses_feedback_pct"] = base_fb
    d["student_engagement_score"] = clip01_100(
        0.30 * d["ses_interaction_pct"] + 0.30 * d["ses_feedback_pct"] + 0.40 * d["ses_attendance_pct"])
    return d


def main():
    df = load_and_harmonize_dataset(CSV, verify_hash=True).reset_index(drop=True)
    dq = quiz_free_frame(df)
    y = df["final_exam_risk"].values.astype(int)
    courses = df["course_id"].values
    os.makedirs(OUT, exist_ok=True)

    # ---- Quiz-free EI ------------------------------------------------
    scen = {
        "Formative_only": (df, FORMATIVE_Z),
        "Quiz_only": (df, ["quiz_z"]),
        "EI_only_with_quiz (as published)": (df, SES_FEATURES),
        "EI_only_quiz_free": (dq, SES_FEATURES),
        "Timing_only": (df, TEMPORAL_FEATURES),
        "Formative_plus_EI_quiz_free": (dq, FORMATIVE_Z + SES_FEATURES),
        "Formative_plus_EI_quiz_free_plus_Timing": (dq, FORMATIVE_Z + SES_FEATURES + TEMPORAL_FEATURES),
        "Full_12_quiz_free": (dq, FULL_12_FEATURES),
    }
    oof, rows = {}, []
    for fam, key in FAMILIES:
        for sname, (frame, feats) in scen.items():
            p = loco_oof(frame, feats, NORM, key)
            oof[(fam, sname)] = p
            rows.append({"family": fam, "scenario": sname, "n_predictors": len(feats),
                         "pooled_AUC": round(pooled_auc(y, p, courses), 4),
                         "macro_AUC": round(macro_auc(y, p, courses), 4),
                         "macro_F1_0.50": round(macro_f1(y, p, courses), 4)})
    t23 = pd.DataFrame(rows)
    t23.to_csv(os.path.join(OUT, "table23_quiz_free_ei.csv"), index=False)
    print(t23.to_string(index=False))

    contrasts = [
        ("Quiz-free EI added to formative", "Formative_plus_EI_quiz_free", "Formative_only", "decomposition"),
        ("Quiz-free EI and timing added to formative", "Formative_plus_EI_quiz_free_plus_Timing", "Formative_only", "decomposition"),
        ("Full 12 (quiz-free EI) vs formative", "Full_12_quiz_free", "Formative_only", "decomposition"),
        ("Quiz-free EI only vs timing only (no grades)", "EI_only_quiz_free", "Timing_only", "descriptive"),
        ("EI only with quiz vs quiz-free EI only", "EI_only_with_quiz (as published)", "EI_only_quiz_free", "descriptive"),
        ("Quiz only vs formative only", "Quiz_only", "Formative_only", "descriptive"),
    ]
    crow = []
    for fam, _ in FAMILIES:
        for cname, a, b, role in contrasts:
            for mname, mfn in METRICS:
                r = paired_bootstrap(y, courses, oof[(fam, a)], oof[(fam, b)], mfn)
                crow.append({"family": fam, "contrast": cname, "metric": mname, "role": role,
                             "delta": round(r["delta"], 4), "ci_low": round(r["ci_low"], 4),
                             "ci_high": round(r["ci_high"], 4), "p_bootstrap": round(r["p"], 4)})
    t23b = pd.DataFrame(crow)
    # Holm within metric across the 3 decomposition-role contrasts per family (primary-type)
    t23b["p_holm_within_metric"] = np.nan
    from utils import holm_bonferroni_adjust
    for mname, _ in METRICS:
        m = (t23b["metric"] == mname) & (t23b["role"] == "decomposition")
        adj = holm_bonferroni_adjust(t23b.loc[m, "p_bootstrap"].tolist())
        t23b.loc[m, "p_holm_within_metric"] = np.round(adj, 4)
    t23b.to_csv(os.path.join(OUT, "table23b_quiz_free_contrasts.csv"), index=False)
    print(t23b.to_string(index=False))

    # ---- Source-only mid-exam-only baseline (like-for-like RQ2) ------
    rq2 = []
    for fam, key in FAMILIES:
        p_mid = loco_oof(df, ["mid_exam_z"], NORM, key)
        p_full = oof.get((fam, "Full_12_quiz_free"))  # quiz-free full model (main result unchanged; see below)
        p_full_pub = loco_oof(df, FULL_12_FEATURES, NORM, key)
        for mname, mfn in [("pooled_AUC", pooled_auc), ("macro_AUC", macro_auc)]:
            r = paired_bootstrap(y, courses, p_full_pub, p_mid, mfn)
            rq2.append({"family": fam, "metric": mname, "full_source_only": round(mfn(y, p_full_pub, courses), 4),
                        "mid_exam_only_source_only": round(mfn(y, p_mid, courses), 4),
                        "delta": round(r["delta"], 4), "ci_low": round(r["ci_low"], 4),
                        "ci_high": round(r["ci_high"], 4), "p_bootstrap": round(r["p"], 4)})
    t24 = pd.DataFrame(rq2)
    t24.to_csv(os.path.join(OUT, "table24_source_only_mid_baseline.csv"), index=False)
    print(t24.to_string(index=False))

    # ---- Per-course calibration (source-only, full logistic) --------
    p = loco_oof(df, FULL_12_FEATURES, NORM, "Logistic_L2")
    rng = np.random.default_rng(42)
    crows = []
    for k in np.unique(courses):
        m = courses == k
        yk, pk = y[m], np.clip(p[m], 1e-6, 1 - 1e-6)
        lp = np.log(pk / (1 - pk))

        def citl(a):
            return np.mean(1.0 / (1.0 + np.exp(-(lp + a)))) - yk.mean()
        a_hat = brentq(citl, -10, 10)  # intercept shift that matches mean prediction to observed prevalence
        slope = LogisticRegression(C=1e9, max_iter=1000).fit(lp.reshape(-1, 1), yk).coef_[0, 0]
        boots = []
        idx_all = np.arange(len(yk))
        for _ in range(500):
            ib = rng.choice(idx_all, size=len(idx_all), replace=True)
            if yk[ib].min() == yk[ib].max():
                continue
            boots.append(LogisticRegression(C=1e9, max_iter=1000).fit(lp[ib].reshape(-1, 1), yk[ib]).coef_[0, 0])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        crows.append({"course": k, "n": int(m.sum()), "observed_prevalence": round(yk.mean(), 4),
                      "mean_predicted": round(pk.mean(), 4),
                      "obs_minus_pred": round(yk.mean() - pk.mean(), 4),
                      "citl_logit_shift": round(a_hat, 3),
                      "calibration_slope": round(slope, 3),
                      "slope_ci_low": round(lo, 3), "slope_ci_high": round(hi, 3),
                      "pooled_slope_note": "logistic recalibration of the out-of-fold logit within held-out course"})
    t25 = pd.DataFrame(crows)
    t25.to_csv(os.path.join(OUT, "table25_per_course_calibration.csv"), index=False)
    print(t25.to_string(index=False))

    # ---- Class sizes -------------------------------------------------
    t26 = df.groupby(["course_id", "class_id"]).size().rename("n").reset_index()
    t26.to_csv(os.path.join(OUT, "table26_class_sizes.csv"), index=False)
    print(t26.to_string(index=False))
    print("min class size:", int(t26["n"].min()), "max:", int(t26["n"].max()))


if __name__ == "__main__":
    main()
