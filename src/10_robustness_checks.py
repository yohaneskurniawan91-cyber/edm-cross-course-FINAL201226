"""
Stage 10: robustness checks.

  (a) Hyperparameter robustness. Source-only LOCO-CV, full vs formative-only,
      over alternative regularization (logistic C) and depth settings (RF and HistGB).
      Output: table21_hyperparameter_robustness.csv
  (b) Decision-curve net benefit. Full logistic model, source-only LOCO-CV,
      compared with formative-only and with treat-all / treat-none.
      Output: table22_net_benefit.csv
  (c) Triage identity check. Counts students whose flag status differs when
      the access-SD criterion is added at its lower grid bound (0.5 days), using the cut-offs
      selected by the F1 objective in each held-out course.
      Output: table22b_triage_identity.csv
  (d) Holm correction by family. Table 5 contrasts corrected separately for
      primary and post hoc families.
      Output: table14c_holm_by_family.csv

Usage (from repository root):
    python src/10_robustness_checks.py
"""
import os
import sys
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (  # noqa: E402
    FORMATIVE_Z,
    RANDOM_STATE,
    fold_standardize_formative,
    holm_bonferroni_adjust,
    load_and_harmonize_dataset,
)

s08 = import_module("08_supplementary_analyses")
s03 = import_module("03_loco_cv_ablations_and_calibration")
FULL = s03.FULL_12_FEATURES
OUT = s08.OUT
CSV = s08.CSV
NORM = "source_only_pooled"


def build(family, setting):
    if family == "Logistic":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=setting, max_iter=1000, random_state=RANDOM_STATE))
    if family == "RF":
        return RandomForestClassifier(n_estimators=200, max_depth=setting,
                                      random_state=RANDOM_STATE, n_jobs=1)
    if family == "HistGB":
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=setting,
                                              l2_regularization=1.0, random_state=RANDOM_STATE)
    raise ValueError(family)


def oof(df, feats, family, setting):
    p = np.full(len(df), np.nan)
    courses = df["course_id"].values
    for held in np.unique(courses):
        tr = df[courses != held].reset_index(drop=True)
        m = courses == held
        te = df[m].reset_index(drop=True)
        tr2, te2 = fold_standardize_formative(tr, te, mode=NORM)
        clf = build(family, setting)
        clf.fit(tr2[feats].values, tr2["final_exam_risk"].values)
        p[m] = clf.predict_proba(te2[feats].values)[:, 1]
    return p


def hyperparameter_robustness(df, y, courses):
    grid = {
        "Logistic": [0.1, 1.0, 10.0],     # inverse regularization strength C (primary = 1.0)
        "RF": [4, 8, 12],                 # max depth (primary = 8)
        "HistGB": [3, 4, 6],              # max depth (primary = 4)
    }
    rows = []
    for fam, settings in grid.items():
        for s in settings:
            pf = oof(df, FORMATIVE_Z, fam, s)
            pu = oof(df, FULL, fam, s)
            a = s08.paired_bootstrap(y, courses, pu, pf, s08.pooled_auc)
            f = s08.paired_bootstrap(y, courses, pu, pf, s08.macro_f1)
            rows.append({
                "family": fam,
                "setting": s,
                "primary_setting": s in (1.0, 8, 4) and (
                    (fam == "Logistic" and s == 1.0) or (fam == "RF" and s == 8) or (fam == "HistGB" and s == 4)),
                "pooled_AUC_formative": round(s08.pooled_auc(y, pf, courses), 4),
                "pooled_AUC_full": round(s08.pooled_auc(y, pu, courses), 4),
                "delta_pooled_AUC": round(a["delta"], 4),
                "ci_low": round(a["ci_low"], 4),
                "ci_high": round(a["ci_high"], 4),
                "delta_macro_F1": round(f["delta"], 4),
                "F1_ci_low": round(f["ci_low"], 4),
                "F1_ci_high": round(f["ci_high"], 4),
            })
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "table21_hyperparameter_robustness.csv"), index=False)
    return out


def net_benefit(df, y, courses):
    pu = oof(df, FULL, "Logistic", 1.0)
    pf = oof(df, FORMATIVE_Z, "Logistic", 1.0)
    n = len(y)
    prev = y.mean()
    rows = []
    for pt in np.round(np.arange(0.05, 0.81, 0.05), 2):
        w = pt / (1.0 - pt)
        def nb(p):
            flag = p >= pt
            tp = np.sum(flag & (y == 1))
            fp = np.sum(flag & (y == 0))
            return tp / n - fp / n * w
        rows.append({"threshold": pt,
                     "net_benefit_full_logistic": round(nb(pu), 4),
                     "net_benefit_formative_logistic": round(nb(pf), 4),
                     "net_benefit_treat_all": round(prev - (1 - prev) * w, 4),
                     "net_benefit_treat_none": 0.0})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "table22_net_benefit.csv"), index=False)
    return out


def triage_identity(df, y, courses):
    t16b = pd.read_csv(os.path.join(OUT, "table16b_nested_triage_selected_cutoffs.csv"))
    rows = []
    for held in np.unique(courses):
        sel = t16b[(t16b.inner_objective == "f1") & (t16b.held_out_course == held)].iloc[0]
        cuts2 = (sel.mid_z_cut, sel.EI_cut, 0.0)
        cuts3 = (sel.mid_z_cut, sel.EI_cut, sel.access_SD_cut)
        te_mask = courses == held
        train = df[~te_mask]
        test = df[te_mask]
        f2 = s08.triage_flags(train, test, cuts2)
        f3 = s08.triage_flags(train, test, cuts3)
        sd_low = int(np.sum(test["access_interval_std_days"].values <= sel.access_SD_cut))
        rows.append({
            "held_out_course": held,
            "mid_z_cut": sel.mid_z_cut, "EI_cut": sel.EI_cut, "access_SD_cut": sel.access_SD_cut,
            "students": int(te_mask.sum()),
            "students_with_SD_at_or_below_cut": sd_low,
            "flags_two_criteria": int(f2.sum()),
            "flags_three_criteria": int(f3.sum()),
            "flags_changed_by_SD_criterion": int(np.sum(f2 != f3)),
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "table22b_triage_identity.csv"), index=False)
    return out


def holm_by_family():
    t14 = pd.read_csv(os.path.join(OUT, "table14_source_only_bootstrap_contrasts.csv"))
    t14["family_group"] = np.where(t14["role"].str.startswith("primary"), "primary", "post hoc")
    t14["p_holm_within_group"] = np.nan
    for g in ["primary", "post hoc"]:
        m = t14["family_group"] == g
        t14.loc[m, "p_holm_within_group"] = np.round(
            holm_bonferroni_adjust(t14.loc[m, "p_bootstrap"].tolist()), 4)
    t14.to_csv(os.path.join(OUT, "table14c_holm_by_family.csv"), index=False)
    return t14


def main():
    df = load_and_harmonize_dataset(CSV, verify_hash=True).reset_index(drop=True)
    y = df["final_exam_risk"].values.astype(int)
    courses = df["course_id"].values
    os.makedirs(OUT, exist_ok=True)
    print("== (a) hyperparameter robustness")
    print(hyperparameter_robustness(df, y, courses).to_string(index=False))
    print("== (b) net benefit")
    print(net_benefit(df, y, courses).to_string(index=False))
    print("== (c) triage identity")
    print(triage_identity(df, y, courses).to_string(index=False))
    print("== (d) Holm by family")
    print(holm_by_family().to_string(index=False))
    print("STAGE 10 COMPLETED")


if __name__ == "__main__":
    main()
