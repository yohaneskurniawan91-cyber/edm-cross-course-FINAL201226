"""
Stage 8: supplementary analyses (source-only contrasts, calibration, nested triage, Riley sample size).

Source-only (deployable) normalization is the PRIMARY LOCO-CV analysis.
Within-course LOCO normalization (transductive) is retained as a sensitivity analysis.

Outputs (manuscript table numbers in parentheses):
  table14_source_only_bootstrap_contrasts.csv   Primary contrasts, full vs formative-only, three model
                                                families (Table 4d); full vs mid-exam-only baseline (post hoc).
  table14b_source_only_scenario_metrics.csv     Source-only scenario metrics with a check against table04.
  table15_calibration_slope_intercept.csv       Calibration slope and intercept (Table 6b).
  table16_nested_triage_validation.csv          Nested course-wise triage vs a-priori rule (Table 8c).
  table16b_nested_triage_selected_cutoffs.csv   Selected cut-offs per held-out course and objective.
  table16c_nested_two_criteria.csv              Primary two-criterion nested triage (Table 8c).
  table16d_two_criteria_selected_cutoffs.csv    Selected two-criterion cut-offs per course.
  table17_riley_sample_size.csv                 Riley et al. (2020) criterion 1 (Table 2b).

Usage (from repository root):
    python src/08_supplementary_analyses.py
"""

import os
import sys
from itertools import product

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (  # noqa: E402
    FORMATIVE_Z,
    FULL_12_FEATURES,
    RANDOM_STATE,
    fold_standardize_formative,
    holm_bonferroni_adjust,
    load_and_harmonize_dataset,
)
from importlib import import_module  # noqa: E402

s03 = import_module("03_loco_cv_ablations_and_calibration")
get_classifier = s03.get_classifier

OUT = "results/tables"
CSV = "data/dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv"
N_BOOT = 2000
FAMILIES = {"Logistic_L2": "Logistic (L2)", "RF_d8": "Random Forest (depth 8)", "HistGB_d4": "HistGB (depth 4)"}


# ---------------------------------------------------------------- out-of-fold predictions
def loco_oof(df: pd.DataFrame, features, mode: str, model_key: str) -> np.ndarray:
    """Leave-one-course-out out-of-fold probabilities. Course identity is not a feature."""
    oof = np.full(len(df), np.nan)
    courses = df["course_id"].values
    for held in np.unique(courses):
        tr = df[courses != held].reset_index(drop=True)
        te_mask = courses == held
        te = df[te_mask].reset_index(drop=True)
        tr2, te2 = fold_standardize_formative(tr, te, mode=mode)
        clf = get_classifier(model_key)
        clf.fit(tr2[features].values, tr2["final_exam_risk"].values)
        oof[te_mask] = clf.predict_proba(te2[features].values)[:, 1]
    return oof


# ---------------------------------------------------------------- metrics: f(y, p, course)
def pooled_auc(y, p, c):
    return float(roc_auc_score(y, p))


def macro_auc(y, p, c):
    return float(np.mean([roc_auc_score(y[c == k], p[c == k]) for k in np.unique(c)]))


def macro_f1(y, p, c):
    return float(np.mean([f1_score(y[c == k], (p[c == k] >= 0.5).astype(int), zero_division=0)
                          for k in np.unique(c)]))


def macro_brier(y, p, c):
    return float(np.mean([brier_score_loss(y[c == k], p[c == k]) for k in np.unique(c)]))


# ---------------------------------------------------------------- course-stratified bootstrap
def paired_bootstrap(y, courses, a, b, metric, seed=RANDOM_STATE, n_boot=N_BOOT):
    """Resample students with replacement within each course; course labels travel with each draw."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(courses)
    idx = {k: np.where(courses == k)[0] for k in uniq}
    point = metric(y, a, courses) - metric(y, b, courses)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        s = np.concatenate([rng.choice(idx[k], size=len(idx[k]), replace=True) for k in uniq])
        diffs[i] = metric(y[s], a[s], courses[s]) - metric(y[s], b[s], courses[s])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_le, p_ge = np.mean(diffs <= 0), np.mean(diffs >= 0)
    p_val = min(max(2.0 * min(p_le, p_ge), 2.0 / n_boot), 1.0)  # two-sided floor 2/B
    return {"delta": float(point), "ci_low": float(lo), "ci_high": float(hi), "p": float(p_val)}


# ---------------------------------------------------------------- table 14 / 14b
def table14_and_14b(df, y, courses):
    within_base2 = loco_oof(df, ["mid_exam_z"], "within_course_loco", "Logistic_L2")
    comparisons, scen_rows = [], []
    for key, label in FAMILIES.items():
        src_full = loco_oof(df, FULL_12_FEATURES, "source_only_pooled", key)
        src_form = loco_oof(df, FORMATIVE_Z, "source_only_pooled", key)
        for mname, fn in [("pooled_AUC", pooled_auc), ("macro_AUC", macro_auc), ("macro_F1_0.50", macro_f1)]:
            comparisons.append((f"{label}: full vs formative-only (source-only)", mname,
                                src_full, src_form, fn, "primary (RQ1)"))
        # The mixed-arm RQ2 contrast (source-only full vs within-course mid-exam)
        # was removed: its two arms use different normalization, so it is not a
        # like-for-like comparison. Like-for-like RQ2 contrasts are in table24
        # (source-only) and in the within-course post hoc table (Table 9).
        for name, arr in [("formative_only", src_form), ("full", src_full)]:
            scen_rows.append({
                "family": label, "scenario": name, "normalization": "source_only_pooled",
                "macro_AUC": round(macro_auc(y, arr, courses), 4),
                "pooled_AUC": round(pooled_auc(y, arr, courses), 4),
                "macro_F1_0.50": round(macro_f1(y, arr, courses), 4),
                "macro_Brier": round(macro_brier(y, arr, courses), 4),
            })

    raw = []
    for contrast, mname, a, b, fn, role in comparisons:
        r = paired_bootstrap(y, courses, a, b, fn)
        raw.append({"contrast": contrast, "metric": mname, "role": role,
                    "delta": round(r["delta"], 4), "ci_low": round(r["ci_low"], 4),
                    "ci_high": round(r["ci_high"], 4), "p_bootstrap": round(r["p"], 4)})
    t14 = pd.DataFrame(raw)
    t14["p_holm_all_contrasts"] = holm_bonferroni_adjust(t14["p_bootstrap"].tolist())
    t14.to_csv(os.path.join(OUT, "table14_source_only_bootstrap_contrasts.csv"), index=False)

    t14b = pd.DataFrame(scen_rows)
    ref = pd.read_csv(os.path.join(OUT, "table04_loco_cv_ablations_uncoupled.csv"))
    ref = ref[ref["normalization"] == "source_only_pooled"]
    checks = []
    for _, r in t14b.iterrows():
        key = next(k for k, v in FAMILIES.items() if v == r["family"])
        pref = "Full" if r["scenario"] == "full" else "Formative"
        tag = {"Logistic_L2": "Logistic", "RF_d8": "RF_d8", "HistGB_d4": "HistGB_d4"}[key]
        match = ref[ref["scenario"].str.startswith(f"Sensitivity_SourceOnly_{pref}_") &
                    ref["scenario"].str.endswith(tag)]
        checks.append(round(float(match["macro_auc"].iloc[0]) - r["macro_AUC"], 4) if len(match) else np.nan)
    t14b["check_vs_table04_macroAUC_diff"] = checks
    t14b.to_csv(os.path.join(OUT, "table14b_source_only_scenario_metrics.csv"), index=False)
    print(t14.to_string(index=False))
    print(t14b.to_string(index=False))


# ---------------------------------------------------------------- table 15
def table15_calibration(df, y):
    rows = []
    for label, mode in [("Source-only (primary)", "source_only_pooled"),
                        ("Within-course (sensitivity)", "within_course_loco")]:
        p = np.clip(loco_oof(df, FULL_12_FEATURES, mode, "Logistic_L2"), 1e-6, 1 - 1e-6)
        X = sm.add_constant(np.log(p / (1 - p)))
        fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
        rows.append({
            "normalization": label,
            "calibration_intercept": round(fit.params[0], 3),
            "intercept_ci_low": round(fit.params[0] - 1.96 * fit.bse[0], 3),
            "intercept_ci_high": round(fit.params[0] + 1.96 * fit.bse[0], 3),
            "calibration_slope": round(fit.params[1], 3),
            "slope_ci_low": round(fit.params[1] - 1.96 * fit.bse[1], 3),
            "slope_ci_high": round(fit.params[1] + 1.96 * fit.bse[1], 3),
            "mean_predicted": round(float(p.mean()), 4),
            "observed_prevalence": round(float(y.mean()), 4),
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "table15_calibration_slope_intercept.csv"), index=False)
    print(out.to_string(index=False))


# ---------------------------------------------------------------- table 16 / 16b
def triage_flags(train, test, cuts):
    c_mz, c_ses, c_sd = cuts
    mu = train["mid_exam_score"].mean()
    sd = train["mid_exam_score"].std(ddof=1)
    z = (test["mid_exam_score"] - mu) / sd
    return ((z < c_mz) & (test["student_engagement_score"] < c_ses)
            & (test["access_interval_std_days"] > c_sd)).astype(int).values


def select_cutoffs(df, courses, held, grid, objective):
    """Inner leave-one-training-course-out selection; the held-out course is never used."""
    tr_courses = [c for c in np.unique(courses) if c != held]
    best, best_score = None, -np.inf
    best_fallback, best_prec = None, -np.inf
    for cuts in grid:
        y_all, f_all = [], []
        for inner_held in tr_courses:
            inner_tr = df[(courses != held) & (courses != inner_held)]
            inner_te = df[courses == inner_held]
            y_all.append(inner_te["final_exam_risk"].values)
            f_all.append(triage_flags(inner_tr, inner_te, cuts))
        yi, fi = np.concatenate(y_all), np.concatenate(f_all)
        prec = precision_score(yi, fi, zero_division=0)
        rec = recall_score(yi, fi, zero_division=0)
        if prec > best_prec:
            best_prec, best_fallback = prec, cuts
        if objective == "f1":
            score = f1_score(yi, fi, zero_division=0)
        else:
            score = rec if (prec >= 0.90 and fi.sum() > 0) else -np.inf
        if score > best_score:
            best_score, best = score, cuts
    if best is None or best_score == -np.inf:
        best, best_score = best_fallback, -np.inf
    return best, best_score


def table16_nested_triage(df, y):
    courses = df["course_id"].values
    mz_grid = [round(x, 2) for x in np.arange(-1.5, 2.01, 0.25)]   # 15 values, step 0.25
    ei_grid = [float(x) for x in np.arange(40.0, 75.01, 5.0)]      # 8 values, step 5
    sd_grid = [round(x, 2) for x in np.arange(0.5, 5.01, 0.5)]     # 10 values, step 0.5
    grid = list(product(mz_grid, ei_grid, sd_grid))
    results, chosen_all = {}, {}
    for objective in ["f1", "recall_at_precision_0.90"]:
        flags_nested = np.zeros(len(df), dtype=int)
        chosen = []
        for held in np.unique(courses):
            te_mask = courses == held
            best, score = select_cutoffs(df, courses, held, grid, objective)
            chosen.append((held, best, round(float(score), 4)))
            flags_nested[te_mask] = triage_flags(df[courses != held], df[te_mask], best)
        results[objective] = flags_nested
        chosen_all[objective] = chosen

    zin, _ = fold_standardize_formative(df, df, mode="within_course_in_sample")
    descriptive = ((zin["mid_exam_z"].values < 0.0)
                   & (df["student_engagement_score"].values < 60.0)
                   & (df["access_interval_std_days"].values > 2.5)).astype(int)
    rows = []
    for label, f in [("Nested cut-offs, inner objective F1", results["f1"]),
                     ("Nested cut-offs, inner objective recall s.t. precision >= 0.90",
                      results["recall_at_precision_0.90"]),
                     ("A-priori descriptive rule (in-sample)", descriptive)]:
        rows.append({"rule": label, "flagged_pct": round(100 * f.mean(), 2),
                     "precision": round(100 * precision_score(y, f), 2),
                     "recall": round(100 * recall_score(y, f), 2),
                     "accuracy": round(100 * accuracy_score(y, f), 2),
                     "f1": round(f1_score(y, f), 4)})
    edge = {k: sum(1 for _, c, _ in v if c[0] in (mz_grid[0], mz_grid[-1]) or c[1] in (ei_grid[0], ei_grid[-1]) or c[2] in (sd_grid[0], sd_grid[-1]))
            for k, v in chosen_all.items()}
    out = pd.DataFrame(rows)
    out["inner_folds_on_grid_edge"] = [edge["f1"], edge["recall_at_precision_0.90"], None]
    out.to_csv(os.path.join(OUT, "table16_nested_triage_validation.csv"), index=False)
    sel = []
    for obj, v in chosen_all.items():
        for held, c, sc in v:
            sel.append({"inner_objective": obj, "held_out_course": held, "mid_z_cut": c[0],
                        "EI_cut": c[1], "access_SD_cut": c[2], "inner_score": sc})
    pd.DataFrame(sel).to_csv(os.path.join(OUT, "table16b_nested_triage_selected_cutoffs.csv"), index=False)
    print(out.to_string(index=False))



def table16c_nested_two_criteria(df, y):
    """Two-criterion triage (mid-exam z and EI only). Access-SD is dropped: its
    lower grid bound excludes only 0.7% of students, so it is not identified.
    A fixed access-SD cut of 0.0 is used so triage_flags runs unchanged; since the
    minimum access SD in the data is 0.5 days, it excludes no student."""
    courses = df["course_id"].values
    mz_grid = [round(x, 2) for x in np.arange(-1.5, 2.01, 0.25)]
    ei_grid = [float(x) for x in np.arange(40.0, 75.01, 5.0)]
    grid = [(m, e, 0.0) for m in mz_grid for e in ei_grid]
    assert df["access_interval_std_days"].min() > 0.0
    results, chosen_all = {}, {}
    for objective in ["f1", "recall_at_precision_0.90"]:
        flags_nested = np.zeros(len(df), dtype=int)
        chosen = []
        for held in np.unique(courses):
            te_mask = courses == held
            best, score = select_cutoffs(df, courses, held, grid, objective)
            chosen.append((held, best, round(float(score), 4)))
            flags_nested[te_mask] = triage_flags(df[courses != held], df[te_mask], best)
        results[objective] = flags_nested
        chosen_all[objective] = chosen
    zin, _ = fold_standardize_formative(df, df, mode="within_course_in_sample")
    descriptive = ((zin["mid_exam_z"].values < 0.0)
                   & (df["student_engagement_score"].values < 60.0)).astype(int)
    rows = []
    for label, f in [("Nested two-criterion cut-offs, inner objective F1", results["f1"]),
                     ("Nested two-criterion cut-offs, inner objective recall s.t. precision >= 0.90",
                      results["recall_at_precision_0.90"]),
                     ("Two-criterion descriptive rule (in-sample)", descriptive)]:
        rows.append({"rule": label, "flagged_pct": round(100 * f.mean(), 2),
                     "precision": round(100 * precision_score(y, f), 2),
                     "recall": round(100 * recall_score(y, f), 2),
                     "accuracy": round(100 * accuracy_score(y, f), 2),
                     "f1": round(f1_score(y, f), 4)})
    edge = {k: sum(1 for _, c, _ in v if c[0] in (mz_grid[0], mz_grid[-1]) or c[1] in (ei_grid[0], ei_grid[-1]))
            for k, v in chosen_all.items()}
    out = pd.DataFrame(rows)
    out["inner_folds_on_grid_edge"] = [edge["f1"], edge["recall_at_precision_0.90"], None]
    out.to_csv(os.path.join(OUT, "table16c_nested_two_criteria.csv"), index=False)
    sel = []
    for obj, v in chosen_all.items():
        for held, c, sc in v:
            sel.append({"inner_objective": obj, "held_out_course": held, "mid_z_cut": c[0],
                        "EI_cut": c[1], "inner_score": sc})
    pd.DataFrame(sel).to_csv(os.path.join(OUT, "table16d_two_criteria_selected_cutoffs.csv"), index=False)
    print(out.to_string(index=False))


# ---------------------------------------------------------------- table 17
def table17_riley(df, y):
    tr2, _ = fold_standardize_formative(df, df, mode="within_course_in_sample")
    X = tr2[FULL_12_FEATURES].values
    X = (X - X.mean(axis=0)) / X.std(axis=0)  # standardize for convergence; likelihood-invariant
    model = sm.Logit(y, sm.add_constant(X)).fit(disp=0, method="bfgs", maxiter=2000, gtol=1e-8)
    assert model.mle_retvals.get("converged", True), "Riley model did not converge"
    null = sm.Logit(y, np.ones((len(y), 1))).fit(disp=0)
    n = len(y)
    r2_cs = 1 - np.exp(2 * (float(null.llf) - float(model.llf)) / n)
    S, p_params = 0.9, len(FULL_12_FEATURES)
    n_crit1 = p_params / ((S - 1) * np.log(1 - r2_cs / S))
    events = int(y.sum())
    out = pd.DataFrame([{
        "criterion": "Riley 1: shrinkage >= 0.9 (full logistic model)",
        "candidate_parameters": p_params, "R2_cs_apparent": round(float(r2_cs), 4),
        "required_n": int(np.ceil(n_crit1)), "observed_n": n, "events": events,
        "events_per_parameter": round(events / p_params, 2),
    }])
    out.to_csv(os.path.join(OUT, "table17_riley_sample_size.csv"), index=False)
    print(out.to_string(index=False))


def main():
    df = load_and_harmonize_dataset(CSV, verify_hash=True).reset_index(drop=True)
    y = df["final_exam_risk"].values.astype(int)
    courses = df["course_id"].values
    os.makedirs(OUT, exist_ok=True)
    table14_and_14b(df, y, courses)
    table15_calibration(df, y)
    table16_nested_triage(df, y)
    table16c_nested_two_criteria(df, y)
    table17_riley(df, y)
    print("STAGE 8 COMPLETED")


if __name__ == "__main__":
    main()
