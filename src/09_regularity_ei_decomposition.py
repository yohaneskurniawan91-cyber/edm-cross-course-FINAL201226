"""
Stage 9: decomposition of the source-only LOCO-CV gains.

The primary gain (full multi-source vs formative-only) bundles three things: the
engagement index (EI) and its components, the access-regularity timing variables,
and the raw LMS volume. This stage separates them under the primary, deployable
normalization (source-only pooled statistics), with the same model families and the
same course-stratified paired bootstrap as stage 8.

Scenarios (all LOCO-CV, source-only normalization, no course identity as a feature):
  Formative_only                 mid_exam_z, assignment_z, quiz_z
  Formative_plus_Timing          + access SD, submission lead time, on-time ratio  (no EI)
  Formative_plus_EI              + EI and its three components                     (no timing)
  Formative_plus_EI_plus_Timing  + EI and timing                                    (no raw counts)
  Full_12                        all 12 predictors (includes raw LMS counts)
  EI_only_no_grades              EI and components only (no grades)
  Timing_only_no_grades          timing variables only (no grades)

Contrasts (paired course-stratified bootstrap, 2,000 replicates):
  primary decomposition rows (role = decomposition): each of the four augmented
  scenarios vs Formative_only, plus EI+timing vs EI, for each family.
  Holm correction is applied within each metric across the 4 x 3 = 12
  decomposition contrasts (EI+timing vs EI is reported uncorrected, as a descriptive contrast).
  The no-grades comparison (EI_only vs Timing_only) is descriptive.

Outputs (repository tables; manuscript table numbers to be assigned in the manuscript):
  table20_regularity_ei_scenarios.csv   Scenario metrics per family (source-only).
  table20b_regularity_ei_contrasts.csv  Paired contrasts with bootstrap CI, p, and Holm p.

Usage (from repository root):
    python src/09_regularity_ei_decomposition.py
"""
import os
import sys
from importlib import import_module

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (  # noqa: E402
    FORMATIVE_Z,
    FULL_12_FEATURES,
    load_and_harmonize_dataset,
    holm_bonferroni_adjust,
)
from utils import SES_FEATURES, TEMPORAL_FEATURES  # noqa: E402

s08 = import_module("08_supplementary_analyses")
loco_oof = s08.loco_oof
pooled_auc = s08.pooled_auc
macro_auc = s08.macro_auc
macro_f1 = s08.macro_f1
paired_bootstrap = s08.paired_bootstrap
CSV = s08.CSV
OUT = s08.OUT

NORM = "source_only_pooled"

SCENARIOS = {
    "Formative_only": FORMATIVE_Z,
    "Formative_plus_Timing": FORMATIVE_Z + TEMPORAL_FEATURES,
    "Formative_plus_EI": FORMATIVE_Z + SES_FEATURES,
    "Formative_plus_EI_plus_Timing": FORMATIVE_Z + SES_FEATURES + TEMPORAL_FEATURES,
    "Full_12": FULL_12_FEATURES,
    "EI_only_no_grades": SES_FEATURES,
    "Timing_only_no_grades": TEMPORAL_FEATURES,
}

FAMILIES = [
    ("Logistic (L2)", "Logistic_L2"),
    ("Random Forest (depth 8)", "RF_d8"),
    ("HistGB (depth 4)", "HistGB_d4"),
]

DECOMPOSITION = [
    ("Timing added to formative", "Formative_plus_Timing", "Formative_only"),
    ("EI added to formative", "Formative_plus_EI", "Formative_only"),
    ("EI and timing added to formative", "Formative_plus_EI_plus_Timing", "Formative_only"),
    ("Full 12-predictor model vs formative", "Full_12", "Formative_only"),
]
DESCRIPTIVE = [
    ("Timing added to formative + EI (vs formative + EI)", "Formative_plus_EI_plus_Timing", "Formative_plus_EI"),
    ("EI-only vs timing-only (no grades)", "EI_only_no_grades", "Timing_only_no_grades"),
]

METRICS = [("pooled_AUC", pooled_auc), ("macro_F1_0.50", macro_f1)]


def main():
    df = load_and_harmonize_dataset(CSV, verify_hash=True).reset_index(drop=True)
    y = df["final_exam_risk"].values.astype(int)
    courses = df["course_id"].values
    os.makedirs(OUT, exist_ok=True)

    # 1. Out-of-fold predictions and scenario metrics
    rows = []
    oof = {}
    for fam_label, key in FAMILIES:
        for sname, feats in SCENARIOS.items():
            p = loco_oof(df, feats, NORM, key)
            oof[(fam_label, sname)] = p
            rows.append({
                "family": fam_label,
                "scenario": sname,
                "n_predictors": len(feats),
                "pooled_AUC": round(pooled_auc(y, p, courses), 4),
                "macro_AUC": round(macro_auc(y, p, courses), 4),
                "macro_F1_0.50": round(macro_f1(y, p, courses), 4),
            })
    scen = pd.DataFrame(rows)
    scen.to_csv(os.path.join(OUT, "table20_regularity_ei_scenarios.csv"), index=False)
    print(scen.to_string(index=False))

    # 2. Paired contrasts
    crow = []
    for fam_label, _ in FAMILIES:
        for role, specs in [("decomposition", DECOMPOSITION), ("descriptive", DESCRIPTIVE)]:
            for cname, a_name, b_name in specs:
                for mname, mfn in METRICS:
                    res = paired_bootstrap(y, courses, oof[(fam_label, a_name)],
                                           oof[(fam_label, b_name)], mfn)
                    crow.append({
                        "family": fam_label, "contrast": cname, "metric": mname, "role": role,
                        "delta": round(res["delta"], 4), "ci_low": round(res["ci_low"], 4),
                        "ci_high": round(res["ci_high"], 4), "p_bootstrap": round(res["p"], 4),
                    })
    con = pd.DataFrame(crow)

    # Holm within each metric across the decomposition contrasts only
    con["p_holm_within_metric"] = np.nan
    for mname, _ in METRICS:
        m = (con["metric"] == mname) & (con["role"] == "decomposition")
        adj = holm_bonferroni_adjust(con.loc[m, "p_bootstrap"].tolist())
        con.loc[m, "p_holm_within_metric"] = np.round(adj, 4)
    con.to_csv(os.path.join(OUT, "table20b_regularity_ei_contrasts.csv"), index=False)
    print(con.to_string(index=False))

    # 3. Cross-check: full vs formative must reproduce stage 8 source-only Table 14 values
    ref_path = os.path.join(OUT, "table14_source_only_bootstrap_contrasts.csv")
    if os.path.exists(ref_path):
        ref = pd.read_csv(ref_path)
        print("CROSS-CHECK against table14 (full vs formative, pooled_AUC):")
        print(ref[ref["metric"] == "pooled_AUC"][["contrast", "delta", "ci_low", "ci_high"]].to_string(index=False))
    print("STAGE 9 COMPLETED")


if __name__ == "__main__":
    main()
