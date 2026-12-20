"""
Step 1: Descriptive Cohort Overview (Table 1) and Multi-Source Bivariate Correlation Audit (Fig. 1C-D).
"""

import os
import pandas as pd
from scipy.stats import pearsonr
from utils import FORMATIVE_RAW, FORMATIVE_Z, fold_standardize_formative, load_and_harmonize_dataset


def run_descriptive_summary(df: pd.DataFrame, out_dir: str = "results/tables") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    df = df.copy()
    df["pre_final_65"] = (
        0.20 * df["assignment_avg"] + 0.15 * df["quiz_avg"] + 0.30 * df["mid_exam_score"]
    )
    df["pre_final_100"] = df["pre_final_65"] / 0.65

    rows = []
    for cid, grp in df.groupby("course_id", sort=True):
        rows.append({
            "course_id": cid,
            "course_name": grp["course_name"].iloc[0],
            "semester": int(grp["semester"].iloc[0]) if "semester" in grp.columns else None,
            "sks_total": int(grp.groupby("class_id")["sks"].first().sum()),
            "n_classes": int(grp["class_id"].nunique()),
            "n_students": int(len(grp)),
            "pre_final_mean_65": round(float(grp["pre_final_65"].mean()), 2),
            "pre_final_sd_65": round(float(grp["pre_final_65"].std(ddof=1)), 2),
            "pre_final_mean_100": round(float(grp["pre_final_100"].mean()), 2),
            "pre_final_sd_100": round(float(grp["pre_final_100"].std(ddof=1)), 2),
            "ses_mean": round(float(grp["student_engagement_score"].mean()), 2),
            "ses_sd": round(float(grp["student_engagement_score"].std(ddof=1)), 2),
            "active_ses_pct": round(float((grp["student_engagement_score"] >= 60.0).mean() * 100.0), 2),
            "weighted_grade_risk_pct": round(float(grp["weighted_grade_risk"].mean() * 100.0), 2),
            "uncoupled_exam_risk_pct": round(float(grp["final_exam_risk"].mean() * 100.0), 2),
        })

    rows.append({
        "course_id": "TOTAL",
        "course_name": "Total / Overall Portfolio",
        "semester": None,
        "sks_total": int(df.groupby("class_id")["sks"].first().sum()),
        "n_classes": int(df["class_id"].nunique()),
        "n_students": int(len(df)),
        "pre_final_mean_65": round(float(df["pre_final_65"].mean()), 2),
        "pre_final_sd_65": round(float(df["pre_final_65"].std(ddof=1)), 2),
        "pre_final_mean_100": round(float(df["pre_final_100"].mean()), 2),
        "pre_final_sd_100": round(float(df["pre_final_100"].std(ddof=1)), 2),
        "ses_mean": round(float(df["student_engagement_score"].mean()), 2),
        "ses_sd": round(float(df["student_engagement_score"].std(ddof=1)), 2),
        "active_ses_pct": round(float((df["student_engagement_score"] >= 60.0).mean() * 100.0), 2),
        "weighted_grade_risk_pct": round(float(df["weighted_grade_risk"].mean() * 100.0), 2),
        "uncoupled_exam_risk_pct": round(float(df["final_exam_risk"].mean() * 100.0), 2),
    })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(os.path.join(out_dir, "table01_descriptive_cohort_overview.csv"), index=False)

    # Bivariate Pearson correlation matrix (Fig. 1C-D)
    df_z, _ = fold_standardize_formative(df, df, mode="within_course_in_sample")
    corr_cols = [
        "final_exam_score",
        "mid_exam_z",
        "assignment_z",
        "quiz_z",
        "student_engagement_score",
        "ses_interaction_pct",
        "ses_feedback_pct",
        "ses_attendance_pct",
        "lms_total_clicks",
        "avg_hours_before_deadline",
        "access_interval_std_days",
    ]
    corr_records = []
    for c1 in corr_cols:
        for c2 in corr_cols:
            r_val, p_val = pearsonr(df_z[c1], df_z[c2])
            corr_records.append({
                "var_1": c1,
                "var_2": c2,
                "pearson_r": round(float(r_val), 4),
                "p_value": round(float(p_val), 6),
            })
    corr_df = pd.DataFrame(corr_records)
    corr_df.to_csv(os.path.join(out_dir, "fig1_correlations_matrix.csv"), index=False)

    print("[Step 1] Descriptive cohort summary (Table 1) and bivariate correlations (Fig. 1) saved.")
    return {"summary": summary_df, "correlations": corr_df}


if __name__ == "__main__":
    data = load_and_harmonize_dataset()
    run_descriptive_summary(data)
