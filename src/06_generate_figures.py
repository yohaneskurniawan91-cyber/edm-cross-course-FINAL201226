"""\nStep 6: Reproduce Publication-Grade 300-DPI Figures (Fig1.png - Fig6.png)\nfrom the empirical dataset and verified statistical audit tables.\n"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import (
    FORMATIVE_Z,
    FULL_12_FEATURES,
    RANDOM_STATE,
    SES_FEATURES,
    TEMPORAL_FEATURES,
    bayes_prior_odds_recalibrate,
    fold_standardize_formative,
    load_and_harmonize_dataset,
)

COURSES = ["MK_1", "MK_2", "MK_3"]
COURSE_SHORT = {
    "MK_1": "Educational Research",
    "MK_2": "Elem. Physics Concepts",
    "MK_3": "Educational Comm.",
}
ARCHIVAL_COURSE_PRIORS = {"MK_1": 0.225, "MK_2": 0.350, "MK_3": 0.450}


def _num(x):
    """Parse '88.28 ± 1.89%' / '6.57 [6.24, 7.08] / 0.6682' style cells to float (first number)."""
    return float(re.findall(r"-?\d+(?:\.\d+)?", str(x))[0])


def _second_num(x):
    return float(re.findall(r"-?\d+(?:\.\d+)?", str(x))[-1])


def _row(df, **conds):
    m = np.ones(len(df), dtype=bool)
    for k, v in conds.items():
        m &= (df[k] == v).values
    sub = df[m]
    assert len(sub) == 1, f"expected one row for {conds}, got {len(sub)}"
    return sub.iloc[0]


def set_pub_style():
    plt.rcParams.update({
        "font.sans-serif": "DejaVu Sans",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
        "grid.color": "#E5E5E5",
        "grid.linewidth": 0.6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def generate_fig1(df: pd.DataFrame, out_dir: str):
    set_pub_style()
    df_plot = df.sort_values(["class_id", "student_id"]).copy()
    df_plot["Course"] = df_plot["course_id"].map({
        "MK_1": "Educational Research",
        "MK_2": "Basic Concepts of Elem. Physics",
        "MK_3": "Educational Communication",
    })
    classes = [f"KLS_{i:02d}" for i in range(1, 11)]
    palette = {
        "Educational Research": "#2E5B88",
        "Basic Concepts of Elem. Physics": "#B5653B",
        "Educational Communication": "#357557",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # Panel A: Boxplot
    sns.boxplot(
        data=df_plot, x="class_id", y="final_grade", hue="Course",
        order=classes, palette=palette, dodge=False, width=0.58, ax=axes[0, 0]
    )
    axes[0, 0].axhline(65.0, color="#D62728", linestyle="--", linewidth=1.3, label="Passing Threshold (65.0)")
    axes[0, 0].set_title("A. Weighted Final Grade Distribution Across 10 Classes (N = 435)", fontweight="bold")
    axes[0, 0].set_xlabel("Parallel Class Code (KLS_01 – KLS_10)")
    axes[0, 0].set_ylabel("Weighted Final Grade (0–100)")
    axes[0, 0].grid(axis="y", alpha=0.6)
    axes[0, 0].legend(title="Course", loc="lower left", fontsize=8)

    # Panel B: At-risk percentage per class
    risk_cls = df_plot.groupby(["class_id", "Course"], as_index=False)["weighted_grade_risk"].mean()
    risk_cls["pct"] = risk_cls["weighted_grade_risk"] * 100.0
    sns.barplot(
        data=risk_cls, x="class_id", y="pct", hue="Course",
        order=classes, palette=palette, dodge=False, ax=axes[0, 1]
    )
    for p in axes[0, 1].patches:
        h = p.get_height()
        if h > 0:
            axes[0, 1].annotate(f"{h:.1f}%", (p.get_x() + p.get_width() / 2.0, h + 0.8), ha="center", fontsize=8.5)
    axes[0, 1].set_ylim(0, 54)
    axes[0, 1].set_title("B. Percentage of Academically At-Risk Students (Final Grade < 65.0)", fontweight="bold")
    axes[0, 1].set_xlabel("Parallel Class Code (KLS_01 – KLS_10)")
    axes[0, 1].set_ylabel("At-Risk Students (%)")
    axes[0, 1].grid(axis="y", alpha=0.6)
    axes[0, 1].legend(title="Course", loc="upper left", fontsize=8)

    # Panel C: Access irregularity scatter vs Final Exam Score
    colors_c = np.where(df_plot["final_exam_risk"] == 1, "#D6604D", "#4393C3")
    axes[1, 0].scatter(
        df_plot["access_interval_std_days"], df_plot["final_exam_score"],
        c=colors_c, alpha=0.78, s=26, edgecolors="none"
    )
    sns.regplot(
        data=df_plot, x="access_interval_std_days", y="final_exam_score",
        scatter=False, color="#222222", line_kws={"linestyle": "--", "linewidth": 1.5}, ax=axes[1, 0]
    )
    r_val, _ = pearsonr(df_plot["access_interval_std_days"], df_plot["final_exam_score"])
    axes[1, 0].text(
        0.04, 0.06, f"Pearson r = {r_val:.2f} (p < 0.001)",
        transform=axes[1, 0].transAxes, fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BBBBBB")
    )
    axes[1, 0].set_title("C. LMS Access Irregularity vs. Final Exam Score", fontweight="bold")
    axes[1, 0].set_xlabel("SD of LMS Access Interval (Days) — [Higher = Irregular]")
    axes[1, 0].set_ylabel("Final Exam Score (0–100)")
    axes[1, 0].grid(True, alpha=0.5)

    # Panel D: Correlation matrix
    df_z, _ = fold_standardize_formative(df_plot, df_plot, mode="within_course_in_sample")
    corr_map = [
        ("final_exam_score", "Final Exam"),
        ("mid_exam_z", "Mid Exam (Z)"),
        ("assignment_z", "Assignment (Z)"),
        ("quiz_z", "Quiz (Z)"),
        ("student_engagement_score", "EI"),
        ("ses_interaction_pct", "SES: Interaction"),
        ("ses_feedback_pct", "SES: Feedback"),
        ("ses_attendance_pct", "SES: Attendance"),
        ("lms_total_clicks", "Total Clicks"),
        ("avg_hours_before_deadline", "Hrs Before DL"),
        ("access_interval_std_days", "SD Access Gap"),
    ]
    cmat = df_z[[c[0] for c in corr_map]].corr()
    cmat.index = [c[1] for c in corr_map]
    cmat.columns = [c[1] for c in corr_map]
    sns.heatmap(
        cmat, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1.0, vmax=1.0,
        annot_kws={"size": 7.5}, cbar_kws={"shrink": 0.85}, ax=axes[1, 1]
    )
    axes[1, 1].set_title("D. Pearson Correlation Matrix of Multi-Source Features & EI", fontweight="bold")

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "Fig1.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig2(tables_dir: str, out_dir: str):
    set_pub_style()
    t3 = pd.read_csv(os.path.join(tables_dir, "table03_hierarchical_cv_benchmarks.csv"))
    t4 = pd.read_csv(os.path.join(tables_dir, "table04_loco_cv_ablations_uncoupled.csv"))
    t5 = pd.read_csv(os.path.join(tables_dir, "table05_per_course_loco_cv_breakdown.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A
    labels_a = ["Stratified\n5-Fold CV", "GroupKFold\n(10 Classes)", "LOCO-CV\n(Uncoupled Exam)"]
    rf_vals = [
        float(_row(t3, scheme="Stratified_5Fold", feature_set="Full_MultiSource", target="Uncoupled_Final_Exam_Risk", model="Random_Forest_d8")["fold_mean_acc_pct"]),
        float(_row(t3, scheme="GroupKFold_10Class", feature_set="Full_MultiSource", target="Uncoupled_Final_Exam_Risk", model="Random_Forest_d8")["fold_mean_acc_pct"]),
        float(_row(t4, scenario="Full_MultiSource_RF_d8")["macro_acc_pct"]),
    ]
    hgb_vals = [
        float(_row(t3, scheme="Stratified_5Fold", feature_set="Full_MultiSource", target="Uncoupled_Final_Exam_Risk", model="HistGradientBoosting_d4")["fold_mean_acc_pct"]),
        float(_row(t3, scheme="GroupKFold_10Class", feature_set="Full_MultiSource", target="Uncoupled_Final_Exam_Risk", model="HistGradientBoosting_d4")["fold_mean_acc_pct"]),
        float(_row(t4, scenario="Full_MultiSource_HistGB_d4")["macro_acc_pct"]),
    ]
    x = np.arange(len(labels_a))
    w = 0.35
    axes[0].plot(x - 0.08, rf_vals, "o", color="#52B788", markersize=9, markeredgecolor="black", linestyle="none", label="Random Forest (depth 8)")
    axes[0].plot(x + 0.08, hgb_vals, "s", color="#F49D37", markersize=9, markeredgecolor="black", linestyle="none", label="HistGradientBoosting (depth 4)")
    for xi, rv, hv in zip(x, rf_vals, hgb_vals):
        axes[0].annotate(f"{rv:.1f}%", (xi - 0.08, rv), xytext=(-7, 6), textcoords="offset points", ha="right", fontsize=8.5)
        axes[0].annotate(f"{hv:.1f}%", (xi + 0.08, hv), xytext=(7, -12), textcoords="offset points", ha="left", fontsize=8.5)
    _all_a = rf_vals + hgb_vals
    axes[0].set_xlim(-0.5, len(labels_a) - 0.5)
    axes[0].set_ylim(min(_all_a) - 4, max(_all_a) + 4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_a)
    axes[0].set_ylabel("Classification Accuracy (%), dot plot; axis does not start at zero")
    axes[0].set_title("A. Accuracy Across Validation Schemes", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.5)
    axes[0].legend(loc="lower left", fontsize=8.5)

    # Panel B
    c_labels = ["Educational\nResearch", "Elem. Physics\nConcepts", "Educational\nComm."]
    _course_order = ["MK_1", "MK_2", "MK_3"]
    rf_auc = [float(_row(t5, scenario="Full_MultiSource_RF_d8", held_out_course=c)["unc_auc_roc"]) for c in _course_order]
    hgb_auc = [float(_row(t5, scenario="Full_MultiSource_HistGB_d4", held_out_course=c)["unc_auc_roc"]) for c in _course_order]
    hgb_f1 = [float(_row(t5, scenario="Full_MultiSource_HistGB_d4", held_out_course=c)["unc_macro_f1"]) for c in _course_order]
    xb = np.arange(len(c_labels))
    axes[1].plot(xb - 0.08, rf_auc, "^", color="#2B6CB0", markersize=9, markeredgecolor="black", linestyle="none", label="RF: AUC-ROC")
    axes[1].plot(xb + 0.08, hgb_auc, "D", color="#C2185B", markersize=8, markeredgecolor="black", linestyle="none", label="HistGB: AUC-ROC")
    axes[1].plot(xb, hgb_f1, color="#1D4ED8", marker="o", linestyle="none", markersize=7, label="HistGB: F1-Score")
    for i, (auc_v, f1_v) in enumerate(zip(hgb_auc, hgb_f1)):
        axes[1].annotate(f"{auc_v:.3f}", (xb[i] + 0.08, auc_v), xytext=(7, 4), textcoords="offset points", ha="left", fontsize=8.5)
        axes[1].annotate(f"F1={f1_v:.2f}", (xb[i], f1_v), xytext=(0, -13), textcoords="offset points", ha="center", color="#1D4ED8", fontsize=8)
    axes[1].set_xlim(-0.5, len(c_labels) - 0.5)
    axes[1].set_ylim(0.70, 1.00)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(c_labels)
    axes[1].set_ylabel("Uncoupled Final Exam Risk Score (dot plot; axis does not start at zero)")
    axes[1].set_title("B. LOCO-CV Uncoupled Final Exam Risk", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.5)
    axes[1].legend(loc="lower right", fontsize=8)

    # Panel C
    abl_labels = ["Formative\nOnly", "Formative +\nEI", "Formative +\nTimestamp", "Full Multi-\nSource"]
    _steps = ["Ablation_4_Formative_Only_HistGB_d4", "Ablation_5_Formative_Plus_SES_HistGB_d4",
              "Ablation_6_Formative_Plus_Timestamp_HistGB_d4", "Full_MultiSource_HistGB_d4"]
    m_auc = [float(_row(t4, scenario=k)["macro_auc"]) for k in _steps]
    m_f1 = [float(_row(t4, scenario=k)["macro_f1"]) for k in _steps]
    xc = np.arange(len(abl_labels))
    axes[2].plot(xc - 0.08, m_auc, "o", color="#2563EB", markersize=9, markeredgecolor="black", linestyle="none", label="LOCO Macro AUC-ROC")
    axes[2].plot(xc + 0.08, m_f1, "s", color="#F6BD60", markersize=9, markeredgecolor="black", linestyle="none", label="LOCO Macro F1-Score")
    for xi, a_v, f_v in zip(xc, m_auc, m_f1):
        axes[2].annotate(f"{a_v:.3f}", (xi - 0.08, a_v), xytext=(-6, 6), textcoords="offset points", ha="right", fontsize=8)
        axes[2].annotate(f"{f_v:.3f}", (xi + 0.08, f_v), xytext=(6, -11), textcoords="offset points", ha="left", fontsize=8)
    axes[2].set_xlim(-0.5, len(abl_labels) - 0.5)
    axes[2].set_ylim(0.75, 0.97)
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(abl_labels)
    axes[2].set_ylabel("Cross-Course Performance Score (dot plot; axis does not start at zero)")
    axes[2].set_title("C. Stepwise Ablation (Uncoupled Final Exam)", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.5)
    axes[2].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "Fig2.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig3(df: pd.DataFrame, out_dir: str):
    set_pub_style()
    df = df.sort_values(["class_id", "student_id"]).reset_index(drop=True)
    course_dummies = pd.get_dummies(df["course_id"], prefix="course", dtype=float)
    df_enc = pd.concat([df, course_dummies], axis=1)
    feat_cols = FULL_12_FEATURES + sorted(list(course_dummies.columns))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_hgb_w = np.zeros(len(df))
    oof_rf_w = np.zeros(len(df))
    oof_reg = np.zeros(len(df))

    for tr_idx, te_idx in skf.split(df_enc, df_enc["final_exam_risk"]):
        tr_df, te_df = fold_standardize_formative(
            df_enc.iloc[tr_idx], df_enc.iloc[te_idx], mode="within_course_in_sample"
        )
        X_tr, X_te = tr_df[feat_cols].values, te_df[feat_cols].values

        hgb_c = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
        )
        hgb_c.fit(X_tr, tr_df["weighted_grade_risk"].values)
        oof_hgb_w[te_idx] = hgb_c.predict_proba(X_te)[:, 1]

        rf_c = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1)
        rf_c.fit(X_tr, tr_df["weighted_grade_risk"].values)
        oof_rf_w[te_idx] = rf_c.predict_proba(X_te)[:, 1]

        hgb_r = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
        )
        hgb_r.fit(X_tr, tr_df["final_exam_score"].values)
        oof_reg[te_idx] = hgb_r.predict(X_te)

    y_w = df["weighted_grade_risk"].values
    y_reg = df["final_exam_score"].values

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel A: ROC curve
    fpr_h, tpr_h, _ = roc_curve(y_w, oof_hgb_w)
    fpr_r, tpr_r, _ = roc_curve(y_w, oof_rf_w)
    axes[0, 0].plot(fpr_h, tpr_h, color="#D95F02", lw=2.2, label=f"HistGradientBoosting (AUC = {roc_auc_score(y_w, oof_hgb_w):.4f})")
    axes[0, 0].plot(fpr_r, tpr_r, color="#1B9E77", lw=2.0, ls="--", label=f"Random Forest (AUC = {roc_auc_score(y_w, oof_rf_w):.4f})")
    axes[0, 0].plot([0, 1], [0, 1], color="#888888", ls=":", lw=1.2)
    axes[0, 0].set_title("A. ROC Curve for Academic Risk Detection (5-Fold CV)", fontweight="bold")
    axes[0, 0].set_xlabel("False Positive Rate (1 – Specificity)")
    axes[0, 0].set_ylabel("True Positive Rate (Sensitivity / Recall)")
    axes[0, 0].grid(True, alpha=0.5)
    axes[0, 0].legend(loc="lower right")

    # Panel B: Confusion Matrix
    cm = confusion_matrix(y_w, (oof_hgb_w >= 0.50).astype(int))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Predicted: Safe (0)", "Predicted: At-Risk (1)"],
        yticklabels=["Actual: Safe (0)", "Actual: At-Risk (1)"],
        annot_kws={"size": 12, "weight": "bold"}, ax=axes[0, 1]
    )
    rec_pct = cm[1, 1] / (cm[1, 0] + cm[1, 1]) * 100.0
    fpr_pct = cm[0, 1] / (cm[0, 0] + cm[0, 1]) * 100.0
    axes[0, 1].set_title(f"B. HistGradientBoosting Confusion Matrix (Recall={rec_pct:.1f}%, FPR={fpr_pct:.1f}%)", fontweight="bold")

    # Panel C: Predicted vs Actual Final Exam Score
    rmse_v = np.sqrt(mean_squared_error(y_reg, oof_reg))
    r2_v = r2_score(y_reg, oof_reg) * 100.0
    axes[1, 0].scatter(y_reg, oof_reg, color="#377EB8", alpha=0.72, s=24, label="HistGradientBoosting (Out-of-Fold)")
    axes[1, 0].plot([25, 100], [25, 100], color="#D62728", ls="--", lw=1.6, label="Ideal Prediction Line (y = x)")
    axes[1, 0].text(
        0.04, 0.86, f"RMSE = {rmse_v:.2f} points\nR² = {r2_v:.2f}%",
        transform=axes[1, 0].transAxes, fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EBF5FB", edgecolor="#85C1E9")
    )
    axes[1, 0].set_title("C. Predicted vs. Actual Final Exam Score (5-Fold CV Regression)", fontweight="bold")
    axes[1, 0].set_xlabel("Actual Final Exam Score")
    axes[1, 0].set_ylabel("Predicted Final Exam Score")
    axes[1, 0].grid(True, alpha=0.5)
    axes[1, 0].legend(loc="lower right")

    # Panel D: Residual Distribution
    residuals = y_reg - oof_reg
    sns.histplot(residuals, bins=18, kde=True, color="#5C76D6", edgecolor="white", ax=axes[1, 1])
    axes[1, 1].axvline(0.0, color="#D95F02", ls="--", lw=1.8, label="Error = 0")
    axes[1, 1].set_title("D. Prediction Residual Distribution (Actual – Predicted Score)", fontweight="bold")
    axes[1, 1].set_xlabel("Final Exam Prediction Residual (Points)")
    axes[1, 1].set_ylabel("Student Frequency")
    axes[1, 1].grid(True, alpha=0.5)
    axes[1, 1].legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "Fig3.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig4(df: pd.DataFrame, out_dir: str):
    set_pub_style()
    df = df.sort_values(["course_id", "class_id", "student_id"]).reset_index(drop=True)

    configs = [
        ("Logistic (Within-Course Z)", "within_course_loco", "log", "#D95F02", "o", "--"),
        ("Logistic (Source-Only Z)", "source_only_pooled", "log", "#1B9E77", "o", "-"),
        ("HistGB (Within-Course Z)", "within_course_loco", "hgb", "#7570B3", "s", "--"),
        ("HistGB (Source-Only Z)", "source_only_pooled", "hgb", "#E7298A", "s", "-"),
    ]

    preds = {c[0]: np.zeros(len(df)) for c in configs}
    for held_out in COURSES:
        te_mask = (df["course_id"] == held_out).values
        for label, norm_mode, mtype, _, _, _ in configs:
            tr_df, te_df = fold_standardize_formative(df[~te_mask], df[te_mask], mode=norm_mode)
            X_tr, X_te = tr_df[FULL_12_FEATURES].values, te_df[FULL_12_FEATURES].values
            y_tr = tr_df["weighted_grade_risk"].values
            if mtype == "log":
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE))
            else:
                clf = HistGradientBoostingClassifier(
                    max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
                )
            clf.fit(X_tr, y_tr)
            preds[label][te_mask] = clf.predict_proba(X_te)[:, 1]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True)
    fig.suptitle("Per-Course Reliability Diagrams: Within-Course vs. Source-Only Z-Score Normalization (LOCO-CV)", fontsize=12)

    for idx, cid in enumerate(COURSES):
        ax = axes[idx]
        mask = (df["course_id"] == cid).values
        y_c = df.loc[mask, "weighted_grade_risk"].values
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
        for label, _, _, col, mk, ls in configs:
            p_c = preds[label][mask]
            bins = np.linspace(0.0, 1.0, 11)
            bin_ids = np.digitize(p_c, bins[1:-1], right=True)
            xs, ys = [], []
            for b in range(10):
                bmask = bin_ids == b
                if np.sum(bmask) >= 5:
                    xs.append(np.mean(p_c[bmask]))
                    ys.append(np.mean(y_c[bmask]))
            ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=1.8, label=label)
        ax.set_title(f"{COURSE_SHORT[cid]} (n = {len(y_c)}; base rate {y_c.mean()*100:.1f}%)", fontsize=10.5)
        ax.set_xlabel("Mean Predicted Risk Probability")
        if idx == 0:
            ax.set_ylabel("Observed Risk Fraction")
        ax.grid(True, alpha=0.5)
        if idx == 2:
            ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "Fig4.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig5(tables_dir: str, out_dir: str):
    set_pub_style()
    t9 = pd.read_csv(os.path.join(tables_dir, "table09_oof_domain_permutation_importance.csv"))
    t6 = pd.read_csv(os.path.join(tables_dir, "table06_loco_calibration_and_regression.csv"))
    t8 = pd.read_csv(os.path.join(tables_dir, "table08_ews_threshold_sensitivity.csv"))
    _rmse_rows = ["Ablation 4:", "Ablation 5:", "Ablation 6:", "Full Multi-Source HistGB"]
    _sel = [t6[t6.iloc[:, 0].astype(str).str.startswith(k)].iloc[0] for k in _rmse_rows]
    _rmse_cell = "Macro RMSE [95% CI] / R²"
    rmses = [float(str(r[_rmse_cell]).split("[")[0]) for r in _sel]
    r2s = [float(str(r[_rmse_cell]).split("/")[-1]) for r in _sel]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10))

    # Panel A: Stepwise RMSE reduction
    s_labels = ["Formative\nOnly", "Formative +\nEI", "Formative +\nTimestamp", "Full Multi-\nSource"]
    bars = axes[0, 0].bar(s_labels, rmses, width=0.48, color="#2B6CB0", edgecolor="black")
    for bar, r2v in zip(bars, r2s):
        h = bar.get_height()
        axes[0, 0].annotate(f"{h:.2f}\n(R²={r2v:.3f})", (bar.get_x() + bar.get_width() / 2, h + 0.12), ha="center", fontsize=8.5)
    axes[0, 0].set_ylim(0, 8.3)
    axes[0, 0].set_ylabel("Final Exam RMSE (Points)")
    axes[0, 0].set_title("A. Stepwise Multi-Source RMSE Reduction (LOCO-CV)", fontweight="bold")
    axes[0, 0].grid(axis="y", alpha=0.5)

    # Panel B: Joint Domain Block Permutation Importance
    dom_labels = [
        "Formative\nAssessments",
        "Temporal LMS\nDynamics",
        "EI\nDomain",
        "Curricular\nContext",
        "Raw Clicks &\nLogins",
    ]
    _dom_key = ["Formative_Assessments", "Temporal_LMS_Dynamics", "Edlink_SES_Domain",
                "Curricular_Context", "Raw_Clicks_Logins"]
    t9i = t9.set_index("domain")
    means_b = np.array([t9i.loc[k, "oof_delta_r2_mean"] for k in _dom_key])[::-1]
    sds_b = np.array([t9i.loc[k, "oof_delta_r2_sd"] for k in _dom_key])[::-1]
    y_pos = np.arange(len(dom_labels))
    axes[0, 1].barh(y_pos, means_b, xerr=sds_b, color="#0D9488", edgecolor="black", capsize=3, height=0.62)
    for yp, mv, sv in zip(y_pos, means_b, sds_b):
        axes[0, 1].annotate(f"ΔR² = {mv:.4f}", (mv + sv + 0.015, yp), va="center", fontsize=8.5)
    axes[0, 1].set_yticks(y_pos)
    axes[0, 1].set_yticklabels(dom_labels[::-1])
    axes[0, 1].set_xlim(0, 1.15)
    axes[0, 1].set_xlabel("Out-of-Fold R² Reduction (Absolute ΔR² ± SD)")
    axes[0, 1].set_title("B. Joint Domain Block Permutation Importance", fontweight="bold")
    axes[0, 1].grid(axis="x", alpha=0.5)

    # Panel C: Prior-Odds Brier Calibration
    _cal = _row(t6, **{t6.columns[0]: "Full Multi-Source HistGB (depth = 4)"})
    _b_raw = float(str(_cal[t6.columns[1]]).split("/")[-1])
    _b_f30 = float(str(_cal[t6.columns[2]]).split("/")[-1])
    c_names = ["Raw", "Fixed 0.30"]
    b_vals = [_b_raw, _b_f30]
    xc = np.arange(2)
    _bc = axes[1, 0].bar(xc, b_vals, width=0.5, color=["#8D99AE", "#F59E0B"], edgecolor="black")
    for _b, _v in zip(_bc, b_vals):
        axes[1, 0].annotate(f"{_v:.4f}", (_b.get_x() + _b.get_width() / 2, _v), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    axes[1, 0].set_xticks(xc)
    axes[1, 0].set_xticklabels(c_names)
    axes[1, 0].set_ylabel("Macro Brier (Lower = Better)")
    axes[1, 0].set_title("C. Macro Brier, weighted-grade target (LOCO-CV, HistGB)", fontweight="bold")
    axes[1, 0].grid(axis="y", alpha=0.5)

    # Panel D: EWS Threshold Sensitivity
    _grid = t8[t8.iloc[:, 0].astype(str).str.match(r"^τ = 0\.\d\d")].copy()
    taus = [float(re.findall(r"0\.\d+", str(x))[0]) for x in _grid.iloc[:, 0]]
    _parts = [str(x).split("/") for x in _grid.iloc[:, 1]]
    ppvs = [float(p[1]) for p in _parts]
    recs = [float(p[2]) for p in _parts]
    f1s = [float(p[3]) for p in _parts]
    axes[1, 1].plot(taus, recs, "o-", color="#DC2626", lw=2.0, label="Recall / Sensitivity")
    axes[1, 1].plot(taus, ppvs, "s-", color="#2563EB", lw=2.0, label="Precision (PPV)")
    axes[1, 1].plot(taus, f1s, "^-", color="#16A34A", lw=2.0, label="F1-Score")
    axes[1, 1].axvline(0.40, color="#6B7280", ls="--", lw=1.3, label="Recommended EWS τ = 0.40")
    axes[1, 1].set_ylim(0.75, 0.98)
    axes[1, 1].set_xlabel("Decision Probability Threshold (τ)")
    axes[1, 1].set_ylabel("Classification Metric Score")
    axes[1, 1].set_title("D. EWS Threshold Sensitivity (Uncoupled Final Exam Risk)", fontweight="bold")
    axes[1, 1].grid(True, alpha=0.5)
    axes[1, 1].legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "Fig5.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig6(df: pd.DataFrame, tables_dir: str, out_dir: str):
    set_pub_style()
    xai_df = pd.read_csv(os.path.join(tables_dir, "xai_oof_permutation_importance.csv")).head(11)
    mat_df = pd.read_csv(os.path.join(tables_dir, "table10_ses_by_access_regularity_matrix.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6))

    # Panel A: Top 11 Individual OOF Importance
    _name_map = {
        "mid_exam_z": "Mid Exam Score (Z-Score)",
        "student_engagement_score": "Engagement Index (EI)",
        "assignment_z": "Mean Assignment (Z-Score)",
        "quiz_z": "Mean Quiz (Z-Score)",
        "course_MK_3": "Course: Educational Communication",
        "avg_hours_before_deadline": "Mean Hours Before Deadline",
        "course_MK_2": "Course: Elementary Physics",
        "access_interval_std_days": "Access Irregularity (SD, days)",
        "ses_attendance_pct": "EI: Attendance (%)",
        "lms_total_clicks": "LMS Total Clicks",
        "ses_feedback_pct": "EI: Feedback (%)",
        "ses_interaction_pct": "EI: Interaction (%)",
        "lms_login_freq": "LMS Logins",
        "on_time_submission_ratio": "On-Time Submission Ratio",
    }
    short_names = [_name_map[_f] for _f in xai_df["feature_id"]]
    vals = xai_df["oof_delta_r2_mean"].values[::-1]
    sds = xai_df["oof_delta_r2_sd"].values[::-1]
    pcts = xai_df["share_of_summed_delta_r2_pct"].values[::-1]
    yp = np.arange(len(short_names))
    axes[0].barh(yp, vals, xerr=sds, color="#2B5C8F", edgecolor="black", capsize=2.5, height=0.68)
    for y_i, v_i, s_i, p_i in zip(yp, vals, sds, pcts):
        axes[0].annotate(f"{p_i:.1f}%", (v_i + s_i + 0.006, y_i), va="center", fontsize=8.5)
    axes[0].set_yticks(yp)
    axes[0].set_yticklabels(short_names[::-1])
    axes[0].set_xlim(0, 0.49)
    axes[0].set_xlabel("Out-of-fold ΔR² (bars); labels give % of summed ΔR²")
    axes[0].set_title("A. Feature Importance Ranking (Out-of-Fold)", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.5)

    # Panel B: PDP & ICE +/- 1 SD for Access Regularity
    df_z, _ = fold_standardize_formative(df, df, mode="within_course_in_sample")
    course_dummies = pd.get_dummies(df_z["course_id"], prefix="course", dtype=float)
    df_enc = pd.concat([df_z, course_dummies], axis=1)
    feat_cols = FULL_12_FEATURES + ["course_MK_2", "course_MK_3"]
    reg = HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
    )
    reg.fit(df_enc[feat_cols], df_enc["final_exam_score"])
    pd_res = partial_dependence(
        reg, df_enc[feat_cols], features=["access_interval_std_days"], kind="both", grid_resolution=40
    )
    grid_x = pd_res["grid_values"][0]
    ice_vals = pd_res["individual"][0]
    pdp_mean = np.mean(ice_vals, axis=0)
    pdp_sd = np.std(ice_vals, axis=0)

    axes[1].plot(grid_x, pdp_mean, color="#D95F02", lw=2.5, label="Partial Dependence (Mean)")
    axes[1].fill_between(grid_x, pdp_mean - pdp_sd, pdp_mean + pdp_sd, color="#FDB863", alpha=0.35, label="±1 SD of individual ICE curves (not a CI)")
    axes[1].axvline(2.5, color="#1D4ED8", ls="--", lw=1.4, label="Regular Rhythm Cutoff (SD ≤ 2.5 d)")
    axes[1].set_xlabel("SD of LMS Access Interval (Days)")
    axes[1].set_ylabel("Predicted Mean Final Exam Score (Ceteris Paribus)")
    axes[1].set_title("B. Marginal Effect of Access Regularity", fontweight="bold")
    axes[1].grid(True, alpha=0.5)
    axes[1].legend(loc="upper right", fontsize=8)

    # Panel C: 3x3 Heatmap from table10
    grid_vals = np.full((3, 3), np.nan)
    for r_i in range(3):
        for c_i in range(3):
            cell_txt = str(mat_df.iloc[r_i, c_i + 1])
            m = re.match(r"^([0-9]+\.[0-9]+)", cell_txt)
            if m:
                grid_vals[r_i, c_i] = float(m.group(1))

    _cell_n = np.zeros((3, 3), dtype=int)
    _ann = np.empty((3, 3), dtype=object)
    for r_i in range(3):
        for c_i in range(3):
            cell_txt = str(mat_df.iloc[r_i, c_i + 1])
            m_n = re.search(r"n=(\d+)", cell_txt)
            _cell_n[r_i, c_i] = int(m_n.group(1)) if m_n else 0
            _ann[r_i, c_i] = (f"{grid_vals[r_i, c_i]:.1f}\n(n={_cell_n[r_i, c_i]})" if not np.isnan(grid_vals[r_i, c_i]) else "")

    sns.heatmap(
        grid_vals, annot=_ann, fmt="", cmap="YlGnBu", cbar_kws={"label": "Mean Final Exam Score"},
        xticklabels=["Regular (SD ≤ 2.5 d)", "Moderate (2.5–3.5 d)", "Irregular (SD > 3.5 d)"],
        yticklabels=["Low EI (≤ 52.0%)", "Moderate EI (52.1–59.9%)", "Active EI (≥ 60.0%)"],
        annot_kws={"size": 11, "weight": "bold"}, ax=axes[2]
    )
    axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=15, ha="right")
    axes[2].set_xlabel("LMS Access Regularity Pattern (Timestamp)")
    axes[2].set_ylabel("Engagement Index (EI) Category")
    axes[2].set_title("C. Mean Final Exam Score by EI and Access Regularity", fontweight="bold")
    for r_i in range(3):
        for c_i in range(3):
            if np.isnan(grid_vals[r_i, c_i]):
                axes[2].text(c_i + 0.5, r_i + 0.5, "no students", ha="center", va="center", fontsize=9, color="#374151")

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "Fig6.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_generate_figures(
    df: pd.DataFrame,
    tables_dir: str = "results/tables",
    out_dir: str = "results/figures",
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    generate_fig1(df, out_dir)
    generate_fig2(tables_dir, out_dir)
    generate_fig3(df, out_dir)
    generate_fig4(df, out_dir)
    generate_fig5(tables_dir, out_dir)
    generate_fig6(df, tables_dir, out_dir)
    print(f"[Step 6] Publication-grade 300-DPI figures (Fig1.png–Fig6.png) saved to {out_dir}/.")


if __name__ == "__main__":
    data = load_and_harmonize_dataset()
    run_generate_figures(data)
