"""
Step 2: Hierarchical Within-Program Validation (Stratified 5-Fold CV & Canonical 10-Class GroupKFold)
and Exact Two-Sided Wilcoxon Signed-Rank Tests across KLS_01-KLS_10 (Table 3 & Fig. 3).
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
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import FORMATIVE_Z, FULL_12_FEATURES, RANDOM_STATE, exact_wilcoxon_two_sided, fold_standardize_formative, load_and_harmonize_dataset


def build_models():
    return {
        "Logistic_Ridge": (
            make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
            make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=RANDOM_STATE)),
        ),
        "Random_Forest_d8": (
            RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1),
            RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1),
        ),
        "HistGradientBoosting_d4": (
            HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
            ),
            HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
            ),
        ),
    }


def run_hierarchical_cv(df: pd.DataFrame, out_dir: str = "results/tables") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    # Enforce canonical class iteration order KLS_01..KLS_10 and deterministic student ordering
    df = df.sort_values(["class_id", "student_id"]).reset_index(drop=True)
    course_dummies = pd.get_dummies(df["course_id"], prefix="course", dtype=float)
    df_enc = pd.concat([df, course_dummies], axis=1)
    course_cols = sorted(list(course_dummies.columns))

    schemes = {
        "Stratified_5Fold": StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(
            df_enc, df_enc["final_exam_risk"]
        ),
        "GroupKFold_10Class": GroupKFold(n_splits=10).split(
            df_enc, df_enc["final_exam_risk"], groups=df_enc["class_id"]
        ),
    }

    records = []
    per_class_store = {
        "Uncoupled_Final_Exam_Risk": {},
        "Weighted_Grade_Risk": {},
    }

    for scheme_name, splitter in schemes.items():
        splits = list(splitter)
        for feat_label, base_cols in [("Formative_Only", FORMATIVE_Z), ("Full_MultiSource", FULL_12_FEATURES)]:
            feature_cols = base_cols + course_cols
            for model_name in build_models():
                oof_prob_unc = np.zeros(len(df_enc))
                oof_prob_wgt = np.zeros(len(df_enc))
                oof_pred_reg = np.zeros(len(df_enc))

                fold_acc_unc, fold_acc_wgt, fold_rmse, fold_r2 = [], [], [], []

                for tr_idx, te_idx in splits:
                    tr_df, te_df = fold_standardize_formative(
                        df_enc.iloc[tr_idx], df_enc.iloc[te_idx], mode="within_course_in_sample"
                    )
                    X_tr, X_te = tr_df[feature_cols].values, te_df[feature_cols].values

                    clf_u, reg_u = build_models()[model_name]
                    clf_u.fit(X_tr, tr_df["final_exam_risk"].values)
                    p_u = clf_u.predict_proba(X_te)[:, 1]
                    oof_prob_unc[te_idx] = p_u
                    fold_acc_unc.append(accuracy_score(te_df["final_exam_risk"].values, (p_u >= 0.50).astype(int)) * 100.0)

                    clf_w, _ = build_models()[model_name]
                    clf_w.fit(X_tr, tr_df["weighted_grade_risk"].values)
                    p_w = clf_w.predict_proba(X_te)[:, 1]
                    oof_prob_wgt[te_idx] = p_w
                    fold_acc_wgt.append(accuracy_score(te_df["weighted_grade_risk"].values, (p_w >= 0.50).astype(int)) * 100.0)

                    reg_u.fit(X_tr, tr_df["final_exam_score"].values)
                    pred_r = reg_u.predict(X_te)
                    oof_pred_reg[te_idx] = pred_r
                    fold_rmse.append(np.sqrt(mean_squared_error(te_df["final_exam_score"].values, pred_r)))
                    fold_r2.append(r2_score(te_df["final_exam_score"].values, pred_r) * 100.0)

                for tgt_name, y_bin, p_bin, f_accs in [
                    ("Uncoupled_Final_Exam_Risk", df_enc["final_exam_risk"].values, oof_prob_unc, fold_acc_unc),
                    ("Weighted_Grade_Risk", df_enc["weighted_grade_risk"].values, oof_prob_wgt, fold_acc_wgt),
                ]:
                    y_hat = (p_bin >= 0.50).astype(int)
                    records.append({
                        "scheme": scheme_name,
                        "feature_set": feat_label,
                        "target": tgt_name,
                        "model": model_name,
                        "fold_mean_acc_pct": round(float(np.mean(f_accs)), 2),
                        "fold_sd_acc_pct": round(float(np.std(f_accs, ddof=1)), 2),
                        "macro_f1": round(float(f1_score(y_bin, y_hat, average="macro")), 4),
                        "auc_roc": round(float(roc_auc_score(y_bin, p_bin)), 4),
                        "pr_auc": round(float(average_precision_score(y_bin, p_bin)), 4),
                        "brier": round(float(brier_score_loss(y_bin, p_bin)), 4),
                    })
                    if scheme_name == "GroupKFold_10Class" and feat_label == "Full_MultiSource":
                        df_cls = pd.DataFrame({
                            "class_id": df_enc["class_id"],
                            "correct": (y_bin == y_hat).astype(int),
                        })
                        grp_cls = df_cls.groupby("class_id")["correct"].agg(["sum", "count"]).sort_index()
                        grp_cls["acc_pct"] = grp_cls["sum"] / grp_cls["count"] * 100.0
                        per_class_store[tgt_name][model_name] = grp_cls

                records.append({
                    "scheme": scheme_name,
                    "feature_set": feat_label,
                    "target": "Final_Exam_Score_Reg",
                    "model": model_name,
                    "fold_mean_acc_pct": round(float(np.mean(fold_rmse)), 2),
                    "fold_sd_acc_pct": round(float(np.std(fold_rmse, ddof=1)), 2),
                    "macro_f1": round(float(np.mean(fold_r2)), 2),
                    "auc_roc": np.nan,
                    "pr_auc": np.nan,
                    "brier": np.nan,
                })

    wilcoxon_rows = []
    for tgt_name, m_dict in per_class_store.items():
        if "HistGradientBoosting_d4" in m_dict and "Random_Forest_d8" in m_dict:
            hgb_df = m_dict["HistGradientBoosting_d4"]
            rf_df = m_dict["Random_Forest_d8"]
            w_cnt, p_cnt = exact_wilcoxon_two_sided(hgb_df["sum"].values, rf_df["sum"].values)
            w_acc, p_acc = exact_wilcoxon_two_sided(hgb_df["acc_pct"].values, rf_df["acc_pct"].values)
            wilcoxon_rows.append({
                "target": tgt_name,
                "wilcoxon_w_counts": float(w_cnt),
                "exact_p_counts": round(float(p_cnt), 4),
                "wilcoxon_w_proportions": float(w_acc),
                "exact_p_proportions": round(float(p_acc), 4),
            })
            print(
                f"[Step 2] GroupKFold 10-Class Wilcoxon ({tgt_name}, HistGB vs RF): "
                f"W_counts = {w_cnt:.1f} (p = {p_cnt:.4f}), W_prop = {w_acc:.1f} (p = {p_acc:.4f})"
            )

    out_df = pd.DataFrame(records)
    wilcoxon_df = pd.DataFrame(wilcoxon_rows)
    out_df.to_csv(os.path.join(out_dir, "table03_hierarchical_cv_benchmarks.csv"), index=False)
    wilcoxon_df.to_csv(os.path.join(out_dir, "table03b_groupkfold_wilcoxon_exact.csv"), index=False)
    print("[Step 2] Hierarchical CV benchmarks and exact Wilcoxon audits saved.")
    return {"benchmarks": out_df, "wilcoxon": wilcoxon_df}


if __name__ == "__main__":
    data = load_and_harmonize_dataset()
    run_hierarchical_cv(data)
