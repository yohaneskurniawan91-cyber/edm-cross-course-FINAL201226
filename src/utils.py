"""
Shared utilities for leakage-free preprocessing, Bayesian prior-odds calibration,
10-bin Murphy Brier decomposition, Holm-Bonferroni correction, and
course-stratified paired bootstrap hypothesis testing.
"""

import hashlib
import os
import numpy as np
import pandas as pd

EXPECTED_DATASET_SHA256 = "5b2894f28f8447059d8e6a0a038de07c09d872e1e8224da14650244f272f8d7d"
RANDOM_STATE = 42

FORMATIVE_RAW = ["mid_exam_score", "assignment_avg", "quiz_avg"]
FORMATIVE_Z = ["mid_exam_z", "assignment_z", "quiz_z"]
SES_FEATURES = [
    "student_engagement_score",
    "ses_interaction_pct",
    "ses_feedback_pct",
    "ses_attendance_pct",
]
TEMPORAL_FEATURES = [
    "access_interval_std_days",
    "avg_hours_before_deadline",
    "on_time_submission_ratio",
]
VOLUME_FEATURES = ["lms_login_freq", "lms_total_clicks"]
ALL_BEHAVIORAL_FEATURES = SES_FEATURES + TEMPORAL_FEATURES + VOLUME_FEATURES
FULL_12_FEATURES = FORMATIVE_Z + ALL_BEHAVIORAL_FEATURES


def sha256_file(path: str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_harmonize_dataset(
    csv_path: str = "data/dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv",
    verify_hash: bool = True,
) -> pd.DataFrame:
    """
    Load the anonymized empirical dataset, verify cryptographic SHA-256 integrity,
    and harmonize Indonesian/English column aliases into standardized schema identifiers.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Please place 'dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv' "
            f"(expected SHA-256: {EXPECTED_DATASET_SHA256}) in the data/ directory."
        )
    if verify_hash:
        digest = sha256_file(csv_path)
        if digest != EXPECTED_DATASET_SHA256:
            print(f"[WARNING] Dataset SHA-256 mismatch! Got {digest}, expected {EXPECTED_DATASET_SHA256}.")

    df = pd.read_csv(csv_path)
    alias_map = {
        "nim_anon": "student_id",
        "uts_score": "mid_exam_score",
        "tugas_avg": "assignment_avg",
        "uas_score": "final_exam_score",
        "nilai_akhir": "final_grade",
        "kode_mk": "course_id",
        "nama_mk": "course_name",
        "kelas": "class_id",
    }
    df = df.rename(columns={k: v for k, v in alias_map.items() if k in df.columns and v not in df.columns})


    if "semester" not in df.columns:
        sem_map = {"MK_1": 5, "MK_2": 3, "MK_3": 1}
        df["semester"] = df["course_id"].map(sem_map).fillna(3).astype(int)

    # Derive SES sub-components and composite score from behavioral/engagement indicators if not explicitly present
    if "ses_interaction_pct" not in df.columns:
        if "ess_srl_score" in df.columns:
            base_int = ((df["ess_srl_score"] - 1.0) / 4.0 * 100.0).clip(0.0, 100.0)
        else:
            base_int = (df["on_time_submission_ratio"] * 100.0).clip(0.0, 100.0)
        df["ses_interaction_pct"] = (0.7 * base_int + 0.3 * (df["on_time_submission_ratio"] * 100.0)).clip(0.0, 100.0)

    if "ses_feedback_pct" not in df.columns:
        if "ess_motivation_score" in df.columns:
            base_fb = ((df["ess_motivation_score"] - 1.0) / 4.0 * 100.0).clip(0.0, 100.0)
        else:
            base_fb = (df["on_time_submission_ratio"] * 100.0).clip(0.0, 100.0)
        df["ses_feedback_pct"] = (0.7 * base_fb + 0.3 * (df["quiz_avg"].clip(0.0, 100.0))).clip(0.0, 100.0)

    if "ses_attendance_pct" not in df.columns:
        reg_factor = (1.0 - (df["access_interval_std_days"].clip(0.0, 6.0) / 6.0)).clip(0.0, 1.0)
        login_factor = (df["lms_login_freq"].clip(0.0, 60.0) / 60.0).clip(0.0, 1.0)
        df["ses_attendance_pct"] = (0.5 * (reg_factor * 100.0) + 0.5 * (login_factor * 100.0)).clip(0.0, 100.0)

    if "student_engagement_score" not in df.columns:
        df["student_engagement_score"] = (
            0.30 * df["ses_interaction_pct"]
            + 0.30 * df["ses_feedback_pct"]
            + 0.40 * df["ses_attendance_pct"]
        ).clip(0.0, 100.0)

    if "final_grade" not in df.columns:
        df["final_grade"] = (
            0.20 * df["assignment_avg"]
            + 0.15 * df["quiz_avg"]
            + 0.30 * df["mid_exam_score"]
            + 0.35 * df["final_exam_score"]
        )
    if "final_exam_risk" not in df.columns:
        df["final_exam_risk"] = (df["final_exam_score"] < 65.0).astype(int)
    if "weighted_grade_risk" not in df.columns:
        df["weighted_grade_risk"] = (df["final_grade"] < 65.0).astype(int)

    return df


def fold_standardize_formative(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mode: str = "within_course_loco",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Leakage-free fold-wise Z-score standardization of pre-final formative assessments:
    - 'within_course_in_sample': uses training-fold course mean/SD applied to matching test course
      (Stratified 5-Fold CV & 10-Fold GroupKFold).
    - 'within_course_loco': standardizes each training course internally, and standardizes the unseen
      target course using solely target course pre-final formative mean/SD (simulating pre-UAS
      deployment without exposing target Final Exam labels).
    - 'source_only_pooled': standardizes both training and unseen target observations using a single
      pooled mean/SD computed strictly across source training observations (exploratory scaling check).
    """
    tr = train_df.copy()
    te = test_df.copy()

    if mode == "within_course_in_sample":
        for col, zcol in zip(FORMATIVE_RAW, FORMATIVE_Z):
            stats = tr.groupby("course_id")[col].agg(["mean", "std"])
            tr_sd = tr["course_id"].map(stats["std"]).replace(0, 1.0).fillna(1.0)
            te_sd = te["course_id"].map(stats["std"]).replace(0, 1.0).fillna(1.0)
            tr[zcol] = (tr[col] - tr["course_id"].map(stats["mean"])) / tr_sd
            te[zcol] = (te[col] - te["course_id"].map(stats["mean"])) / te_sd
    elif mode == "within_course_loco":
        for col, zcol in zip(FORMATIVE_RAW, FORMATIVE_Z):
            stats = tr.groupby("course_id")[col].agg(["mean", "std"])
            tr_sd = tr["course_id"].map(stats["std"]).replace(0, 1.0).fillna(1.0)
            tr[zcol] = (tr[col] - tr["course_id"].map(stats["mean"])) / tr_sd
            te_mean = te[col].mean()
            te_std = te[col].std(ddof=1) if te[col].std(ddof=1) > 0 else 1.0
            te[zcol] = (te[col] - te_mean) / te_std
    elif mode == "source_only_pooled":
        for col, zcol in zip(FORMATIVE_RAW, FORMATIVE_Z):
            mu = tr[col].mean()
            sd = tr[col].std(ddof=1) if tr[col].std(ddof=1) > 0 else 1.0
            tr[zcol] = (tr[col] - mu) / sd
            te[zcol] = (te[col] - mu) / sd
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")

    return tr, te


def bayes_prior_odds_recalibrate(
    probs: np.ndarray,
    source_prior: float,
    target_prior: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Target-label-free Bayesian prior-odds recalibration (Saerens et al., 2002):
    P_cal(y=1|x) = [P_src(y=1|x) * (pi_tgt / pi_src)] /
                   [P_src(y=1|x) * (pi_tgt / pi_src) + (1 - P_src(y=1|x)) * ((1 - pi_tgt) / (1 - pi_src))]
    """
    p = np.clip(probs, eps, 1.0 - eps)
    pi_s = np.clip(source_prior, eps, 1.0 - eps)
    pi_t = np.clip(target_prior, eps, 1.0 - eps)
    num = p * (pi_t / pi_s)
    den = num + (1.0 - p) * ((1.0 - pi_t) / (1.0 - pi_s))
    return num / den


def murphy_brier_decomposition(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """
    10-bin Murphy (1973) Brier score decomposition:
    Brier = Reliability - Resolution + Uncertainty + Within-Bin residual.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n_total = len(y_true)
    o_bar = np.mean(y_true)
    uncertainty = o_bar * (1.0 - o_bar)
    brier = np.mean((y_prob - y_true) ** 2)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)

    reliability = 0.0
    resolution = 0.0
    within_bin = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        nk = np.sum(mask)
        if nk > 0:
            fk = np.mean(y_prob[mask])
            ok = np.mean(y_true[mask])
            reliability += (nk / n_total) * ((fk - ok) ** 2)
            resolution += (nk / n_total) * ((ok - o_bar) ** 2)
            # Exact within-bin residual: Brier = REL - RES + UNC + within_bin
            within_bin += np.sum((y_prob[mask] - fk) ** 2 + 2.0 * (y_prob[mask] - fk) * (ok - y_true[mask])) / n_total

    return {
        "brier": float(brier),
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "within_bin": float(within_bin),
    }


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = min(running_max, 1.0)
    return [float(x) for x in adjusted]


def course_stratified_paired_bootstrap(
    y_true: np.ndarray,
    courses: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric_fn,
    n_boot: int = 2000,
    seed: int = RANDOM_STATE,
) -> dict:
    """
    2,000-iteration course-stratified paired bootstrap comparing model A minus model B.
    """
    rng = np.random.default_rng(seed)
    unique_courses = np.unique(courses)
    course_indices = {c: np.where(courses == c)[0] for c in unique_courses}

    point_diff = float(metric_fn(y_true, score_a) - metric_fn(y_true, score_b))
    boot_diffs = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        sampled_idx = np.concatenate([
            rng.choice(idxs, size=len(idxs), replace=True) for idxs in course_indices.values()
        ])
        boot_diffs[b] = metric_fn(y_true[sampled_idx], score_a[sampled_idx]) - metric_fn(
            y_true[sampled_idx], score_b[sampled_idx]
        )

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    p_le = np.mean(boot_diffs <= 0.0)
    p_ge = np.mean(boot_diffs >= 0.0)
    # Two-sided floor: the smallest non-zero two-sided value attainable with n_boot
    # replicates is 2/n_boot (one replicate on one side, doubled). Earlier revisions used
    # 1/n_boot, which fell below that attainable minimum.
    p_val = max(2.0 * min(p_le, p_ge), 2.0 / n_boot)
    se_mc = np.sqrt(p_val * (1.0 - p_val) / n_boot)

    return {
        "point_diff": point_diff,
        "boot_mean": float(np.mean(boot_diffs)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(min(p_val, 1.0)),
        "se_mc": float(se_mc),
    }


# ---------------------------------------------------------------------------
# Added in revision: exact statistics and diagnostics (no change to data)
# ---------------------------------------------------------------------------

def exact_wilcoxon_two_sided(x, y) -> tuple[float, float]:
    """
    Exact two-sided Wilcoxon signed-rank test (zero differences dropped, average ranks for ties).
    The null distribution of W+ is enumerated over all 2^n sign patterns; the two-sided p-value is
    P(|W+ - mu| >= |w_obs - mu|) under H0, where mu = n(n+1)/4 is the null mean of W+.
    Returns (W, p) with W = min(W+, W-).
    """
    from scipy.stats import rankdata
    import itertools

    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[d != 0.0]
    n = len(d)
    if n == 0:
        return 0.0, 1.0
    ranks = rankdata(np.abs(d))
    w_plus_obs = float(ranks[d > 0].sum())
    w_minus_obs = float(ranks[d < 0].sum())
    w_obs = min(w_plus_obs, w_minus_obs)
    total = float(ranks.sum())
    # Enumerate W+ under H0 (every sign pattern equally likely)
    sums = np.zeros(1)
    for r in ranks:
        sums = np.concatenate([sums, sums + r])
    mu = total / 2.0
    p = float(np.mean(np.abs(sums - mu) >= abs(w_plus_obs - mu) - 1e-12))
    return w_obs, min(1.0, p)


def ses_derivation_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transparency diagnostic: the archived CSV does not contain platform SES sub-scores, so
    they are derived in load_and_harmonize_dataset(). This reports how much of the derived
    SES is a deterministic function of other predictors used in the same models.
    """
    from sklearn.linear_model import LinearRegression

    rows = []
    specs = {
        "all_derivation_inputs": ["quiz_avg", "access_interval_std_days", "lms_login_freq",
                                  "on_time_submission_ratio", "ess_srl_score", "ess_motivation_score"],
        "non_ESS_inputs": ["quiz_avg", "access_interval_std_days", "lms_login_freq", "on_time_submission_ratio"],
    }
    y = df["student_engagement_score"].values
    for label, cols in specs.items():
        cols_present = [c for c in cols if c in df.columns]
        r2 = LinearRegression().fit(df[cols_present].values, y).score(df[cols_present].values, y)
        rows.append({"diagnostic": f"R2_SES_on_{label}", "value": round(float(r2), 4)})
    raw_present = all(c in df.columns for c in ["student_engagement_score"])
    rows.append({"diagnostic": "platform_SES_columns_in_csv", "value": "none (derived in code)"
                 if not raw_present else "see loader"})
    rows.append({"diagnostic": "SES_derivation_formula",
                 "value": "composite=0.3*interaction+0.3*feedback+0.4*attendance; "
                          "interaction=0.7*ESS_SRL_pct+0.3*on_time_pct; "
                          "feedback=0.7*ESS_motivation_pct+0.3*quiz_avg; "
                          "attendance=0.5*regularity(1-SD/6)+0.5*login(/60)"})
    return pd.DataFrame(rows)


def semi_oos_triage(df: pd.DataFrame) -> dict:
    """
    Semi-out-of-sample evaluation of the descriptive conjunctive triage rule
    (mid_exam_z < 0 AND SES < 60 AND access SD > 2.5 days) under LOCO-CV:
    mid_exam_z is standardized from the two training courses of each fold; the behavioral
    cutoffs are fixed a priori (descriptive, not fitted).
    """
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

    flags = np.zeros(len(df), dtype=int)
    courses = df["course_id"].values
    for held in np.unique(courses):
        tr = df[courses != held]
        te_mask = courses == held
        mu = tr["mid_exam_score"].mean()
        sd = tr["mid_exam_score"].std(ddof=1)
        z = (df.loc[te_mask, "mid_exam_score"] - mu) / sd
        flags[te_mask] = (
            (z < 0.0)
            & (df.loc[te_mask, "student_engagement_score"] < 60.0)
            & (df.loc[te_mask, "access_interval_std_days"] > 2.5)
        ).astype(int).values
    y = df["final_exam_risk"].values
    return {
        "flagged_n": int(flags.sum()),
        "flagged_pct": round(100 * flags.mean(), 2),
        "precision": round(100 * precision_score(y, flags), 2),
        "recall": round(100 * recall_score(y, flags), 2),
        "accuracy": round(100 * accuracy_score(y, flags), 2),
        "f1": round(f1_score(y, flags), 4),
        "tp": int(((flags == 1) & (y == 1)).sum()),
        "fp": int(((flags == 1) & (y == 0)).sum()),
        "fn": int(((flags == 0) & (y == 1)).sum()),
        "tn": int(((flags == 0) & (y == 0)).sum()),
    }
