"""
Master deterministic execution entrypoint for:
'Within-Program Cross-Course Generalizability in Multi-Source Learning Analytics:
Integrating Standardized Formative Assessments, LMS Temporal Dynamics, and Edlink
Student Engagement Scores for Academic Risk Prediction' (Kurniawan & Payong, 2026).

Usage:
    python src/run_all.py
"""

import io
import os
import platform
import sys
import time
from contextlib import redirect_stdout
from importlib import import_module

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (EXPECTED_DATASET_SHA256, RANDOM_STATE, load_and_harmonize_dataset, sha256_file,
                   ses_derivation_diagnostics)

s01 = import_module("01_descriptive_and_correlations")
s02 = import_module("02_hierarchical_cv_benchmarks")
s03 = import_module("03_loco_cv_ablations_and_calibration")
s04 = import_module("04_xai_stratification_and_ols")
s05 = import_module("05_privacy_k_anonymity_audit")
s06 = import_module("06_generate_figures")
s07 = import_module("07_manuscript_reconciliation")


def main():
    t0 = time.time()
    buf = io.StringIO()

    class TeeStream:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)

        def flush(self):
            for s in self.streams:
                s.flush()

    tee = TeeStream(sys.stdout, buf)
    with redirect_stdout(tee):
        print("=" * 80)
        print(f"CROSS-COURSE MULTI-SOURCE LEARNING ANALYTICS PIPELINE (random_state={RANDOM_STATE})")
        print(f"Expected Dataset SHA-256: {EXPECTED_DATASET_SHA256}")
        print("=" * 80)

        csv_path = "data/dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv"
        df = load_and_harmonize_dataset(csv_path)
        actual_sha = sha256_file(csv_path)
        print(f"[0/6] Loaded dataset: N = {len(df)} unique students across {df['class_id'].nunique()} classes.")

        ses_derivation_diagnostics(df).to_csv("results/tables/ses_derivation_diagnostics.csv", index=False)
        print("[0/6] SES derivation diagnostics written (platform SES not present in CSV).")
        s01.run_descriptive_summary(df)
        s02.run_hierarchical_cv(df)
        s03.run_loco_cv_suite(df)
        s04.run_xai_and_observational_models(df)
        s05.run_k_anonymity_audit(df)
        s06.run_generate_figures(df)
        s07.run_reconciliation("results/tables")
        # Revision stages 08-12 (run as separate scripts from the repository root).
        import subprocess
        for stage in ["08_supplementary_analyses.py", "09_regularity_ei_decomposition.py",
                      "10_robustness_checks.py", "11_additional_checks.py",
                      "12_additional_reanalysis.py"]:
            print(f"[revision] running src/{stage}")
            rc = subprocess.run([sys.executable, "-I", os.path.join("src", stage)]).returncode
            if rc != 0:
                raise SystemExit(f"Stage {stage} failed with exit code {rc}")

        elapsed = time.time() - t0
        print("=" * 80)
        print(f"ALL PIPELINE STAGES (01-12) COMPLETED SUCCESSFULLY IN {elapsed:.2f}s")
        print("=" * 80)

    os.makedirs("results/logs", exist_ok=True)
    log_path = "results/logs/run_pipeline_latest.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write("=" * 80 + "\n")
        lf.write("EDM CROSS-COURSE MULTI-SOURCE LEARNING ANALYTICS PIPELINE RUN LOG (revised; see README)\n")
        lf.write("=" * 80 + "\n")
        lf.write(f"Python Version        : {platform.python_version()} ({platform.platform()})\n")
        from importlib.metadata import version as _pkgver
        lf.write("Package Versions      : " + ", ".join(f"{p}=={_pkgver(p)}" for p in
                 ["numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "matplotlib"]) + "\n")
        lf.write(f"Dataset SHA match     : {actual_sha == EXPECTED_DATASET_SHA256}\n")
        lf.write(f"Dataset Path          : {csv_path}\n")
        lf.write(f"Dataset SHA-256       : {actual_sha}\n")
        lf.write(f"Expected SHA-256      : {EXPECTED_DATASET_SHA256}\n")
        lf.write(f"Master Entrypoint     : src/run_all.py (random_state={RANDOM_STATE}, n_jobs=1)\n")
        lf.write(f"Duration (sec)        : {elapsed:.2f}s\n")
        lf.write("Exit Code             : 0\n\n")
        lf.write("--- STDOUT ---\n")
        lf.write(buf.getvalue())
        lf.write("=" * 80 + "\n")


if __name__ == "__main__":
    main()
