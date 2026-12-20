# Data Directory

This directory contains the empirical dataset files used by `python src/run_all.py`:

- **Primary Dataset Filename:** `dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv` (also bundled as `dataset_empiris_edm_pgsd_25sks_10kelas.csv`)
- **Sample Size:** `N = 435` unique undergraduate students across `10` parallel classes (`KLS_01`–`KLS_10`) and `3` courses (`MK_1`–`MK_3`; `25` SKS total)
- **Privacy & Governance:** Fully de-identified post hoc under Institutional Quality Assurance Governance Charter & Dean's Exemption Decree No. 114/FKIP-UKISPR/IX/2024 (September 18, 2024) in compliance with Indonesia's Personal Data Protection Law (UU No. 27 Tahun 2022 / UU PDP). All 30 quasi-identifier cells (`course_id x class_id x ses_stratum`) satisfy strict $k$-anonymity ($\min k \ge 5$).
- **Current Dataset SHA-256 Checksum (identical for both CSV files):**
  `5b2894f28f8447059d8e6a0a038de07c09d872e1e8224da14650244f272f8d7d`
- **Integrity Status:** Both `dataset_empiris_edm_pgsd_25sks_10kelas.csv` and `dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv` are byte-for-byte identical (LF line endings, `N = 435` rows × `19` columns, no missing values).

## Verify Dataset Integrity

**macOS / Linux:**
```bash
shasum -a 256 data/dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv
```

**Windows (PowerShell):**
```powershell
Get-FileHash -Algorithm SHA256 data\dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv
```
