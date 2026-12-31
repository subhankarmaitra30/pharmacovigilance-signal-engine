# Methodology & Data Card: Pharmacovigilance Signal Engine (`pv_engine` v1.0.0)

## 1. System & Statistical Specification
* **Developer:** Subhankar Maitra
* **Version:** `1.0.0` (December 2026)
* **Architecture:** Memory-bounded Zstd Apache Parquet columnar ETL, longitudinal relational reconciliation (`VAERSDATA`, `VAERSVAX`, `VAERSSYMPTOMS`), MedDRA symptom unpivoting, and frequentist disproportionality signal detection.
* **Statistical Estimators:** Proportional Reporting Ratio (PRR), Reporting Odds Ratio (ROR) with 95% Woolf confidence intervals, underflow-safe log-tail Pearson χ² test, Benjamini–Hochberg False Discovery Rate (FDR) multiplicity control, and Mantel–Haenszel age/sex-stratified confounding adjustment.
* **License:** MIT

## 2. Intended Use & Out-of-Scope Applications
* **Primary Intended Use:** Reproducible computational epidemiology and pharmacovigilance engineering benchmark for automated post-marketing adverse-event signal generation and confounding-aware hypothesis screening.
* **Out-of-Scope / Prohibited Use:** **Not** a causal inference engine or clinical regulatory adjudication system. Disproportionality signals from passive surveillance must never be interpreted as incidence rates, comparative safety proofs, or causal drug/vaccine effects.

## 3. Data Provenance & Integrity Controls
* **Source Cohort:** Public US HHS/CDC/FDA Vaccine Adverse Event Reporting System (VAERS) 2021 multi-table release (~2.61 million raw relational rows across demographics, vaccine exposures, and MedDRA preferred terms).
* **Relational Guardrails:** Explicit deduplication and longitudinal reconciliation preventing 1:N multi-vaccine / multi-symptom join fan-out inflation; strict schema typing eliminating CPython `object` heap bloat.

## 4. Known Passive Surveillance Biases & Epistemic Boundaries
* **Absence of Exposure Denominators:** VAERS records spontaneous adverse event reports without total doses administered per product or age stratum; PRR/ROR reflect *reporting disproportion*, not true population incidence.
* **Reporting Biases:** Subject to stimulated reporting (media/publicity notoriety bias), the Weber effect, selective under-reporting of mild events, and institutional batch reporting anomalies.
* **Confounding & Missing Clinical Context:** Co-administered vaccines, baseline comorbidities, and healthcare-seeking differences can confound crude disproportionality estimates; Mantel–Haenszel stratification mitigates measured age/sex confounding but cannot adjust for unmeasured clinical covariates.
