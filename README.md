# Pharmacovigilance Signal Engine

[![CI — Pharmacovigilance Signal Engine](https://github.com/subhankarmaitra30/pharmacovigilance-signal-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/subhankarmaitra30/pharmacovigilance-signal-engine/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Production-grade, memory-bounded columnar ETL, longitudinal relational reconciliation, and FDR-controlled disproportionality signal detection (PRR, ROR, $\chi^2$, Benjamini-Hochberg FDR, Mantel-Haenszel) on multi-table US HHS/CDC/FDA VAERS 2021 surveillance records.**

---

## Executive Scientific Summary

Passive pharmacovigilance databases (e.g., US VAERS) act as early-warning biomedical sensors, yet naive tabular analyses routinely fail due to two compounding defects: **systems/relational corruption** (CPython `object` heap bloat, silent $1:N$ / $N:M$ join fan-out, and unmodeled longitudinal follow-up updates) and **biostatistical fallacies** (ranking raw counts without exposure denominators, omitting multiple-testing control, and ignoring demographic confounding).

This repository implements an end-to-end, test-verified computational epidemiology engine (`pv_engine`) across **2.61 million raw multi-table rows** (`2021VAERSDATA`, `2021VAERSVAX`, `2021VAERSSYMPTOMS`), transforming legacy `ISO-8859-1` archives into a Star-Schema Apache Parquet lakehouse and surfacing biologically concordant safety signals with strict epistemic boundaries.

---

## Key Empirical Findings & Verified Systems Benchmarks

| Pipeline Stage | Metric / Forensic Audit | Verified Empirical Result |
| :--- | :--- | :--- |
| **Stage I: Columnar ETL** | Aggregate 3-Table Deep RAM (2.61M rows) | **2,056.5 MB $\to$ 254.8 MB** (**-87.6%**, 8.1x smaller) |
| **Stage I: Hot-Cold Split** | Primary `VAERSDATA` Hot Core RAM | **1,435.8 MB $\to$ 115.6 MB** (**-91.95%**) |
| **Stage I: Read Latency** | 3-Table Cold Read (`csv.gz` vs. Zstd Parquet) | **7.93s $\to$ 0.26s** (**30.3x faster**) |
| **Stage II: Forensic Discovery** | Longitudinal CDC `ORDER` Follow-ups in `VAERSDATA` | **15,236** extra rows across **14,078** IDs (**423** non-monotonic `ORDER` vs. `RECVDATE`) |
| **Stage II: Coalesced Policy** | Clinical Fidelity Recovered vs. Naive Deduplication | **+177 deaths** saved vs. `keep='first'`; **+945 ages** saved vs. `keep='last'` |
| **Stage II: Join Pitfall Audit** | Naive $1:N$ COVID-19 Mortality Join Inflation | **10,381 $\to$ 13,006 rows** (**+25.29%** global numerator overcount) |
| **Stage II: MedDRA Unpivot** | Wide `SYMPTOM1..5` Normalization | **3,231,371** unique `(VAERS_ID, PT)` pairs (**11,261** MedDRA PTs; **32,513** dups pruned) |
| **Stage IV: Confounder Audit** | Age-Adjusted Mantel-Haenszel OR (`DIED`, $n=667{,}898$) | Pfizer vs. Moderna: **1.058 $\to$ 1.419** (**+34.1%**); Janssen vs. Pfizer: **1.139 $\to$ 1.653** (**+45.1%**) |
| **Stage IV: Temporal Dynamics** | Onset Latency Separation (`NUMDAYS`, 6 Archetypes) | **Kruskal-Wallis $H = 15{,}360.81$** (Exact $-\log_{10} p = \mathbf{3{,}329.8}$) |

---

## Visual Research Highlights

### Stage I — Memory-Bounded Columnar ETL & Hot-Cold Vertical Partitioning
Validates SHA-256 provenance digests (`data/raw/SHA256SUMS.txt`), separates unstructured clinical narratives (`SYMPTOM_TEXT`, `HISTORY`, `LAB_DATA`) into a cold Parquet store without data loss, and enforces PyArrow-backed dictionary encoding and explicit 1-byte booleans.

![Stage I ETL Memory Benchmark](reports/figures/fig01_etl_memory_benchmark.png)

### Stage II — Longitudinal Reconciliation, MedDRA Cardinality & Join Inflation Audit
Exposes and reconciles 15,236 partial-delta follow-up reports (`ORDER` vs. chronological `RECVDATE`), unpivots spillover `SYMPTOM1..5` rows into a Star-Schema Gold layer, and quantifies naive $1:N$ mortality numerator inflation across top named COVID-19 vaccine lots.

![Stage II Relational Pitfall Audit](reports/figures/fig02_relational_pitfall_audit.png)

### Stage III — Vectorized FDA/WHO Disproportionality Signal Scan (PRR, ROR & BH-FDR)
Mitigates 2021 COVID-19 masking bias via mutually exclusive within-class contrasts (**Viral-Vector `JANSSEN` vs. mRNA** and **`PFIZER-BIONTECH` vs. `MODERNA`**) plus cross-class and `VARZOS` positive-control scans, enforcing $a \ge 3$, $\text{PRR} \ge 2.0$, $\chi^2_{\text{Yates}} \ge 4.0$, $`\text{ROR}_{95\%\text{ lower}} > 1.0`$, and **Benjamini-Hochberg FDR $q < 0.01$**.

![Stage III Disproportionality Volcano Scan](reports/figures/fig03_disproportionality_volcano.png)

### Stage IV — Age-Stratified Confounding (Mantel-Haenszel) & Immunological Onset Latency
Quantifies demographic confounding across 6 age strata (`0–17` to `80+`) with Wilson 95% CIs and Mantel-Haenszel $\text{OR}_{\text{MH}}$, paired with non-parametric onset latency profiling (`NUMDAYS`) recovering canonical immunological windows from `Anaphylactic reaction` (median 0d) and `Pyrexia` (1d) through `Myocarditis` (3d), `Injection site erythema` (3d, IQR 1–8d), `Guillain-Barre syndrome` (12d), and `Pulmonary embolism` (13d).

![Stage IV Confounder & Temporal Audit](reports/figures/fig04_confounder_temporal_audit.png)

---

## Repository Architecture

```text
pharmacovigilance-signal-engine/
├── .github/workflows/ci.yml       # Automated GitHub Actions CI (pytest invariant suite)
├── data/
│   ├── raw/SHA256SUMS.txt         # Cryptographic provenance manifest (raw archives gitignored)
│   └── processed/                 # Local Zstd Apache Parquet lakehouse & Star-Schema Gold layer
├── notebooks/
│   ├── 01_pharmacovigilance_signal_engine.ipynb  # End-to-end narrative research workflow
│   └── 01_pharmacovigilance_signal_engine.py     # Jupytext-paired clean Python mirror for Git diffs
├── reports/figures/               # 300-DPI publication figures (fig01–fig04)
├── src/pv_engine/
│   ├── ingest.py                  # Provenance verification, Hot-Cold ETL, RAM/latency benchmarks
│   ├── integrate.py               # Chronological ORDER reconciliation, MedDRA unpivoting, Gold layer
│   └── signals.py                 # Vectorized PRR/ROR/FDR, underflow-safe -log10(p), MH OR, Kruskal-Wallis
├── tests/
│   └── test_pv_engine.py          # 9 deterministic unit & invariant tests (incl. Simpson's Paradox)
├── environment.yml                # Reproducible cross-platform Conda environment (--from-history)
└── pyproject.toml                 # Editable package specification (pv_engine)
```

---

## Reproducibility & Quickstart

### 1. Environment & Editable Package Installation
```bash
git clone [https://github.com/subhankarmaitra30/pharmacovigilance-signal-engine.git](https://github.com/subhankarmaitra30/pharmacovigilance-signal-engine.git)
cd pharmacovigilance-signal-engine
conda env create -f environment.yml
conda activate pv_engine
pip install -e . --no-deps
```

### 2. Run the Automated Invariant & Unit Test Suite (No External Data Needed)
```bash
pytest -v
```

### 3. Reproduce the Full 2021 VAERS Pipeline
1. Download `2021VAERSData.zip` from the official US HHS VAERS Datasets Portal.
2. Extract and compress the three CSVs into `data/raw/` (`2021VAERSDATA.csv.gz`, `2021VAERSVAX.csv.gz`, `2021VAERSSYMPTOMS.csv.gz`).
3. Execute `notebooks/01_pharmacovigilance_signal_engine.ipynb` top-to-bottom (`Restart -> Run All`) using the `Python (pv_engine)` kernel.

---

## Scientific Scope & Epistemic Boundaries

VAERS is a passive, spontaneous surveillance system. Reports are unverified, lack unvaccinated control groups, lack product- or lot-level exposure denominators, and are subject to stimulated reporting and underreporting biases. Consequently, all disproportionality metrics (PRR, ROR, BH-FDR), Mantel-Haenszel reporting odds ratios, and onset latency distributions generated by `pv_engine` are strictly hypothesis-generating signal detectors and must never be interpreted as causal incidence rates or clinical risk proofs without formal validation in active EHR surveillance networks (e.g., CDC Vaccine Safety Datalink or FDA BEST).

---

## Methodology Card & Academic Citation

* Full statistical specifications, relational integrity guardrails, and passive-surveillance caveats are documented in **[`docs/METHODOLOGY_AND_DATA_CARD.md`](docs/METHODOLOGY_AND_DATA_CARD.md)**.
* To cite this pipeline in academic work, use GitHub's **Cite this repository** button (powered by [`CITATION.cff`](CITATION.cff)).

## License

Released under the MIT License.
