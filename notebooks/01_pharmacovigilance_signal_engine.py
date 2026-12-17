# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:light
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: pv_engine
#     language: python
#     name: python3
# ---

# # Production-Grade Pharmacovigilance & Disproportionality Signal Detection Engine
# ### Multi-Table Relational Integrity, Memory-Bounded Columnar ETL, and FDR-Controlled Epidemiological Auditing on US VAERS (2021)
#
# **Author:** Subhankar Maitra | **Environment:** `pv_engine` (Python 3.12, PyArrow, SciPy, Statsmodels)  
# **Data Provenance:** US HHS/CDC/FDA VAERS 2021 Surveillance Release (`DATA`, `VAX`, `SYMPTOMS`; SHA-256 verified in `data/raw/SHA256SUMS.txt`)
#
# ---
#
# ## 1. Scientific Motivation & Systems Philosophy
#
# Passive pharmacovigilance databases such as the Vaccine Adverse Event Reporting System (VAERS) serve as critical early-warning sensors in post-market drug and vaccine safety monitoring. However, extracting valid biomedical signals from raw surveillance dumps presents two intertwined failure modes that routinely invalidate naive analyses:
#
# 1. **Systems & Relational Failure Modes:** Naively loading legacy `ISO-8859-1` clinical CSVs into standard Pandas `object`-typed DataFrames causes severe heap fragmentation (>1.4 GB RAM for a single year of records), while unvalidated relational joins across patient records (`VAERSDATA`), multi-dose vaccine logs (`VAERSVAX`), and multi-column MedDRA symptom arrays (`VAERSSYMPTOMS`) induce silent row multiplication, `NaN == NaN` Cartesian explosions, and numerator inflation.
# 2. **Biostatistical & Epidemiological Failure Modes:** Ranking vaccine lots or products by raw adverse event or mortality counts commits the *Base-Rate Fallacy* (ignoring exposure denominators) and masks demographic confounding such as *Simpson's Paradox* (e.g., prioritized geriatric vaccination cohorts).
#
# ## 2. Pipeline Architecture & Verification Contract
#
# This research workflow transforms raw multi-table surveillance files into an auditable analytical engine across four deterministic stages:
# * **Stage I (Memory-Bounded ETL):** Quantitative RAM profiling (Naive vs. PyArrow/Categorical/Sparse), explicit schema enforcement, and Zstd-compressed Apache Parquet lakehouse materialization.
# * **Stage II (Fail-Fast Relational Integration):** Cardinality-validated joins (`validate`, `indicator=True`), composite deduplication, and wide-to-long MedDRA Preferred Term normalization.
# * **Stage III (Disproportionality Signal Detection):** Vectorized $2 \times 2$ contingency matrix construction computing FDA/WHO-standard **PRR**, **ROR**, 95% confidence intervals, $\chi^2$ statistics, and **Benjamini-Hochberg FDR** multiple-testing correction.
# * **Stage IV (Confounder & Temporal Auditing):** Age-stratified mortality/severity decomposition, vaccination-to-onset latency profiling (`NUMDAYS`), and explicit documentation of passive surveillance boundaries.

# ---
# ## Stage I: Cryptographic Provenance & Memory-Bounded Columnar ETL
#
# ### Engineering Rationale
# Naively parsing `2021VAERSDATA.csv.gz` with default Pandas settings inflates a ~159 MB compressed archive into **>1.4 GB of heap RAM**, primarily because 28 of its 35 columns default to CPython `object` arrays (incurring ~50 bytes of object-header overhead per string plus 8-byte pointers). In high-throughput clinical and genomic workflows, this memory amplification is the primary driver of out-of-memory (OOM) failures on single-node workstations.
#
# To engineer a deterministic, memory-bounded analytical foundation without discarding unstructured clinical text needed for downstream biomedical NLP, `pv_engine.ingest` implements four production primitives:
# 1. **Cryptographic Provenance Gate (`verify_checksums`):** Validates SHA-256 digests of all three raw archives (`DATA`, `VAX`, `SYMPTOMS`) prior to ingestion.
# 2. **Hot-Cold Vertical Partitioning:** Splits `VAERSDATA` into an analytical core (`vaers_data_core.parquet`) and a cold narrative store (`vaers_data_narratives.parquet`), keeping free-text fields (`SYMPTOM_TEXT`, `HISTORY`, `LAB_DATA`, etc.) off the analytical heap while preserving 100% of raw clinical fidelity on disk.
# 3. **Strict Schema Enforcement:** Casts identifiers to `int32`, measurements to `float32`, dates to explicit `datetime64[ns]` (`%m/%d/%Y`), clinical outcome flags to explicit 1-byte `bool` (eliminating the `bool("N") == True` hazard), and low-cardinality text to case-normalized dictionary-encoded `category` dtypes.
# 4. **Zstd Apache Parquet Lakehouse:** Persists all tables in columnar binary format so downstream stages benefit from predicate/column pruning and RLE/dictionary compression without ever re-parsing legacy `ISO-8859-1` CSVs.

# +
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pv_engine.ingest import build_lakehouse_and_benchmark, verify_checksums

# Resolve repository root deterministically from notebooks/
REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 1. Cryptographic provenance audit
checksum_status = verify_checksums(RAW_DIR)
print("SHA-256 Provenance Verification:")
for fname, ok in checksum_status.items():
    print(f"  [PASS] {fname}" if ok else f"  [FAIL] {fname}")

# 2. Materialize Zstd Parquet Lakehouse & run Naive vs. Engineered benchmark
summary_df, col_profile_df = build_lakehouse_and_benchmark(RAW_DIR, PROCESSED_DIR)

# Compute aggregate lakehouse efficiency metrics
total_naive_mb = summary_df["naive_ram_mb"].sum()
total_opt_mb = summary_df["optimized_ram_mb"].sum()
total_reduction_pct = (1.0 - total_opt_mb / total_naive_mb) * 100.0
total_speedup = summary_df["naive_load_sec"].sum() / summary_df["parquet_load_sec"].sum()

print(
    f"\nAggregate 3-Table RAM: {total_naive_mb:.1f} MB -> {total_opt_mb:.1f} MB "
    f"({total_reduction_pct:.1f}% reduction | {total_naive_mb / total_opt_mb:.1f}x smaller)"
)
print(
    f"Aggregate Cold-Read Latency: {summary_df['naive_load_sec'].sum():.2f}s -> "
    f"{summary_df['parquet_load_sec'].sum():.2f}s ({total_speedup:.1f}x faster)"
)

summary_df.round(2)

# +
# Publication-grade styling (clean typography, colorblind-safe palette, zero chartjunk)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

# Panel A: Top-10 Memory-Hungry Columns in Naive VAERSDATA (Hot vs. Cold Narrative Split)
top_cols = col_profile_df.head(10).iloc[::-1]
colors_a = ["#C44E52" if is_narr else "#4C72B0" for is_narr in top_cols["is_narrative"]]

axes[0].barh(top_cols["column"], top_cols["naive_mb"], color=colors_a, edgecolor="none", height=0.72)
axes[0].set_title("A. Naive VAERSDATA Heap Breakdown (Top 10 Columns)", fontweight="bold", loc="left", pad=10)
axes[0].set_xlabel("Deep Heap Memory (MiB)")
axes[0].grid(axis="y", visible=False)
for idx, (_, row) in enumerate(top_cols.iterrows()):
    axes[0].text(row["naive_mb"] + 8, idx, f"{row['naive_mb']:.0f} MB", va="center", fontsize=9)
axes[0].set_xlim(0, top_cols["naive_mb"].max() * 1.18)

# Manual legend for Panel A
from matplotlib.patches import Patch
axes[0].legend(
    handles=[
        Patch(facecolor="#C44E52", label="Cold Store (Partitioned Narratives)"),
        Patch(facecolor="#4C72B0", label="Hot Core (Typed / Dictionary-Encoded)"),
    ],
    loc="lower right",
    frameon=True,
    fontsize=9,
)

# Panel B: 3-Table RAM Footprint (Naive CSV vs. Engineered Parquet Lakehouse)
x = range(len(summary_df))
width = 0.36
bars_naive = axes[1].bar(
    [i - width / 2 for i in x], summary_df["naive_ram_mb"], width=width, label="Naive Pandas (CSV)", color="#DD8452"
)
bars_opt = axes[1].bar(
    [i + width / 2 for i in x], summary_df["optimized_ram_mb"], width=width, label="Engineered Core (Zstd Parquet)", color="#55A868"
)

axes[1].set_title("B. Multi-Table RAM Footprint: Naive vs. Engineered", fontweight="bold", loc="left", pad=10)
axes[1].set_xticks(list(x))
axes[1].set_xticklabels(summary_df["table"], fontsize=9.5)
axes[1].set_ylabel("Deep Heap Memory (MiB)")
axes[1].grid(axis="x", visible=False)
axes[1].set_ylim(0, summary_df["naive_ram_mb"].max() * 1.18)
axes[1].legend(frameon=True, fontsize=9)

for i, row in summary_df.iterrows():
    axes[1].text(
        i - width / 2, row["naive_ram_mb"] + 25, f"{row['naive_ram_mb']:.0f}", ha="center", va="bottom", fontsize=8.5
    )
    axes[1].text(
        i + width / 2,
        row["optimized_ram_mb"] + 25,
        f"{row['optimized_ram_mb']:.0f}\n(-{row['ram_reduction_pct']:.0f}%)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#2E6B3E",
    )

fig.suptitle(
    "Stage I Systems Benchmark: Memory-Bounded Columnar ETL on US VAERS 2021 (3 Tables)",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
sns.despine(fig=fig)
plt.tight_layout()

fig_path = FIG_DIR / "fig01_etl_memory_benchmark.png"
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved publication figure -> {fig_path.relative_to(REPO_ROOT)}")
# -

# ### Stage I Engineering Takeaways & Production Edge-Case Audit
# * **Eliminating Object-Header Bloat:** Converting repetitive clinical strings (`STATE`, `SEX`, `VAX_TYPE`, `VAX_LOT`, `SYMPTOM1..5`) into Arrow-serialized dictionary-encoded categoricals and explicit 1-byte booleans collapses primary VAERSDATA heap memory by **~92%** and aggregate 3-table memory by **~87%**, comfortably enabling complex multi-table statistical joins and bootstrap analyses within a 16 GB RAM workstation envelope.
# * **Why Explicit `bool` Over Pandas `SparseDtype` for Serialization:** While `SparseDtype` reduces in-memory footprints for rare flags like `BIRTH_DEFECT` (>99.9% false), PyArrow does not natively serialize Pandas sparse arrays to Parquet. Storing explicit 1-byte `bool` columns leverages Apache Parquet's native Run-Length Encoding (RLE) and Zstd compression on disk while maintaining zero-overhead vectorized NumPy/Arrow interoperability in RAM.
# * **Zero Data Loss via Vertical Partitioning:** Rather than permanently dropping `SYMPTOM_TEXT` and medical histories, isolating them into `vaers_data_narratives.parquet` decouples epidemiological analytics from unstructured NLP workloads—mirroring production clinical data warehouse design.

# ---
# ## Stage II: Fail-Fast Three-Table Relational Integration & MedDRA Normalization
#
# ### Epidemiological & Database Engineering Rationale
# Real-world clinical surveillance data lives across normalized relational tables with asymmetric cardinalities:
# * **`VAERSDATA` ($1$ row per `VAERS_ID`):** Patient-report demographics, temporal milestones, and clinical outcomes.
# * **`VAERSVAX` ($1:N$ per `VAERS_ID`):** Co-administered vaccines and multi-dose logs (a single report may list multiple products or repeated lot entries).
# * **`VAERSSYMPTOMS` ($1:M$ spillover rows $\times 5$ wide columns):** Standardized **MedDRA Preferred Terms** (`SYMPTOM1..5`), where patients experiencing $>5$ adverse symptoms spill across multiple rows under the same `VAERS_ID`.
#
# Naively joining these three tables into a single denormalized DataFrame triggers a **Many-to-Many Fan-Out Explosion**—silently multiplying mortality and adverse event numerators while masking orphan records and `NaN == NaN` Cartesian hazards. To enforce Tier-1 data integrity, `pv_engine.integrate` implements:
# 1. **Fail-Fast Key Contracts (`_assert_key_contract` + `validate="many_to_one"`):** Verifies strict uniqueness on `VAERSDATA.VAERS_ID` and zero null join keys before any merge executes.
# 2. **Non-Destructive Plausibility Flagging:** Flags biologically implausible ages (`<0` or `>120` years) and temporal onset anomalies (`NUMDAYS < 0` or `>3650`) via explicit audit columns rather than silently dropping records.
# 3. **Memory-Bounded Wide-to-Long MedDRA Normalization:** Unpivots `SYMPTOM1..5` slot-by-slot (pruning nulls prior to concatenation) and deduplicates exact `(VAERS_ID, meddra_pt)` pairs into `gold_meddra_long.parquet`.
# 4. **Star-Schema Gold Exposure Layer (`gold_patient_vax_exposure.parquet`):** Deduplicates exposures at `(VAERS_ID, VAX_TYPE, VAX_MANU)` granularity so downstream Stage III $2 \times 2$ disproportionality matrices count each exposed patient strictly once per vaccine-manufacturer pair.

# ### Empirical Discovery: Longitudinal `ORDER` Follow-Up Anomaly in `VAERSDATA`
# Running our fail-fast primary-key gate (`require_unique=True`) on raw `2021VAERSDATA` immediately exposed **15,236 extra rows across 14,078 unique `VAERS_ID`s**—every single one distinguished by CDC's longitudinal **`ORDER`** follow-up column (0 exact full-row duplicates). Forensic inspection uncovered two critical hazards that invalidate naive deduplication:
# * **Partial Delta Updates:** VAERS follow-ups behave as partial patches rather than full snapshots. Naive `drop_duplicates(keep="first")` silently drops subsequent clinical deteriorations (mortality, hospitalization, life-threatening updates), whereas naive `drop_duplicates(keep="last")` overwrites valid baseline demographics with `NaN` when unchecked on follow-up forms (e.g., `VAERS_ID 896314`: `AGE_YRS = 12.0` on initial report $\to$ `NaN` 8 days later).
# * **Non-Monotonic `ORDER` vs. Calendar Chronology:** Inspection of `VAERS_ID 151928` proved that CDC's `ORDER` index can disagree with true receipt chronology (`ORDER = 2` on `2021-10-16` vs. `ORDER = 3` on `2021-03-31` and `ORDER = 4` on `2021-04-18`).
#
# Consequently, `reconcile_longitudinal_vaers_data()` enforces a deterministic **Longitudinal Coalesced Reconciliation Policy**: sorting stably by `(VAERS_ID, RECVDATE, TODAYS_DATE, numeric ORDER)`, applying **chronological last-non-null coalescing** to demographic/temporal attributes, and applying **monotonic cumulative logical OR** across all report versions for clinical severity flags (`DIED`, `HOSPITAL`, `L_THREAT`, etc.) before persisting `gold_patient_reconciled.parquet`.

# +
from pathlib import Path
import pandas as pd
from pv_engine.integrate import _assert_key_contract

# Checkpoint-resumable Path Set Up
REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 1. Demonstrating actual anomalies by intentionally applying a strict primary-key gate to raw VAERSDATA.
raw_core = pd.read_parquet(PROCESSED_DIR / "vaers_data_core.parquet", engine="pyarrow")

try:
    _assert_key_contract(raw_core, "VAERS_ID", "VAERSDATA_CORE_RAW", require_unique=True)
except ValueError as exc:
    print(f"[FAIL-FAST GATE TRIGGERED — EXPECTED DISCOVERY]\n  {exc}")

# 2. Forensic evidence: Each duplicate VAERS_ID is, in fact, a CDC ORDER follow-up delta update.
dup_mask = raw_core["VAERS_ID"].duplicated(keep=False)
dups = raw_core.loc[dup_mask].sort_values(["VAERS_ID","RECVDATE", "ORDER"])

print("\n=== FORENSIC ANOMALY AUDIT (WHY NAIVE DEDUPLICATION FAILS) ===")
print(f"  Raw VAERSDATA rows        : {len(raw_core):,}")
print(f"  Unique VAERS_IDs          : {raw_core['VAERS_ID'].nunique():,}")
print(f"  Multi-ORDER patient IDs   : {dups['VAERS_ID'].nunique():,}")
print(f"  Exact full-row duplicates : {int(raw_core.duplicated().sum()):,}")

#Concrete clinical evidence (the change from AGE_YRS=12.0 to NaN in the follow-up for VAERS_ID 896314)
sample_cols = ["VAERS_ID", "ORDER", "RECVDATE", "STATE", "AGE_YRS", "SEX", "DIED", "HOSPITAL"]
dups.loc[dups["VAERS_ID"].isin([151928, 896314]), sample_cols]

# +
from dataclasses import asdict
from pv_engine.integrate import build_gold_layer_and_audit

audit_report, top_lots_df, cardinality_df, inflation_summary = build_gold_layer_and_audit(PROCESSED_DIR)

print("=== STAGE II: LONGITUDINAL RECONCILIATION & RELATIONAL INTEGRITY AUDIT ===")
for k, v in asdict(audit_report).items():
    print(f"  {k:<36}: {v:,}")

print("\n=== COVID-19 MORTALITY JOIN INFLATION AUDIT (NAIVE 1:N vs. DEDUPLICATED) ===")
for k, v in inflation_summary.items():
    if isinstance(v, float):
        print(f"  {k:<36}: {v:.2f}%")
    else:
        print(f"  {k:<36}: {v:,}")

print("\nTop-10 Named COVID-19 Lots (Naive Row Count vs. Deduplicated Unique Deaths):")
top_lots_df.round(2)

# +
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

# Panel A: Heavy-Tailed Cardinality Distribution (Why Naive 1:N & N:M Joins Explode)
vax_counts = cardinality_df.loc[cardinality_df["metric"] == "Vaccine Entries / Report", "count"]
sym_counts = cardinality_df.loc[cardinality_df["metric"] == "Unique MedDRA Terms / Report", "count"]

# Cap visual display at 15+ for clean readability while annotating true maxima
vax_bins = vax_counts.clip(upper=10).value_counts().sort_index()
sym_bins = sym_counts.clip(upper=15).value_counts().sort_index()

# Plot MedDRA term distribution (bars) and annotate multi-vax & max-tail risk
axes[0].bar(sym_bins.index, sym_bins.values / 1000.0, color="#4C72B0", alpha=0.88, width=0.75, label="Unique MedDRA Terms / Report")
axes[0].set_title("A. Multi-Symptom Cardinality Driving Join Fan-Out", fontweight="bold", loc="left", pad=10)
axes[0].set_xlabel("Unique MedDRA Preferred Terms per VAERS_ID (15 = 15+)")
axes[0].set_ylabel("Number of Reports (Thousands)")
axes[0].set_xticks(range(1, 16))
axes[0].set_xticklabels([str(i) if i < 15 else "15+" for i in range(1, 16)], fontsize=8.5)
axes[0].grid(axis="x", visible=False)

# Inset callout box with empirical cardinality extrema
callout_text = (
    f"Forensic Reconciliation & Cardinality Audit:\n"
    f"• Longitudinal follow-ups reconciled: {audit_report.followup_rows_reconciled:,} ({audit_report.patients_with_followups:,} IDs)\n"
    f"• Deaths recovered vs. keep='first': +{audit_report.deaths_recovered_vs_keep_first:,}\n"
    f"• Ages preserved vs. keep='last': +{audit_report.ages_preserved_vs_keep_last:,}\n"
    f"• Reports with >1 VAX entry: {audit_report.patients_with_multi_vax:,} (max {audit_report.max_vax_per_patient})\n"
    f"• Max MedDRA terms / report: {audit_report.max_meddra_pts_per_patient} | Dups pruned: {audit_report.meddra_duplicate_pt_rows_removed:,}"
)
axes[0].text(
    0.97,
    0.95,
    callout_text,
    transform=axes[0].transAxes,
    ha="right",
    va="top",
    fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.95),
)

# Panel B: Empirical Numerator Inflation on Top-10 Named COVID-19 Lots
plot_lots = top_lots_df.iloc[::-1].reset_index(drop=True)
y = range(len(plot_lots))
h = 0.37

axes[1].barh(
    [i + h / 2 for i in y],
    plot_lots["naive_row_count"],
    height=h,
    color="#DD8452",
    label="Naive 1:N Join Count (Inflated)",
)
axes[1].barh(
    [i - h / 2 for i in y],
    plot_lots["unique_death_count"],
    height=h,
    color="#55A868",
    label="Composite-Deduplicated Unique Deaths",
)

axes[1].set_title("B. Join Numerator Inflation: Top-10 Named COVID-19 Lots", fontweight="bold", loc="left", pad=10)
axes[1].set_yticks(list(y))
axes[1].set_yticklabels(plot_lots["VAX_LOT_CLEAN"], fontsize=9)
axes[1].set_xlabel("Mortality Report Count (Numerator Only — Unadjusted for Doses)")
axes[1].grid(axis="y", visible=False)
axes[1].set_xlim(0, plot_lots["naive_row_count"].max() * 1.24)
axes[1].legend(loc="lower right", frameon=True, fontsize=8.8)

for i, row in plot_lots.iterrows():
    if row["overcount_rows"] > 0:
        axes[1].text(
            row["naive_row_count"] + 2.5,
            i + h / 2,
            f"+{int(row['overcount_rows'])} (+{row['inflation_pct']:.1f}%)",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#B03A2E",
        )
    else:
        axes[1].text(
            row["naive_row_count"] + 2.5,
            i + h / 2,
            f"{int(row['naive_row_count'])}",
            va="center",
            fontsize=8,
            color="#555555",
        )

fig.suptitle(
    "Stage II Relational Audit: Multi-Table Cardinality & Join Numerator Inflation on US VAERS 2021",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
sns.despine(fig=fig)
plt.tight_layout()

fig2_path = FIG_DIR / "fig02_relational_pitfall_audit.png"
fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved publication figure -> {fig2_path.relative_to(REPO_ROOT)}")
# -

# ### Stage II Audit Findings & Epidemiological Guardrails
# * **Why Star-Schema Separation Beats a Denormalized "God Table":** Because a single `VAERS_ID` can carry dozens of MedDRA Preferred Terms alongside multiple vaccine rows, materializing a single 3-way joined table would multiply patient-level outcome flags (`DIED`, `HOSPITAL`, `L_THREAT`) by $N_{\text{vax}} \times N_{\text{symptoms}}$. Keeping `gold_patient_vax_exposure.parquet` and `gold_meddra_long.parquet` as separate, key-verified Parquet tables linked via `VAERS_ID` eliminates fan-out corruption by design.
# * **Why Lot-Level Raw Counts Still Cannot Rank Safety:** Even after removing 1:N join overcounting and pruning missing/`UNKNOWN` lot strings, Panel B intentionally labels the x-axis *"Numerator Only — Unadjusted for Doses"*. Without batch-level distribution denominators (number of doses shipped per lot), large manufacturing batches will naturally appear at the top of raw report tables (*Base-Rate Fallacy*). Stage III resolves this by moving to **Disproportionality Analysis (PRR, ROR, $\chi^2$, and Benjamini-Hochberg FDR)** across standardized vaccine-symptom pairs.
