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
# * **Eliminating Object-Header Bloat:** Converting repetitive clinical strings (`STATE`, `SEX`, `VAX_TYPE`, `VAX_LOT`, `SYMPTOM1..5`) into Arrow-serialized dictionary-encoded categoricals and explicit 1-byte booleans collapses multi-table heap memory by **>90%**, comfortably enabling complex multi-table statistical joins and bootstrap analyses within a 16 GB RAM workstation envelope.
# * **Why Explicit `bool` Over Pandas `SparseDtype` for Serialization:** While `SparseDtype` reduces in-memory footprints for rare flags like `BIRTH_DEFECT` (>99.9% false), PyArrow does not natively serialize Pandas sparse arrays to Parquet. Storing explicit 1-byte `bool` columns leverages Apache Parquet's native Run-Length Encoding (RLE) and Zstd compression on disk while maintaining zero-overhead vectorized NumPy/Arrow interoperability in RAM.
# * **Zero Data Loss via Vertical Partitioning:** Rather than permanently dropping `SYMPTOM_TEXT` and medical histories, isolating them into `vaers_data_narratives.parquet` decouples epidemiological analytics from unstructured NLP workloads—mirroring production clinical data warehouse design.
