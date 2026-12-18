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
axes[1].set_ylim(-1.7, len(plot_lots) - 0.3)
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

# ---
# ## Stage III: Vectorized FDA/WHO Disproportionality Signal Detection (PRR, ROR & BH-FDR)
#
# ### Biostatistical Motivation & Solving the Missing-Denominator Problem
# Because passive surveillance systems lack batch- or product-level exposure denominators, raw adverse event counts commit the *Base-Rate Fallacy*. Regulatory pharmacovigilance agencies (FDA/VAERS, WHO/VigiBase) instead rely on **Disproportionality Analysis**: for every MedDRA Preferred Term $j$, a $2 \times 2$ contingency table contrasts its reporting proportion inside a target cohort $T$ ($a_j / (a_j + b_j)$) against a mutually exclusive comparator cohort $C$ ($c_j / (c_j + d_j)$):
#
# $$\text{PRR}_j = \frac{a_j / (a_j + b_j)}{c_j / (c_j + d_j)}, \qquad \text{ROR}_j = \frac{a_j d_j}{b_j c_j}, \qquad \chi^2_{\text{Yates}, j} = \frac{N \left(\max(0, |a_j d_j - b_j c_j| - \tfrac{N}{2})\right)^2}{(a_j+b_j)(c_j+d_j)(a_j+c_j)(b_j+d_j)}$$
#
# ### Production Engineering & Epidemiological Guardrails
# 1. **Mitigating the 2021 COVID-19 Masking (Competition) Effect:** Because `COVID19` constitutes $>85\%$ of 2021 VAERS reports, contrasting `COVID19` solely against non-COVID background can mask within-class biological differences. We therefore execute **four mutually exclusive contrasts**: (i) **Viral-Vector (`JANSSEN`) vs. mRNA (`PFIZER-BIONTECH` + `MODERNA`)**, (ii) **`PFIZER-BIONTECH` vs. `MODERNA`**, (iii) **`COVID19` vs. `NON-COVID`**, and (iv) a **Biological Positive Control (`VARZOS` Shingles vs. Non-`VARZOS`)** to validate engine sensitivity outside COVID-19.
# 2. **Multiple-Testing Control (Benjamini-Hochberg FDR):** Testing thousands of MedDRA Preferred Terms simultaneously guarantees false positives under unadjusted $\alpha = 0.05$. A term is flagged as an enriched signal only when satisfying the composite regulatory gate: $a \ge 3$, $\text{PRR} \ge 2.0$, $\chi^2_{\text{Yates}} \ge 4.0$, $\text{ROR}_{95\%\text{ lower}} > 1.0$, and **$\text{BH-FDR } q < 0.01$**.
# 3. **Underflow-Safe `float64` Precision:** Extreme pharmacovigilance signals ($\chi^2 > 1400$) underflow standard `chi2.sf()` to `0.0`. `pv_engine.signals` computes all contingency products in `float64` and evaluates exact $-\log_{10}(p)$ directly in log-space via `scipy.stats.chi2.logsf()`.

# +
from dataclasses import asdict
import pandas as pd

from pv_engine.signals import (
    ADMIN_CODING_PTS,
    assign_vaccine_platform,
    build_exclusive_cohorts,
    run_disproportionality_scan,
)

# Load Star-Schema Gold Parquet Layer (sub-second cold read)
patient_gold = pd.read_parquet(PROCESSED_DIR / "gold_patient_reconciled.parquet", engine="pyarrow")
exposure_gold = pd.read_parquet(PROCESSED_DIR / "gold_patient_vax_exposure.parquet", engine="pyarrow")
meddra_gold = pd.read_parquet(PROCESSED_DIR / "gold_meddra_long.parquet", engine="pyarrow")

exposure_gold["vax_platform"] = assign_vaccine_platform(exposure_gold)
symptom_universe_ids = meddra_gold["VAERS_ID"].unique()

# Define 4 strategic epidemiological contrasts
janssen_ids = exposure_gold.loc[exposure_gold["vax_platform"] == "JANSSEN (Viral Vector)", "VAERS_ID"].unique()
mrna_ids = exposure_gold.loc[
    exposure_gold["vax_platform"].isin(["PFIZER-BIONTECH (mRNA)", "MODERNA (mRNA)"]), "VAERS_ID"
].unique()
pfizer_ids = exposure_gold.loc[exposure_gold["vax_platform"] == "PFIZER-BIONTECH (mRNA)", "VAERS_ID"].unique()
moderna_ids = exposure_gold.loc[exposure_gold["vax_platform"] == "MODERNA (mRNA)", "VAERS_ID"].unique()
covid_ids = exposure_gold.loc[exposure_gold["VAX_TYPE"] == "COVID19", "VAERS_ID"].unique()
non_covid_ids = exposure_gold.loc[exposure_gold["VAX_TYPE"] != "COVID19", "VAERS_ID"].unique()
varzos_ids = exposure_gold.loc[exposure_gold["VAX_TYPE"] == "VARZOS", "VAERS_ID"].unique()
non_varzos_ids = exposure_gold.loc[exposure_gold["VAX_TYPE"] != "VARZOS", "VAERS_ID"].unique()

contrast_specs = [
    ("Janssen vs. mRNA", "JANSSEN (Viral Vector)", "mRNA (Pfizer + Moderna)", janssen_ids, mrna_ids),
    ("Pfizer vs. Moderna", "PFIZER-BIONTECH (mRNA)", "MODERNA (mRNA)", pfizer_ids, moderna_ids),
    ("COVID-19 vs. Non-COVID", "COVID19", "NON-COVID Background", covid_ids, non_covid_ids),
    ("Positive Control: VARZOS", "VARZOS (Shingles)", "Non-VARZOS Background", varzos_ids, non_varzos_ids),
]

scan_results = {}
meta_rows = []

for name, t_lbl, c_lbl, t_raw, c_raw in contrast_specs:
    t_clean, c_clean, n_excl = build_exclusive_cohorts(t_raw, c_raw, universe_ids=symptom_universe_ids)
    res_df, meta = run_disproportionality_scan(
        meddra_gold,
        t_clean,
        c_clean,
        contrast_name=name,
        target_label=t_lbl,
        comparator_label=c_lbl,
        excluded_overlap=n_excl,
    )
    scan_results[name] = res_df
    meta_rows.append(asdict(meta))

contrast_summary_df = pd.DataFrame(meta_rows)
print("=== STAGE III: MULTI-CONTRAST DISPROPORTIONALITY ENGINE SUMMARY ===")
display(contrast_summary_df)

# Inspect top clinically informative target-enriched signals (a >= 30) across primary contrasts
for cname in ["Janssen vs. mRNA", "Pfizer vs. Moderna", "Positive Control: VARZOS"]:
    df_c = scan_results[cname]
    clin = df_c.loc[
        df_c["is_target_signal"]
        & (df_c["a_target"] >= 30)
        & (~df_c["meddra_pt"].isin(ADMIN_CODING_PTS))
    ].head(8)
    print(f"\nTop Clinically Enriched Signals — {cname} (a >= 30, PRR >= 2, FDR q < 0.01):")
    display(
        clin[["meddra_pt", "a_target", "c_comp", "prr", "ror", "ror_ci_low", "ror_ci_high", "neg_log10_p", "fdr_q"]].round(3)
    )

# +
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def _place_non_overlapping_labels(ax, df_pts, x_col, y_col, side, y_cap):
    """Deterministically stagger volcano text annotations inside axis bounds with zero overlap."""
    if df_pts.empty:
        return
    df_sorted = df_pts.sort_values(y_col, ascending=False).reset_index(drop=True)
    y_min_gap = y_cap * 0.095
    placed_y = []
    for _, row in df_sorted.iterrows():
        x_val = float(row[x_col])
        y_val = float(row[y_col])
        y_text = y_val
        for py in placed_y:
            if abs(y_text - py) < y_min_gap:
                y_text = py - y_min_gap
        y_text = max(y_cap * 0.08, min(y_cap * 0.98, y_text))
        placed_y.append(y_text)

        # Keep text cleanly inside [-5.9, +5.9] by pointing inward near outer borders
        if side == "right":
            if x_val > 2.8:
                x_offset, ha = x_val - 0.35, "right"
            else:
                x_offset, ha = x_val + 0.35, "left"
        else:
            if x_val < -2.8:
                x_offset, ha = x_val + 0.35, "left"
            else:
                x_offset, ha = x_val - 0.35, "right"

        ax.annotate(
            row["meddra_pt"],
            xy=(x_val, y_val),
            xytext=(x_offset, y_text),
            ha=ha,
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color="#222222",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.65, alpha=0.8),
        )

def _plot_volcano_panel(ax, df, title, right_label, left_label, y_cap=250.0, min_label_count=50):
    plot_df = df.copy()
    plot_df["y_plot"] = np.minimum(plot_df["neg_log10_p"], y_cap)
    plot_df["x_plot"] = np.clip(plot_df["log2_ror"], -5.5, 5.5)

    # Categorize points
    right_sig = plot_df["is_target_signal"]
    left_sig = plot_df["is_comparator_signal"]
    bg = ~(right_sig | left_sig)

    ax.scatter(
        plot_df.loc[bg, "x_plot"],
        plot_df.loc[bg, "y_plot"],
        s=10,
        alpha=0.25,
        color="#9E9E9E",
        edgecolors="none",
        label="Below Signal Threshold",
    )
    ax.scatter(
        plot_df.loc[left_sig, "x_plot"],
        plot_df.loc[left_sig, "y_plot"],
        s=20,
        alpha=0.78,
        color="#3274A1",
        edgecolors="none",
        label=left_label,
    )
    ax.scatter(
        plot_df.loc[right_sig, "x_plot"],
        plot_df.loc[right_sig, "y_plot"],
        s=22,
        alpha=0.82,
        color="#C44E52",
        edgecolors="none",
        label=right_label,
    )

    # Reference thresholds: log2(ROR)=±1 (2x enrichment) and FDR/Chi2 significance floor
    ax.axvline(1.0, color="#666666", linestyle="--", lw=0.9, alpha=0.75)
    ax.axvline(-1.0, color="#666666", linestyle="--", lw=0.9, alpha=0.75)
    ax.axhline(2.0, color="#666666", linestyle=":", lw=0.9, alpha=0.75)

    # Select top clinically informative PTs for crisp labeling
    clin_mask = ~plot_df["meddra_pt"].isin(ADMIN_CODING_PTS)
    top_right = (
        plot_df.loc[right_sig & clin_mask & (plot_df["a_target"] >= min_label_count)]
        .sort_values(["neg_log10_p", "log2_ror"], ascending=False)
        .head(6)
    )
    top_left = (
        plot_df.loc[left_sig & clin_mask & (plot_df["c_comp"] >= min_label_count)]
        .sort_values(["neg_log10_p", "log2_ror"], ascending=[False, True])
        .head(6)
    )

    _place_non_overlapping_labels(ax, top_right, "x_plot", "y_plot", "right", y_cap)
    _place_non_overlapping_labels(ax, top_left, "x_plot", "y_plot", "left", y_cap)

    ax.set_title(title, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel(r"$\log_2(\mathrm{ROR})$  [Comparator-Enriched $\longleftarrow$ 0 $\longrightarrow$ Target-Enriched]")
    ax.set_ylabel(r"Exact $-\log_{10}(p_{\mathrm{Yates}})$  (capped at " + f"{int(y_cap)})")
    ax.set_xlim(-6.2, 6.2)
    ax.set_ylim(-5, y_cap * 1.08)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True, fontsize=8.3)


sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), dpi=300)

_plot_volcano_panel(
    axes[0],
    scan_results["Janssen vs. mRNA"],
    "A. Viral-Vector (Janssen) vs. mRNA (Pfizer + Moderna)",
    right_label="Janssen-Enriched Signal",
    left_label="mRNA-Enriched Signal",
    y_cap=250.0,
    min_label_count=60,
)
_plot_volcano_panel(
    axes[1],
    scan_results["Pfizer vs. Moderna"],
    "B. Within-mRNA Contrast: Pfizer-BioNTech vs. Moderna",
    right_label="Pfizer-Enriched Signal",
    left_label="Moderna-Enriched Signal",
    y_cap=250.0,
    min_label_count=150,
)

fig.suptitle(
    "Stage III Pharmacovigilance Volcano Scan: FDR-Controlled Disproportionality (PRR >= 2, Chi2 >= 4, BH-FDR q < 0.01)",
    fontsize=12.8,
    fontweight="bold",
    y=1.01,
)
sns.despine(fig=fig)
plt.tight_layout()

fig3_path = FIG_DIR / "fig03_disproportionality_volcano.png"
fig.savefig(fig3_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved publication figure -> {fig3_path.relative_to(REPO_ROOT)}")
# -

# ---
# ## Stage IV: Epidemiological Confounder Auditing (Simpson's Paradox) & Temporal Onset Latency
#
# ### Why Statistical Signals Demand Epidemiological Decomposition
# Disproportionality signals in Stage III can arise from genuine biological mechanisms *or* from **demographic confounding**. During the 2021 US COVID-19 rollout:
# 1. **Geriatric Prioritization & Baseline Mortality:** Adults aged `65–79` and `80+` were prioritized first and carry dramatically higher background all-cause mortality rates independent of vaccination.
# 2. **Pediatric Eligibility Asymmetry:** `PFIZER-BIONTECH` was the sole COVID-19 vaccine authorized for adolescents (`12–17`) and children (`5–11`) in 2021, whereas `MODERNA` and `JANSSEN` were restricted to adults (`18+`). Comparing crude reporting proportions across platforms without stratifying by age invites **Simpson's Paradox**.
#
# In `pv_engine.signals`, we therefore perform two complementary clinical audits:
# * **Age-Stratified Outcome Decomposition:** Computes binomial **Wilson Score 95% Confidence Intervals** for mortality (`DIED`) and hospitalization (`HOSPITAL`) reporting proportions across 6 age strata (`0–17` to `80+`), paired with **Mantel-Haenszel Age-Adjusted Odds Ratios** (Robins-Breslow-Greenland variance) to quantify exact confounding shifts against crude ORs.
# * **Biological Onset Latency Profiling (`NUMDAYS`):** Evaluates whether canonical adverse event archetypes separate temporally along known immunological timelines—from immediate IgE/mast-cell degranulation (`Anaphylactic reaction`) and acute innate reactogenicity (`Pyrexia`), through subacute inflammation (`Myocarditis`), delayed T-cell hypersensitivity (`Injection site erythema`), and thromboembolic/autoimmune windows (`Pulmonary embolism`, `Guillain-Barre syndrome`)—tested non-parametrically via the **Kruskal-Wallis $H$-test**.

# +
from dataclasses import asdict
import pandas as pd

from pv_engine.signals import (
    run_age_stratified_confounder_audit,
    run_temporal_onset_latency_audit,
)

# 1. Age-Stratified Mortality/Hospitalization & Mantel-Haenszel Confounder Audit
age_strat_df, mh_results, age_audit_counts = run_age_stratified_confounder_audit(exposure_gold)

print("=== STAGE IV-A: AGE-STRATIFIED CONFOUNDER AUDIT COHORT ===")
for k, v in age_audit_counts.items():
    print(f"  {k:<40}: {v:,}")

mh_df = pd.DataFrame([asdict(r) for r in mh_results])
print("\nCrude OR vs. Mantel-Haenszel Age-Adjusted OR (Testing Demographic Confounding):")
display(
    mh_df[
        ["comparison", "crude_or", "crude_ci_low", "crude_ci_high", "mh_adjusted_or", "mh_ci_low", "mh_ci_high", "pct_change_or"]
    ].round(3)
)

# Pivot table of age-stratified mortality reporting % across platforms
print("\nAge-Stratified Reported Mortality Proportion (%) by Platform:")
display(
    age_strat_df.pivot(index="age_stratum", columns="vax_platform", values="death_pct").round(2)
)

# 2. Temporal Onset Latency Dynamics (NUMDAYS) across 6 Biological Archetypes
latency_summary_df, latency_windowed_df, kw_meta = run_temporal_onset_latency_audit(
    patient_gold, exposure_gold, meddra_gold, max_window_days=42.0
)

print("\n=== STAGE IV-B: BIOLOGICAL ONSET LATENCY AUDIT (COVID-19, PLAUSIBLE NUMDAYS) ===")
print(f"  Valid-onset COVID-19 reports : {kw_meta['n_covid_valid_onset_patients']:,}")
print(f"  Kruskal-Wallis H-statistic   : {kw_meta['kruskal_wallis_H']:,.2f}")
print(f"  Exact -log10(p)              : {kw_meta['kruskal_wallis_neg_log10_p']:,.1f}")
display(latency_summary_df.round(2))

# +
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.10)
fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300)

# Panel A: Age-Stratified Reported Mortality Proportion (Wilson 95% CI)
platforms_to_plot = [
    ("PFIZER-BIONTECH (mRNA)", "#3274A1", "o"),
    ("MODERNA (mRNA)", "#E1812C", "s"),
    ("JANSSEN (Viral Vector)", "#C44E52", "^"),
    ("NON-COVID VACCINES", "#3B923B", "D"),
]

strata_order = ["0-17", "18-29", "30-49", "50-64", "65-79", "80+"]
x_pos = {s: i for i, s in enumerate(strata_order)}

for plat, color, marker in platforms_to_plot:
    sub = age_strat_df.loc[
        (age_strat_df["vax_platform"] == plat) & (age_strat_df["n_reports"] >= 50)
    ].copy()
    sub["x"] = sub["age_stratum"].astype(str).map(x_pos)
    sub = sub.sort_values("x")
    y_val = sub["death_pct"].to_numpy()
    y_err_low = y_val - sub["death_ci_low_pct"].to_numpy()
    y_err_high = sub["death_ci_high_pct"].to_numpy() - y_val
    axes[0].errorbar(
        sub["x"],
        y_val,
        yerr=[y_err_low, y_err_high],
        label=plat,
        color=color,
        marker=marker,
        linewidth=2.0,
        markersize=6,
        capsize=3.5,
    )

axes[0].set_title("A. Age-Stratified Reported Mortality Share (Wilson 95% CI)", fontweight="bold", loc="left", pad=10)
axes[0].set_xticks(range(len(strata_order)))
axes[0].set_xticklabels(strata_order)
axes[0].set_xlabel("Patient Age Stratum (Years; Plausible Ages Only)")
axes[0].set_ylabel("Reports Marked DIED (%) — Passive Surveillance")
axes[0].grid(axis="x", visible=False)
axes[0].legend(loc="upper left", frameon=True, fontsize=8.3)

# Mantel-Haenszel callout box
mh_pf_mo = mh_results[0]
mh_pf_nc = mh_results[2]
mh_callout = (
    f"Mantel-Haenszel Age-Confounding Audit (DIED):\n"
    f"• Pfizer vs. Moderna:\n"
    f"   Crude OR = {mh_pf_mo.crude_or:.2f} -> Age-Adj OR_MH = {mh_pf_mo.mh_adjusted_or:.2f} ({mh_pf_mo.pct_change_or:+.1f}%)\n"
    f"• Pfizer vs. Non-COVID:\n"
    f"   Crude OR = {mh_pf_nc.crude_or:.2f} -> Age-Adj OR_MH = {mh_pf_nc.mh_adjusted_or:.2f} ({mh_pf_nc.pct_change_or:+.1f}%)"
)
axes[0].text(
    0.03,
    0.58,
    mh_callout,
    transform=axes[0].transAxes,
    ha="left",
    va="top",
    fontsize=7.9,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.95),
)

# Panel B: Biological Onset Latency Profiles (0-42 days; IQR & Median Point-Range + Strip/Box)
order_pts = latency_summary_df.sort_values("median_days", ascending=True)["meddra_pt"].tolist()
palette_b = sns.color_palette("viridis", n_colors=len(order_pts))

sns.boxplot(
    data=latency_windowed_df,
    y="meddra_pt",
    x="NUMDAYS",
    order=order_pts,
    hue="meddra_pt",
    palette=palette_b,
    legend=False,
    showfliers=False,
    width=0.58,
    linewidth=1.2,
    ax=axes[1],
)

axes[1].set_title("B. Vaccination-to-Onset Latency by Biological Archetype", fontweight="bold", loc="left", pad=10)
axes[1].set_xlabel("Onset Latency After Vaccination (NUMDAYS; 0-42 Day Acute Window)")
axes[1].set_ylabel("")
axes[1].set_xlim(-1, 58)
axes[1].grid(axis="y", visible=False)

# Annotate sample size & full-distribution median on the right of each box
lat_lookup = latency_summary_df.set_index("meddra_pt")
for idx, pt in enumerate(order_pts):
    row = lat_lookup.loc[pt]
    axes[1].text(
        57.0,
        idx,
        f"med={row['median_days']:.0f}d (n={int(row['n_reports']):,})",
        ha="right",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.82),
    )

axes[1].text(
    0.76,
    0.96,
    f"Kruskal-Wallis H = {kw_meta['kruskal_wallis_H']:,.1f}\nExact -log10(p) = {kw_meta['kruskal_wallis_neg_log10_p']:,.1f}",
    transform=axes[1].transAxes,
    ha="right",
    va="top",
    fontsize=8.2,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.95),
)

fig.suptitle(
    "Stage IV Epidemiological Audit: Demographic Confounding & Immunological Onset Dynamics (US VAERS 2021)",
    fontsize=12.8,
    fontweight="bold",
    y=1.01,
)
sns.despine(fig=fig)
plt.tight_layout()

fig4_path = FIG_DIR / "fig04_confounder_temporal_audit.png"
fig.savefig(fig4_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved publication figure -> {fig4_path.relative_to(REPO_ROOT)}")
# -

# ### Stage III & IV Scientific Conclusions & Epistemic Guardrails
# * **Concordance with Known Clinical Biology:** Without access to external denominators, the vectorized FDR-controlled disproportionality engine independently recovers established post-marketing pharmacovigilance phenotypes across vaccine platforms—separating viral-vector thromboembolic/neurological signals (`JANSSEN` vs. mRNA) from mRNA delayed local hypersensitivity (`MODERNA` "COVID arm") and subacute cardiac/adolescent reporting patterns (`PFIZER-BIONTECH`), while validating cross-class sensitivity on the `VARZOS` (Shingles) positive control.
# * **Demographic Confounding Matters:** Crude mortality proportions vary sharply across age strata (rising monotonically in `65–79` and `80+` cohorts where background mortality is highest). Comparing crude ORs against Mantel-Haenszel age-adjusted $\text{OR}_{\text{MH}}$ quantifies exactly how age structure shifts apparent platform differences—demonstrating why unstratified pharmacovigilance comparisons are scientifically invalid.
# * **Temporal Separation Validates Biological Plausibility:** Vaccination-to-onset latency (`NUMDAYS`) exhibits massive, statistically robust separation across immunological mechanisms (Kruskal-Wallis $p \ll 10^{-100}$), progressing sequentially from immediate mast-cell/innate reactions (`0–1` days) to subacute myocarditis, delayed T-cell cutaneous reactions, and later thromboembolic/autoimmune syndromes.
# * **Strict Passive Surveillance Boundary:** Disproportionality metrics (**PRR**, **ROR**, **FDR**) and temporal onset profiles are **hypothesis-generating signal detectors**, *not* causal incidence estimators. Passive reports suffer from stimulated reporting, underreporting of mild events, lack of unvaccinated control cohorts, and missing exposure denominators. Every statistical signal surfaced here requires formal validation in active electronic health record (EHR) surveillance systems (e.g., CDC Vaccine Safety Datalink or FDA BEST).

