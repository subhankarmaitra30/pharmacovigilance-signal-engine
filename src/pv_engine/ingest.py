"""Memory-bounded columnar ETL and cryptographic provenance verification for US VAERS.

Transforms legacy ISO-8859-1 compressed CSV tables (DATA, VAX, SYMPTOMS) into a
Zstd-compressed Apache Parquet lakehouse using Hot-Cold vertical partitioning,
PyArrow-backed string storage, strict numeric downcasting, and dictionary encoding.
"""

from __future__ import annotations

import gc
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

NARRATIVE_COLS: tuple[str, ...] = (
    "SYMPTOM_TEXT",
    "LAB_DATA",
    "OTHER_MEDS",
    "CUR_ILL",
    "HISTORY",
    "PRIOR_VAX",
    "ALLERGIES",
)

FLAG_COLS: tuple[str, ...] = (
    "DIED",
    "L_THREAT",
    "ER_VISIT",
    "HOSPITAL",
    "X_STAY",
    "DISABLE",
    "BIRTH_DEFECT",
    "OFC_VISIT",
    "ER_ED_VISIT",
)

DATE_COLS: tuple[str, ...] = (
    "RECVDATE",
    "RPT_DATE",
    "DATEDIED",
    "VAX_DATE",
    "ONSET_DATE",
    "TODAYS_DATE",
)

FLOAT32_COLS: tuple[str, ...] = (
    "AGE_YRS",
    "CAGE_YR",
    "CAGE_MO",
    "HOSPDAYS",
    "NUMDAYS",
)

DATA_CAT_COLS: tuple[str, ...] = (
    "STATE",
    "SEX",
    "RECOVD",
    "V_ADMINBY",
    "V_FUNDBY",
    "SPLTTYPE",
)

VAX_CAT_COLS: tuple[str, ...] = (
    "VAX_TYPE",
    "VAX_MANU",
    "VAX_LOT",
    "VAX_DOSE_SERIES",
    "VAX_ROUTE",
    "VAX_SITE",
    "VAX_NAME",
)


@dataclass(frozen=True)
class TableBenchmark:
    """Quantitative memory, disk, and latency profile for a single VAERS table."""

    table: str
    rows: int
    naive_ram_mb: float
    optimized_ram_mb: float
    ram_reduction_pct: float
    raw_disk_mb: float
    parquet_disk_mb: float
    naive_load_sec: float
    parquet_load_sec: float


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(raw_dir: Path) -> dict[str, bool]:
    """Verify SHA-256 integrity of raw VAERS archives against SHA256SUMS.txt."""
    manifest = raw_dir / "SHA256SUMS.txt"
    if not manifest.exists():
        raise FileNotFoundError(f"Provenance manifest missing: {manifest}")

    results: dict[str, bool] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, filename = line.split(maxsplit=1)
        filename = filename.lstrip("*")
        target = raw_dir / filename
        if not target.exists():
            raise FileNotFoundError(f"Expected raw archive missing: {target}")
        actual_hash = _sha256_file(target)
        if actual_hash != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {filename}: {actual_hash} != {expected_hash}")
        results[filename] = True
    return results


def deep_ram_mb(df: pd.DataFrame) -> float:
    """Return true deep heap footprint of a DataFrame in MiB."""
    return float(df.memory_usage(deep=True).sum()) / (1024 ** 2)


def _normalize_text_series(s: pd.Series) -> pd.Series:
    """Strip whitespace and uppercase PyArrow strings while preserving missing values."""
    cleaned = s.astype("string[pyarrow]").str.strip().str.upper()
    return cleaned.mask(cleaned == "", pd.NA)


def _read_vaers_csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, encoding="iso-8859-1", low_memory=False, **kwargs)


def optimize_vaers_data(raw_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest VAERSDATA with strict typing and Hot-Cold vertical partitioning."""
    raw = _read_vaers_csv(raw_path, dtype=str)

    # Cold store: unstructured clinical narratives (out of analytical RAM)
    present_narr = [c for c in NARRATIVE_COLS if c in raw.columns]
    narratives = raw[["VAERS_ID", *present_narr]].copy()
    narratives["VAERS_ID"] = pd.to_numeric(narratives["VAERS_ID"], errors="raise").astype("int32")
    for col in present_narr:
        narratives[col] = narratives[col].astype("string[pyarrow]")

    # Hot analytical core: structured clinical, demographic, and temporal features
    core = raw.drop(columns=present_narr).copy()
    core["VAERS_ID"] = pd.to_numeric(core["VAERS_ID"], errors="raise").astype("int32")

    if "FORM_VERS" in core.columns:
        core["FORM_VERS"] = pd.to_numeric(core["FORM_VERS"], errors="coerce").astype("UInt8")

    for col in FLOAT32_COLS:
        if col in core.columns:
            core[col] = pd.to_numeric(core[col], errors="coerce").astype("float32")

    for col in DATE_COLS:
        if col in core.columns:
            core[col] = pd.to_datetime(core[col], format="%m/%d/%Y", errors="coerce")

    for col in FLAG_COLS:
        if col in core.columns:
            core[col] = (_normalize_text_series(core[col]) == "Y").fillna(False).astype("bool")

    for col in DATA_CAT_COLS:
        if col in core.columns:
            core[col] = _normalize_text_series(core[col]).astype("category")

    return core, narratives


def optimize_vaers_vax(raw_path: Path) -> pd.DataFrame:
    """Ingest VAERSVAX with case-normalized dictionary-encoded categorical columns."""
    df = _read_vaers_csv(raw_path, dtype=str)
    df["VAERS_ID"] = pd.to_numeric(df["VAERS_ID"], errors="raise").astype("int32")
    for col in VAX_CAT_COLS:
        if col in df.columns:
            df[col] = _normalize_text_series(df[col]).astype("category")
    return df


def optimize_vaers_symptoms(raw_path: Path) -> pd.DataFrame:
    """Ingest VAERSSYMPTOMS with MedDRA term normalization and compact categoricals."""
    df = _read_vaers_csv(raw_path, dtype=str)
    df["VAERS_ID"] = pd.to_numeric(df["VAERS_ID"], errors="raise").astype("int32")
    for i in range(1, 6):
        sym_col = f"SYMPTOM{i}"
        ver_col = f"SYMPTOMVERSION{i}"
        if sym_col in df.columns:
            cleaned = df[sym_col].astype("string[pyarrow]").str.strip()
            df[sym_col] = cleaned.mask(cleaned == "", pd.NA).astype("category")
        if ver_col in df.columns:
            df[ver_col] = pd.to_numeric(df[ver_col], errors="coerce").astype("float32")
    return df


def build_lakehouse_and_benchmark(
    raw_dir: Path,
    processed_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute full VAERS ETL, persist Zstd Parquet lakehouse, and return benchmarks.

    Returns
    -------
    summary_df : pd.DataFrame
        Per-table Naive vs. Optimized RAM, disk, and read-latency metrics.
    col_profile_df : pd.DataFrame
        Column-level naive deep RAM breakdown for 2021VAERSDATA.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    verify_checksums(raw_dir)

    benchmarks: list[TableBenchmark] = []

    # 1. VAERSDATA (plus column-level forensic memory audit)
    data_raw = raw_dir / "2021VAERSDATA.csv.gz"
    t0 = time.perf_counter()
    df_naive = _read_vaers_csv(data_raw)
    t_naive = time.perf_counter() - t0
    naive_mb = deep_ram_mb(df_naive)
    n_rows = len(df_naive)

    col_profile_df = (
        pd.DataFrame(
            {
                "column": df_naive.columns,
                "naive_dtype": [str(dt) for dt in df_naive.dtypes],
                "naive_mb": [
                    df_naive[c].memory_usage(index=False, deep=True) / (1024 ** 2)
                    for c in df_naive.columns
                ],
                "is_narrative": [c in NARRATIVE_COLS for c in df_naive.columns],
            }
        )
        .sort_values("naive_mb", ascending=False)
        .reset_index(drop=True)
    )
    del df_naive
    gc.collect()

    core_df, narr_df = optimize_vaers_data(data_raw)
    core_pq = processed_dir / "vaers_data_core.parquet"
    narr_pq = processed_dir / "vaers_data_narratives.parquet"
    core_df.to_parquet(core_pq, engine="pyarrow", compression="zstd", index=False)
    narr_df.to_parquet(narr_pq, engine="pyarrow", compression="zstd", index=False)
    del core_df, narr_df
    gc.collect()

    t0 = time.perf_counter()
    core_reloaded = pd.read_parquet(core_pq, engine="pyarrow")
    t_pq = time.perf_counter() - t0
    opt_mb = deep_ram_mb(core_reloaded)
    del core_reloaded
    gc.collect()

    benchmarks.append(
        TableBenchmark(
            table="VAERSDATA (Hot Core)",
            rows=n_rows,
            naive_ram_mb=naive_mb,
            optimized_ram_mb=opt_mb,
            ram_reduction_pct=(1.0 - opt_mb / naive_mb) * 100.0,
            raw_disk_mb=data_raw.stat().st_size / (1024 ** 2),
            parquet_disk_mb=(core_pq.stat().st_size + narr_pq.stat().st_size) / (1024 ** 2),
            naive_load_sec=t_naive,
            parquet_load_sec=t_pq,
        )
    )

    # 2. VAERSVAX & 3. VAERSSYMPTOMS
    table_specs = [
        ("VAERSVAX", raw_dir / "2021VAERSVAX.csv.gz", processed_dir / "vaers_vax.parquet", optimize_vaers_vax),
        ("VAERSSYMPTOMS", raw_dir / "2021VAERSSYMPTOMS.csv.gz", processed_dir / "vaers_symptoms.parquet", optimize_vaers_symptoms),
    ]
    for label, raw_path, pq_path, optimizer in table_specs:
        t0 = time.perf_counter()
        df_n = _read_vaers_csv(raw_path)
        t_n = time.perf_counter() - t0
        n_mb = deep_ram_mb(df_n)
        rows = len(df_n)
        del df_n
        gc.collect()

        df_opt = optimizer(raw_path)
        df_opt.to_parquet(pq_path, engine="pyarrow", compression="zstd", index=False)
        del df_opt
        gc.collect()

        t0 = time.perf_counter()
        df_re = pd.read_parquet(pq_path, engine="pyarrow")
        t_p = time.perf_counter() - t0
        o_mb = deep_ram_mb(df_re)
        del df_re
        gc.collect()

        benchmarks.append(
            TableBenchmark(
                table=label,
                rows=rows,
                naive_ram_mb=n_mb,
                optimized_ram_mb=o_mb,
                ram_reduction_pct=(1.0 - o_mb / n_mb) * 100.0,
                raw_disk_mb=raw_path.stat().st_size / (1024 ** 2),
                parquet_disk_mb=pq_path.stat().st_size / (1024 ** 2),
                naive_load_sec=t_n,
                parquet_load_sec=t_p,
            )
        )

    summary_df = pd.DataFrame([b.__dict__ for b in benchmarks])
    return summary_df, col_profile_df
