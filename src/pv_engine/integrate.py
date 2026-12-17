"""Fail-fast multi-table relational integration, longitudinal reconciliation, and MedDRA normalization.

Reconciles longitudinal VAERSDATA follow-up versions (tracked via RECVDATE/TODAYS_DATE and CDC's
ORDER column) using cumulative logical OR on clinical severity flags and chronological last-non-null
coalescing on demographic/temporal fields. Enforces strict primary-key contracts prior to
Star-Schema Gold materialization and quantifies naive join failure modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CUMULATIVE_FLAG_COLS: tuple[str, ...] = (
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


@dataclass(frozen=True)
class RelationalAuditReport:
    """Quantitative audit of longitudinal reconciliation, referential integrity, and plausibility."""

    data_rows_raw: int
    data_rows_reconciled: int
    followup_rows_reconciled: int
    patients_with_followups: int
    non_monotonic_order_ids: int
    deaths_recovered_vs_keep_first: int
    deaths_recovered_vs_keep_last: int
    ages_preserved_vs_keep_last: int
    vax_rows: int
    symptoms_rows: int
    unique_ids_data: int
    unique_ids_vax: int
    unique_ids_symptoms: int
    ids_in_all_three: int
    orphan_ids_vax_only: int
    orphan_ids_symptoms_only: int
    patients_with_multi_vax: int
    max_vax_per_patient: int
    meddra_long_raw_rows: int
    meddra_long_dedup_rows: int
    meddra_duplicate_pt_rows_removed: int
    unique_meddra_pts: int
    max_meddra_pts_per_patient: int
    implausible_age_rows: int
    negative_onset_days_rows: int
    extreme_onset_days_rows: int


def _assert_key_contract(df: pd.DataFrame, key: str, table_name: str, *, require_unique: bool) -> None:
    """Fail-fast gate preventing NaN==NaN Cartesian explosions and unexpected duplicates."""
    if key not in df.columns:
        raise KeyError(f"[{table_name}] Missing required join key: {key}")
    n_null = int(df[key].isna().sum())
    if n_null > 0:
        raise ValueError(f"[{table_name}] Join key '{key}' contains {n_null} null values.")
    if require_unique and not df[key].is_unique:
        n_dup = int(df[key].duplicated().sum())
        raise ValueError(f"[{table_name}] Primary key '{key}' violated uniqueness ({n_dup} duplicates).")


def reconcile_longitudinal_vaers_data(
    data_core: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Reconcile multi-version longitudinal VAERSDATA reports into 1 canonical row per VAERS_ID.

    Resolution policy for multi-version reports:
      1. Sort deterministically by (VAERS_ID, RECVDATE, TODAYS_DATE, numeric ORDER) ascending so
         true calendar chronology governs updates even when CDC ORDER is non-monotonic.
      2. Demographic & temporal fields: chronological last non-null coalescing (retains latest
         amended values while preventing partial follow-up NaNs from erasing baseline fields).
      3. Clinical outcome flags (DIED, HOSPITAL, L_THREAT, etc.): monotonic cumulative logical OR
         across all report versions so severe outcomes reported in any version are never lost.
    """
    _assert_key_contract(data_core, "VAERS_ID", "VAERSDATA_CORE_RAW", require_unique=False)

    df = data_core.copy()
    if "ORDER" in df.columns:
        df["ORDER"] = pd.to_numeric(df["ORDER"], errors="coerce").astype("UInt8")

    dup_mask = df["VAERS_ID"].duplicated(keep=False)
    if not dup_mask.any():
        df["report_versions"] = np.uint8(1)
        df["has_followup"] = False
        _assert_key_contract(df, "VAERS_ID", "VAERSDATA_RECONCILED", require_unique=True)
        return df, {
            "followup_rows_reconciled": 0,
            "patients_with_followups": 0,
            "non_monotonic_order_ids": 0,
            "deaths_recovered_vs_keep_first": 0,
            "deaths_recovered_vs_keep_last": 0,
            "ages_preserved_vs_keep_last": 0,
        }

    singles = df.loc[~dup_mask].copy()
    singles["report_versions"] = np.uint8(1)
    singles["has_followup"] = False

    dups = df.loc[dup_mask].copy()

    # Quantify IDs where numeric ORDER disagrees with chronological RECVDATE ordering
    non_monotonic_order_ids = 0
    if "ORDER" in dups.columns and "RECVDATE" in dups.columns:
        by_order = dups.sort_values(["VAERS_ID", "ORDER"], ascending=True, na_position="first", kind="mergesort")
        date_diffs = by_order.groupby("VAERS_ID", sort=False)["RECVDATE"].diff()
        non_monotonic_order_ids = int(by_order.loc[date_diffs < pd.Timedelta(0), "VAERS_ID"].nunique())

    # Chronological primary sort: calendar dates first, numeric ORDER as deterministic tie-breaker
    sort_cols = ["VAERS_ID"]
    for c in ("RECVDATE", "TODAYS_DATE", "ORDER"):
        if c in dups.columns:
            sort_cols.append(c)
    dups = dups.sort_values(sort_cols, ascending=True, na_position="first", kind="mergesort")

    # Forensic baseline comparison: naive keep='first' vs. naive keep='last'
    first_snap = dups.drop_duplicates(subset=["VAERS_ID"], keep="first")
    last_snap = dups.drop_duplicates(subset=["VAERS_ID"], keep="last")

    non_key_cols = [c for c in df.columns if c != "VAERS_ID"]
    grouped = dups.groupby("VAERS_ID", sort=False)

    # Coalesce latest non-null values chronologically across follow-up versions
    reconciled_dups = grouped[non_key_cols].last()

    # Apply monotonic cumulative logical OR to clinical severity flags
    present_flags = [c for c in CUMULATIVE_FLAG_COLS if c in non_key_cols]
    if present_flags:
        reconciled_dups[present_flags] = grouped[present_flags].any()

    reconciled_dups["report_versions"] = grouped.size().astype("uint8")
    reconciled_dups["has_followup"] = True
    reconciled_dups = reconciled_dups.reset_index()

    # Enforce strict dtype alignment with singles before concatenation
    reconciled_dups["VAERS_ID"] = reconciled_dups["VAERS_ID"].astype(singles["VAERS_ID"].dtype)
    for col in non_key_cols:
        if reconciled_dups[col].dtype != singles[col].dtype:
            reconciled_dups[col] = reconciled_dups[col].astype(singles[col].dtype)

    stats = {
        "followup_rows_reconciled": int(len(dups) - len(reconciled_dups)),
        "patients_with_followups": int(len(reconciled_dups)),
        "non_monotonic_order_ids": non_monotonic_order_ids,
        "deaths_recovered_vs_keep_first": int(reconciled_dups["DIED"].sum() - first_snap["DIED"].sum()),
        "deaths_recovered_vs_keep_last": int(reconciled_dups["DIED"].sum() - last_snap["DIED"].sum()),
        "ages_preserved_vs_keep_last": int(last_snap["AGE_YRS"].isna().sum() - reconciled_dups["AGE_YRS"].isna().sum()),
    }

    reconciled = pd.concat([singles, reconciled_dups[singles.columns]], ignore_index=True)
    reconciled = reconciled.sort_values("VAERS_ID", kind="mergesort").reset_index(drop=True)

    # Post-reconciliation fail-fast primary-key gate
    _assert_key_contract(reconciled, "VAERS_ID", "VAERSDATA_RECONCILED", require_unique=True)
    return reconciled, stats


def normalize_meddra_long(symptoms_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Unpivot wide SYMPTOM1..5 spillover records into a deduplicated (VAERS_ID, meddra_pt) table."""
    _assert_key_contract(symptoms_df, "VAERS_ID", "VAERSSYMPTOMS", require_unique=False)

    parts: list[pd.DataFrame] = []
    for i in range(1, 6):
        col = f"SYMPTOM{i}"
        if col not in symptoms_df.columns:
            continue
        sub = symptoms_df.loc[symptoms_df[col].notna(), ["VAERS_ID", col]].copy()
        sub.rename(columns={col: "meddra_pt"}, inplace=True)
        sub["meddra_pt"] = sub["meddra_pt"].astype("string[pyarrow]").str.strip()
        sub = sub.loc[sub["meddra_pt"] != ""]
        parts.append(sub)

    long_raw = pd.concat(parts, ignore_index=True)
    raw_count = len(long_raw)

    long_dedup = long_raw.drop_duplicates(subset=["VAERS_ID", "meddra_pt"]).reset_index(drop=True)
    long_dedup["VAERS_ID"] = long_dedup["VAERS_ID"].astype("int32")
    long_dedup["meddra_pt"] = long_dedup["meddra_pt"].astype("category")
    return long_dedup, raw_count


def audit_covid_lot_inflation(
    data_reconciled: pd.DataFrame,
    vax_df: pd.DataFrame,
    top_n: int = 10,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Empirically quantify numerator inflation from naive 1:N joins on COVID-19 mortality lots."""
    dead_ids = data_reconciled.loc[data_reconciled["DIED"], ["VAERS_ID", "STATE"]].copy()
    covid_vax = vax_df.loc[vax_df["VAX_TYPE"] == "COVID19", ["VAERS_ID", "VAX_LOT", "VAX_MANU"]].copy()

    joined = pd.merge(
        dead_ids,
        covid_vax,
        on="VAERS_ID",
        how="inner",
        validate="one_to_many",
    )

    total_unique_covid_deaths = int(joined["VAERS_ID"].nunique())
    total_naive_joined_rows = int(len(joined))
    multi_entry_inflation_rows = total_naive_joined_rows - total_unique_covid_deaths

    lot_str = joined["VAX_LOT"].astype("string[pyarrow]")
    valid_lot_mask = lot_str.notna() & (~lot_str.isin(["UNKNOWN", "UNK", "N/A", "NONE", "NOT AVAILABLE"]))
    valid_joined = joined.loc[valid_lot_mask].copy()
    valid_joined["VAX_LOT_CLEAN"] = valid_joined["VAX_LOT"].astype("string[pyarrow]")

    naive_lot = (
        valid_joined.groupby("VAX_LOT_CLEAN", observed=True)
        .agg(
            naive_row_count=("VAERS_ID", "size"),
            unique_death_count=("VAERS_ID", "nunique"),
            affected_states=("STATE", "nunique"),
        )
        .reset_index()
    )
    naive_lot["overcount_rows"] = naive_lot["naive_row_count"] - naive_lot["unique_death_count"]
    naive_lot["inflation_pct"] = np.where(
        naive_lot["unique_death_count"] > 0,
        (naive_lot["overcount_rows"] / naive_lot["unique_death_count"]) * 100.0,
        0.0,
    )

    top_lots_df = (
        naive_lot.sort_values(["unique_death_count", "naive_row_count"], ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    summary = {
        "unique_covid_death_patients": total_unique_covid_deaths,
        "naive_joined_covid_death_rows": total_naive_joined_rows,
        "duplicate_death_rows_created": multi_entry_inflation_rows,
        "global_inflation_pct": (
            (multi_entry_inflation_rows / total_unique_covid_deaths) * 100.0
            if total_unique_covid_deaths > 0
            else 0.0
        ),
        "missing_or_unknown_lot_rows": int((~valid_lot_mask).sum()),
    }
    return top_lots_df, summary


def build_gold_layer_and_audit(
    processed_dir: Path,
) -> tuple[RelationalAuditReport, pd.DataFrame, pd.DataFrame, dict[str, int | float]]:
    """Run fail-fast Stage II reconciliation & integration, persisting Star-Schema Gold tables.

    Persists:
      - gold_patient_reconciled.parquet : 1 canonical row per VAERS_ID (longitudinal follow-ups coalesced).
      - gold_patient_vax_exposure.parquet : 1 row per unique (VAERS_ID, VAX_TYPE, VAX_MANU).
      - gold_meddra_long.parquet : 1 row per unique (VAERS_ID, meddra_pt) verified against DATA.
    """
    data_raw = pd.read_parquet(processed_dir / "vaers_data_core.parquet", engine="pyarrow")
    vax_df = pd.read_parquet(processed_dir / "vaers_vax.parquet", engine="pyarrow")
    sym_df = pd.read_parquet(processed_dir / "vaers_symptoms.parquet", engine="pyarrow")

    # 1. Reconcile longitudinal follow-up versions & enforce strict primary-key contracts
    data_reconciled, recon_stats = reconcile_longitudinal_vaers_data(data_raw)
    _assert_key_contract(vax_df, "VAERS_ID", "VAERSVAX", require_unique=False)
    _assert_key_contract(sym_df, "VAERS_ID", "VAERSSYMPTOMS", require_unique=False)

    # 2. Biological & temporal plausibility flags (non-destructive auditing)
    age = data_reconciled["AGE_YRS"]
    data_reconciled["age_plausible"] = age.isna() | ((age >= 0.0) & (age <= 120.0))
    implausible_age_rows = int((~data_reconciled["age_plausible"]).sum())

    numdays = data_reconciled["NUMDAYS"]
    negative_onset_rows = int((numdays < 0.0).fillna(False).sum())
    extreme_onset_rows = int((numdays > 3650.0).fillna(False).sum())
    data_reconciled["onset_plausible"] = numdays.isna() | ((numdays >= 0.0) & (numdays <= 3650.0))

    # 3. Three-table referential integrity audit
    ids_data = set(data_reconciled["VAERS_ID"].to_numpy())
    ids_vax = set(vax_df["VAERS_ID"].to_numpy())
    ids_sym = set(sym_df["VAERS_ID"].to_numpy())

    ids_all_three = len(ids_data & ids_vax & ids_sym)
    orphan_vax_only = len(ids_vax - ids_data)
    orphan_sym_only = len(ids_sym - ids_data)

    vax_per_patient = vax_df.groupby("VAERS_ID", sort=False).size()
    patients_multi_vax = int((vax_per_patient > 1).sum())
    max_vax_per_patient = int(vax_per_patient.max())

    # 4. Wide-to-long MedDRA normalization & referential filter against canonical DATA
    meddra_long, raw_meddra_rows = normalize_meddra_long(sym_df)
    meddra_long = meddra_long.loc[meddra_long["VAERS_ID"].isin(ids_data)].reset_index(drop=True)
    sym_per_patient = meddra_long.groupby("VAERS_ID", sort=False).size()

    # 5. Gold Patient-Vaccine Exposure Table (deduplicated at VAERS_ID x VAX_TYPE x VAX_MANU)
    vax_exposure_keys = (
        vax_df[["VAERS_ID", "VAX_TYPE", "VAX_MANU"]]
        .drop_duplicates(subset=["VAERS_ID", "VAX_TYPE", "VAX_MANU"])
        .reset_index(drop=True)
    )

    gold_exposure = pd.merge(
        vax_exposure_keys,
        data_reconciled,
        on="VAERS_ID",
        how="inner",
        validate="many_to_one",
        indicator=True,
    )
    if not (gold_exposure["_merge"] == "both").all():
        raise AssertionError("Unexpected merge indicator in gold_exposure inner join.")
    gold_exposure.drop(columns=["_merge"], inplace=True)

    # 6. Persist Star-Schema Gold Analytical Parquet Tables
    data_reconciled.to_parquet(
        processed_dir / "gold_patient_reconciled.parquet",
        engine="pyarrow",
        compression="zstd",
        index=False,
    )
    gold_exposure.to_parquet(
        processed_dir / "gold_patient_vax_exposure.parquet",
        engine="pyarrow",
        compression="zstd",
        index=False,
    )
    meddra_long.to_parquet(
        processed_dir / "gold_meddra_long.parquet",
        engine="pyarrow",
        compression="zstd",
        index=False,
    )

    # 7. Quantify naive vs. deduplicated COVID-19 lot mortality inflation
    top_lots_df, inflation_summary = audit_covid_lot_inflation(data_reconciled, vax_df, top_n=10)

    cardinality_df = pd.DataFrame(
        {
            "metric": ["Vaccine Entries / Report"] * len(vax_per_patient)
            + ["Unique MedDRA Terms / Report"] * len(sym_per_patient),
            "count": np.concatenate([vax_per_patient.to_numpy(), sym_per_patient.to_numpy()]),
        }
    )

    report = RelationalAuditReport(
        data_rows_raw=len(data_raw),
        data_rows_reconciled=len(data_reconciled),
        followup_rows_reconciled=recon_stats["followup_rows_reconciled"],
        patients_with_followups=recon_stats["patients_with_followups"],
        non_monotonic_order_ids=recon_stats["non_monotonic_order_ids"],
        deaths_recovered_vs_keep_first=recon_stats["deaths_recovered_vs_keep_first"],
        deaths_recovered_vs_keep_last=recon_stats["deaths_recovered_vs_keep_last"],
        ages_preserved_vs_keep_last=recon_stats["ages_preserved_vs_keep_last"],
        vax_rows=len(vax_df),
        symptoms_rows=len(sym_df),
        unique_ids_data=len(ids_data),
        unique_ids_vax=len(ids_vax),
        unique_ids_symptoms=len(ids_sym),
        ids_in_all_three=ids_all_three,
        orphan_ids_vax_only=orphan_vax_only,
        orphan_ids_symptoms_only=orphan_sym_only,
        patients_with_multi_vax=patients_multi_vax,
        max_vax_per_patient=max_vax_per_patient,
        meddra_long_raw_rows=raw_meddra_rows,
        meddra_long_dedup_rows=len(meddra_long),
        meddra_duplicate_pt_rows_removed=raw_meddra_rows - len(meddra_long),
        unique_meddra_pts=int(meddra_long["meddra_pt"].nunique()),
        max_meddra_pts_per_patient=int(sym_per_patient.max()),
        implausible_age_rows=implausible_age_rows,
        negative_onset_days_rows=negative_onset_rows,
        extreme_onset_days_rows=extreme_onset_rows,
    )
    return report, top_lots_df, cardinality_df, inflation_summary
