"""Automated unit & invariant verification suite for pv_engine.

Runs entirely on deterministic synthetic clinical fixtures (zero external data dependencies)
so CI pipelines verify all cryptographic, relational, biostatistical, and numerical contracts
in under 5 seconds.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pv_engine.ingest import optimize_vaers_data, verify_checksums
from pv_engine.integrate import (
    _assert_key_contract,
    normalize_meddra_long,
    reconcile_longitudinal_vaers_data,
)
from pv_engine.signals import (
    _chi2_neg_log10_p,
    build_exclusive_cohorts,
    compute_mantel_haenszel_or,
    run_disproportionality_scan,
)


def test_verify_checksums_pass_and_tamper_detection(tmp_path: Path) -> None:
    archive = tmp_path / "sample.csv.gz"
    archive.write_bytes(b"synthetic-vaers-payload")
    digest = hashlib.sha256(b"synthetic-vaers-payload").hexdigest()
    (tmp_path / "SHA256SUMS.txt").write_text(f"{digest}  sample.csv.gz\n", encoding="utf-8")

    status = verify_checksums(tmp_path)
    assert status == {"sample.csv.gz": True}

    # Tamper 1 byte -> must fail fast with ValueError
    archive.write_bytes(b"tampered-vaers-payload!")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checksums(tmp_path)


def test_optimize_vaers_data_hot_cold_partition_and_boolean_safety(tmp_path: Path) -> None:
    csv_path = tmp_path / "mini_data.csv"
    csv_path.write_text(
        "VAERS_ID,RECVDATE,STATE,AGE_YRS,SEX,DIED,HOSPITAL,SYMPTOM_TEXT,HISTORY\n"
        "101,03/15/2021, ca ,34.5,f,Y,,Mild fever,None\n"
        "102,03/16/2021,ny,72.0,M,N,Y,Chest pain,Hypertension\n"
        "103,03/17/2021,,50.0,U,,,No text,\n",
        encoding="utf-8",
    )

    core, narr = optimize_vaers_data(csv_path)

    # Hot-Cold vertical partition contract
    assert "SYMPTOM_TEXT" not in core.columns
    assert "HISTORY" not in core.columns
    assert {"VAERS_ID", "SYMPTOM_TEXT", "HISTORY"}.issubset(set(narr.columns))
    assert len(core) == len(narr) == 3

    # Critical safety check: string "N" must NEVER coerce to True via bool("N")
    assert core["DIED"].tolist() == [True, False, False]
    assert core["HOSPITAL"].tolist() == [False, True, False]
    assert core["STATE"].astype(object).tolist()[:2] == ["CA", "NY"]
    assert pd.isna(core["STATE"].iloc[2])
    assert pd.api.types.is_datetime64_any_dtype(core["RECVDATE"])


def test_assert_key_contract_blocks_nulls_and_duplicates() -> None:
    df_null = pd.DataFrame({"VAERS_ID": [1, np.nan, 3]})
    with pytest.raises(ValueError, match="null values"):
        _assert_key_contract(df_null, "VAERS_ID", "TEST", require_unique=False)

    df_dup = pd.DataFrame({"VAERS_ID": [1, 2, 2]})
    with pytest.raises(ValueError, match="violated uniqueness"):
        _assert_key_contract(df_dup, "VAERS_ID", "TEST", require_unique=True)


def test_longitudinal_reconciliation_chronology_coalescing_and_monotonic_or() -> None:
    """Regression test encoding real VAERS 2021 anomalies (IDs 151928 & 896314)."""
    raw = pd.DataFrame(
        {
            "VAERS_ID": np.array([151928, 151928, 151928, 896314, 896314, 999999], dtype=np.int32),
            "ORDER": ["2", "3", "4", "2", "3", "1"],
            "RECVDATE": pd.to_datetime(
                ["2021-10-16", "2021-03-31", "2021-04-18", "2021-03-18", "2021-03-26", "2021-05-01"]
            ),
            "TODAYS_DATE": pd.to_datetime(
                ["2021-10-05", "2021-03-31", "2021-04-15", "2021-03-18", "2021-03-25", "2021-05-01"]
            ),
            "STATE": pd.Categorical(["CA", "NJ", "NJ", "FL", "FL", "TX"]),
            "AGE_YRS": np.array([56.0, 56.0, 56.0, 12.0, np.nan, 40.0], dtype=np.float32),
            "DIED": [True, False, False, False, True, False],
            "HOSPITAL": [False, True, False, True, False, False],
        }
    )

    reconciled, stats = reconcile_longitudinal_vaers_data(raw)

    assert len(reconciled) == 3
    assert reconciled["VAERS_ID"].is_unique
    assert stats["non_monotonic_order_ids"] == 1
    assert stats["ages_preserved_vs_keep_last"] == 1
    assert stats["deaths_recovered_vs_keep_first"] == 2

    # ID 151928: latest calendar date is 2021-10-16 (STATE='CA'), HOSPITAL=True preserved via OR
    row_151928 = reconciled.loc[reconciled["VAERS_ID"] == 151928].iloc[0]
    assert row_151928["STATE"] == "CA"
    assert bool(row_151928["DIED"]) is True
    assert bool(row_151928["HOSPITAL"]) is True
    assert int(row_151928["report_versions"]) == 3

    # ID 896314: baseline AGE_YRS=12.0 preserved despite follow-up NaN; DIED=True & HOSPITAL=True both kept
    row_896314 = reconciled.loc[reconciled["VAERS_ID"] == 896314].iloc[0]
    assert float(row_896314["AGE_YRS"]) == pytest.approx(12.0)
    assert bool(row_896314["DIED"]) is True
    assert bool(row_896314["HOSPITAL"]) is True


def test_normalize_meddra_long_unpivots_and_deduplicates() -> None:
    sym = pd.DataFrame(
        {
            "VAERS_ID": np.array([10, 10, 20], dtype=np.int32),
            "SYMPTOM1": ["Pyrexia", "Myocarditis", " Headache "],
            "SYMPTOM2": ["Fatigue", "Pyrexia", None],
            "SYMPTOM3": [None, None, ""],
        }
    )
    long_df, raw_count = normalize_meddra_long(sym)
    assert raw_count == 5
    # Duplicate (10, 'Pyrexia') across spillover rows must be pruned -> 4 unique pairs
    assert len(long_df) == 4
    assert set(long_df.loc[long_df["VAERS_ID"] == 10, "meddra_pt"]) == {"Pyrexia", "Fatigue", "Myocarditis"}
    assert list(long_df.loc[long_df["VAERS_ID"] == 20, "meddra_pt"]) == ["Headache"]


def test_build_exclusive_cohorts_removes_dual_exposures() -> None:
    t, c, overlap = build_exclusive_cohorts(
        np.array([1, 2, 3, 4], dtype=np.int32),
        np.array([3, 4, 5, 6], dtype=np.int32),
    )
    assert overlap == 2
    assert set(t.tolist()) == {1, 2}
    assert set(c.tolist()) == {5, 6}


def test_disproportionality_scan_exact_analytical_metrics_and_disjoint_guard() -> None:
    # Target cohort: 100 patients (IDs 1..100); Comparator: 100 patients (IDs 101..200)
    # Term 'Thrombosis': a=40 (target), c=10 (comp) -> b=60, d=90
    # Analytical PRR = (40/100)/(10/100) = 4.0; ROR = (40*90)/(60*10) = 6.0
    rows = []
    for i in range(1, 41):
        rows.append((i, "Thrombosis"))
    for i in range(101, 111):
        rows.append((i, "Thrombosis"))
    for i in range(1, 21):
        rows.append((i, "Fatigue"))
    for i in range(101, 121):
        rows.append((i, "Fatigue"))

    meddra_long = pd.DataFrame(rows, columns=["VAERS_ID", "meddra_pt"])
    meddra_long["VAERS_ID"] = meddra_long["VAERS_ID"].astype("int32")

    t_ids = np.arange(1, 101, dtype=np.int32)
    c_ids = np.arange(101, 201, dtype=np.int32)

    res, meta = run_disproportionality_scan(
        meddra_long,
        t_ids,
        c_ids,
        contrast_name="Synthetic",
        target_label="Target",
        comparator_label="Comp",
    )

    assert meta.terms_tested == 2
    assert meta.signals_detected == 1

    throm = res.loc[res["meddra_pt"] == "Thrombosis"].iloc[0]
    assert throm["prr"] == pytest.approx(4.0, rel=1e-6)
    assert throm["ror"] == pytest.approx(6.0, rel=1e-6)
    assert bool(throm["is_target_signal"]) is True

    fatigue = res.loc[res["meddra_pt"] == "Fatigue"].iloc[0]
    assert fatigue["prr"] == pytest.approx(1.0, rel=1e-6)
    assert fatigue["ror"] == pytest.approx(1.0, rel=1e-6)
    assert bool(fatigue["is_target_signal"]) is False

    # Overlapping cohort IDs must raise ValueError immediately
    with pytest.raises(ValueError, match="strictly disjoint"):
        run_disproportionality_scan(
            meddra_long,
            np.array([1, 2], dtype=np.int32),
            np.array([2, 3], dtype=np.int32),
            contrast_name="Bad",
            target_label="T",
            comparator_label="C",
        )


def test_chi2_neg_log10_p_is_finite_and_accurate_at_extreme_underflow() -> None:
    # Regression test for Kruskal-Wallis H=15360.81, df=5 where scipy.stats.chi2.logsf returns -inf
    val = _chi2_neg_log10_p(15360.81, df=5)
    assert math.isfinite(val)
    assert 3329.0 < val < 3331.0

    # Standard non-underflowing regime must agree with exact scipy calculation
    val_std = _chi2_neg_log10_p(10.82756617, df=1)
    assert val_std == pytest.approx(3.0, rel=1e-3)


def test_mantel_haenszel_detects_synthetic_simpsons_paradox() -> None:
    """Construct a textbook Simpson's Paradox table where Crude OR < 1.0 flips to MH OR > 1.0."""
    # Young stratum (low baseline mortality): Target=900 (9 deaths, 1%), Comp=100 (0.5% -> 1/200 -> use 200 & 1)
    # Old stratum (high baseline mortality): Target=100 (20 deaths, 20%), Comp=900 (100 deaths, 11.1%)
    records = []
    # Young: Target 900 (18 dead, 2.0%), Comp 100 (1 dead, 1.0%) -> stratum OR ~ 2.02
    records += [("Target", "Young", True)] * 18 + [("Target", "Young", False)] * 882
    records += [("Comp", "Young", True)] * 1 + [("Comp", "Young", False)] * 99
    # Old: Target 100 (20 dead, 20.0%), Comp 900 (100 dead, 11.1%) -> stratum OR = 2.00
    records += [("Target", "Old", True)] * 20 + [("Target", "Old", False)] * 80
    records += [("Comp", "Old", True)] * 100 + [("Comp", "Old", False)] * 800

    df = pd.DataFrame(records, columns=["vax_platform", "age_stratum", "DIED"])
    res = compute_mantel_haenszel_or(df, "Target", "Comp", outcome_col="DIED")

    # Crude: Target 38/1000 (3.8%) vs Comp 101/1000 (10.1%) -> Crude OR < 1.0!
    assert res.crude_or < 0.5
    # Mantel-Haenszel age-adjusted OR must recover true within-stratum OR ~ 2.0
    assert res.mh_adjusted_or == pytest.approx(2.0, rel=0.05)
    assert res.mh_ci_low > 1.0
