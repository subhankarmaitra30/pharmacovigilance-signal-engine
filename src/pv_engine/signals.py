"""Vectorized FDA/WHO disproportionality signal detection and epidemiological confounder auditing.

Implements:
  1. Disjoint cohort construction with transparent dual-exposure exclusion auditing.
  2. Vectorized 2x2 contingency table signal scanning across all MedDRA Preferred Terms:
     PRR, ROR with 95% Wald CI (Haldane-Anscombe 0.5 adjustment strictly on zero cells),
     Yates-corrected Chi-Square, underflow-safe exact -log10(p) via chi2.logsf, and
     Benjamini-Hochberg FDR multiple-testing correction.
  3. Age-stratified confounder auditing with binomial Wilson 95% CIs and Mantel-Haenszel
     age-adjusted Odds Ratios (Robins-Breslow-Greenland variance) to test Simpson's Paradox.
  4. Biological onset latency (NUMDAYS) profiling across clinical archetypes via Kruskal-Wallis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import special, stats
from statsmodels.stats.multitest import multipletests

Z_95: float = 1.959963984540054

AGE_BINS: list[float] = [-0.01, 17.9999, 29.9999, 49.9999, 64.9999, 79.9999, 120.1]
AGE_LABELS: list[str] = ["0-17", "18-29", "30-49", "50-64", "65-79", "80+"]

BIOLOGICAL_LATENCY_ARCHETYPES: tuple[tuple[str, str], ...] = (
    ("Anaphylactic reaction", "Immediate IgE / Mast-Cell"),
    ("Pyrexia", "Acute Innate Reactogenicity"),
    ("Myocarditis", "Subacute Cardiac Inflammation"),
    ("Injection site erythema", "Delayed T-Cell Hypersensitivity"),
    ("Pulmonary embolism", "Thromboembolic Window"),
    ("Guillain-Barre syndrome", "Post-Vax Autoimmune Neuropathy"),
)

# Non-clinical operational/coding MedDRA PTs retained in full tables, excluded from volcano text labels
ADMIN_CODING_PTS: frozenset[str] = frozenset(
    {
        "No adverse event",
        "Product storage error",
        "Expired product administered",
        "Incorrect dose administered",
        "Underdose",
        "Extra dose administered",
        "Inappropriate schedule of product administration",
        "Product administered to patient of inappropriate age",
        "Wrong product administered",
        "Interchange of vaccine products",
        "Poor quality product administered",
        "Product preparation issue",
        "Product preparation error",
        "Product temperature excursion issue",
        "Unevaluable event",
        "Off label use",
        "Product administration error",
        "Incorrect product formulation administered",
        "COVID-19",
        "SARS-CoV-2 test positive",
        "SARS-CoV-2 test negative",
        "Drug ineffective",
        "Vaccination failure",
        "Immunisation",
        "Laboratory test",
        "Blood test",
        "Electrocardiogram",
        "Chest X-ray",
        "Computerised tomogram",
        "SARS-CoV-2 test",
        "Therapy non-responder",
        "Suspected COVID-19",
        "Adverse drug reaction",
        "Product dose omission issue",
        "Investigation",
        "Weight",
        "Product use issue",
        "Product use in unapproved indication",
        "COVID-19 pneumonia",
        "Asymptomatic COVID-19",
        "Condition aggravated",
        "Therapeutic response unexpected",
        "Product quality issue",
        "Exposure to SARS-CoV-2",
        "Death",
        "Vaccine breakthrough infection",
    }
)


@dataclass(frozen=True)
class ContrastMetadata:
    """Audit metadata for a mutually exclusive disproportionality contrast."""

    contrast_name: str
    target_label: str
    comparator_label: str
    n_target_reports: int
    n_comparator_reports: int
    excluded_dual_exposure_ids: int
    terms_tested: int
    signals_detected: int


@dataclass(frozen=True)
class MantelHaenszelResult:
    """Crude vs. Mantel-Haenszel age-adjusted Odds Ratio summary for confounder auditing."""

    comparison: str
    crude_or: float
    crude_ci_low: float
    crude_ci_high: float
    mh_adjusted_or: float
    mh_ci_low: float
    mh_ci_high: float
    pct_change_or: float
    n_target_valid_age: int
    n_comparator_valid_age: int


def _chi2_neg_log10_p(chi2_stat: np.ndarray | float, df: int) -> np.ndarray | float:
    """Compute exact underflow-safe -log10(p) for chi-square statistics of arbitrary magnitude.

    Uses scipy.stats.chi2.logsf where finite; falls back to the asymptotic upper incomplete
    gamma log-tail expansion when df > 2 underflows IEEE-754 float64 (e.g., H > 1400).
    """
    is_scalar = np.ndim(chi2_stat) == 0
    x = np.asarray(chi2_stat, dtype=np.float64)
    log_p = stats.chi2.logsf(x, df=df)

    underflow = (~np.isfinite(log_p)) & (x > 0.0)
    if np.any(underflow):
        a = 0.5 * float(df)
        z = np.where(underflow, 0.5 * x, 1.0)
        corr = np.where(z > abs(a - 1.0) * 2.0, np.log1p((a - 1.0) / z), 0.0)
        asymp_log_p = (a - 1.0) * np.log(z) - z - float(special.gammaln(a)) + corr
        log_p = np.where(underflow, asymp_log_p, log_p)

    neg_log10 = -log_p / np.log(10.0)
    return float(neg_log10) if is_scalar else neg_log10


def assign_vaccine_platform(exposure_df: pd.DataFrame) -> pd.Series:
    """Map (VAX_TYPE, VAX_MANU) into standardized epidemiological vaccine platform buckets."""
    vtype = exposure_df["VAX_TYPE"].astype("string[pyarrow]").fillna("")
    manu = exposure_df["VAX_MANU"].astype("string[pyarrow]").fillna("")

    is_covid = vtype == "COVID19"
    platform = np.select(
        [
            is_covid & manu.str.contains("PFIZER", na=False),
            is_covid & manu.str.contains("MODERNA", na=False),
            is_covid & manu.str.contains("JANSSEN", na=False),
            is_covid,
        ],
        [
            "PFIZER-BIONTECH (mRNA)",
            "MODERNA (mRNA)",
            "JANSSEN (Viral Vector)",
            "COVID19-OTHER/UNK",
        ],
        default="NON-COVID VACCINES",
    )
    return pd.Series(platform, index=exposure_df.index, dtype="category", name="vax_platform")


def build_exclusive_cohorts(
    target_ids_raw: np.ndarray,
    comparator_ids_raw: np.ndarray,
    universe_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Construct strictly disjoint (target, comparator) VAERS_ID arrays and log excluded overlaps."""
    t_set = set(np.asarray(target_ids_raw, dtype=np.int32).tolist())
    c_set = set(np.asarray(comparator_ids_raw, dtype=np.int32).tolist())

    if universe_ids is not None:
        u_set = set(np.asarray(universe_ids, dtype=np.int32).tolist())
        t_set &= u_set
        c_set &= u_set

    overlap = t_set & c_set
    t_clean = np.fromiter(t_set - overlap, dtype=np.int32)
    c_clean = np.fromiter(c_set - overlap, dtype=np.int32)
    return t_clean, c_clean, len(overlap)


def run_disproportionality_scan(
    meddra_long: pd.DataFrame,
    target_ids: np.ndarray,
    comparator_ids: np.ndarray,
    *,
    contrast_name: str,
    target_label: str,
    comparator_label: str,
    excluded_overlap: int = 0,
    min_a: int = 3,
    prr_thresh: float = 2.0,
    chi2_thresh: float = 4.0,
    fdr_alpha: float = 0.01,
) -> tuple[pd.DataFrame, ContrastMetadata]:
    """Run fully vectorized 2x2 disproportionality signal scan across all MedDRA Preferred Terms.

    Enforces Evans et al. (2001) + ROR 95% CI lower bound > 1.0 + Benjamini-Hochberg FDR < alpha.
    Computes exact underflow-safe -log10(p) via scipy.stats.chi2.logsf in float64.
    """
    t_ids = np.unique(np.asarray(target_ids, dtype=np.int32))
    c_ids = np.unique(np.asarray(comparator_ids, dtype=np.int32))
    if np.intersect1d(t_ids, c_ids).size > 0:
        raise ValueError(f"[{contrast_name}] Target and comparator cohorts must be strictly disjoint.")

    n_t = float(len(t_ids))
    n_c = float(len(c_ids))
    if n_t == 0.0 or n_c == 0.0:
        raise ValueError(f"[{contrast_name}] Both target and comparator cohorts must be non-empty.")
    n_tot = n_t + n_c

    # Vectorized single-pass counts per MedDRA PT (gold_meddra_long is pre-deduplicated per ID x PT)
    is_target = meddra_long["VAERS_ID"].isin(t_ids)
    is_comp = meddra_long["VAERS_ID"].isin(c_ids)

    a_counts = meddra_long.loc[is_target].groupby("meddra_pt", observed=True).size()
    c_counts = meddra_long.loc[is_comp].groupby("meddra_pt", observed=True).size()

    counts_df = pd.DataFrame({"a": a_counts, "c": c_counts}).fillna(0.0)
    # Retain terms meeting minimum exposed or comparator support for symmetric two-sided volcano scans
    counts_df = counts_df.loc[(counts_df["a"] >= min_a) | (counts_df["c"] >= min_a)].copy()
    counts_df.reset_index(inplace=True)
    counts_df.rename(columns={"index": "meddra_pt"}, inplace=True)

    a = counts_df["a"].to_numpy(dtype=np.float64)
    c = counts_df["c"].to_numpy(dtype=np.float64)
    b = n_t - a
    d = n_c - c

    if np.any(b < 0.0) or np.any(d < 0.0):
        raise AssertionError(f"[{contrast_name}] Negative contingency cell detected; check MedDRA deduplication.")

    # Haldane-Anscombe +0.5 continuity adjustment strictly on rows containing a zero cell
    zero_cell = (a == 0.0) | (b == 0.0) | (c == 0.0) | (d == 0.0)
    a_adj = np.where(zero_cell, a + 0.5, a)
    b_adj = np.where(zero_cell, b + 0.5, b)
    c_adj = np.where(zero_cell, c + 0.5, c)
    d_adj = np.where(zero_cell, d + 0.5, d)

    # PRR, ROR, and 95% Wald confidence intervals (in float64)
    prr = (a_adj / (a_adj + b_adj)) / (c_adj / (c_adj + d_adj))
    ror = (a_adj * d_adj) / (b_adj * c_adj)
    log_ror = np.log(ror)
    se_log_ror = np.sqrt((1.0 / a_adj) + (1.0 / b_adj) + (1.0 / c_adj) + (1.0 / d_adj))
    ror_ci_low = np.exp(log_ror - Z_95 * se_log_ror)
    ror_ci_high = np.exp(log_ror + Z_95 * se_log_ror)
    log2_ror = np.log2(ror)

    # Yates-corrected Chi-Square (1 df) and exact underflow-safe -log10(p)
    num = n_tot * np.maximum(0.0, np.abs(a * d - b * c) - 0.5 * n_tot) ** 2
    den = (a + b) * (c + d) * (a + c) * (b + d)
    chi2_yates = np.where(den > 0.0, num / den, 0.0)

    p_value = stats.chi2.sf(chi2_yates, df=1)
    neg_log10_p = _chi2_neg_log10_p(chi2_yates, df=1)

    # Benjamini-Hochberg FDR multiple-testing correction
    _, fdr_q, _, _ = multipletests(p_value, alpha=fdr_alpha, method="fdr_bh")

    # Composite Evans + ROR lower bound + BH-FDR enriched signal criteria (target-enriched)
    is_target_signal = (
        (a >= min_a)
        & (prr >= prr_thresh)
        & (chi2_yates >= chi2_thresh)
        & (ror_ci_low > 1.0)
        & (fdr_q < fdr_alpha)
    )
    # Symmetric comparator-enriched criteria (useful for bidirectional volcano contrasts)
    inv_prr = 1.0 / np.where(prr > 0.0, prr, np.nan)
    is_comparator_signal = (
        (c >= min_a)
        & (inv_prr >= prr_thresh)
        & (chi2_yates >= chi2_thresh)
        & (ror_ci_high < 1.0)
        & (fdr_q < fdr_alpha)
    )

    out = pd.DataFrame(
        {
            "meddra_pt": counts_df["meddra_pt"].astype(str),
            "a_target": a.astype(np.int32),
            "b_target_no": b.astype(np.int32),
            "c_comp": c.astype(np.int32),
            "d_comp_no": d.astype(np.int32),
            "prr": prr,
            "ror": ror,
            "ror_ci_low": ror_ci_low,
            "ror_ci_high": ror_ci_high,
            "log2_ror": log2_ror,
            "chi2_yates": chi2_yates,
            "p_value": p_value,
            "neg_log10_p": neg_log10_p,
            "fdr_q": fdr_q,
            "has_zero_cell": zero_cell,
            "is_target_signal": is_target_signal,
            "is_comparator_signal": is_comparator_signal,
        }
    )
    out = out.sort_values(
        ["is_target_signal", "neg_log10_p", "ror"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    meta = ContrastMetadata(
        contrast_name=contrast_name,
        target_label=target_label,
        comparator_label=comparator_label,
        n_target_reports=int(n_t),
        n_comparator_reports=int(n_c),
        excluded_dual_exposure_ids=int(excluded_overlap),
        terms_tested=int(len(out)),
        signals_detected=int(is_target_signal.sum()),
    )
    return out, meta


def _wilson_ci(k: np.ndarray, n: np.ndarray, z: float = Z_95) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Wilson score 95% confidence intervals for binomial proportions."""
    n_f = np.asarray(n, dtype=np.float64)
    k_f = np.asarray(k, dtype=np.float64)
    p = np.where(n_f > 0.0, k_f / n_f, 0.0)
    z2 = z * z
    denom = 1.0 + z2 / np.where(n_f > 0.0, n_f, 1.0)
    center = (p + z2 / (2.0 * np.where(n_f > 0.0, n_f, 1.0))) / denom
    half = (
        z
        * np.sqrt(
            (p * (1.0 - p)) / np.where(n_f > 0.0, n_f, 1.0)
            + z2 / (4.0 * np.where(n_f > 0.0, n_f * n_f, 1.0))
        )
        / denom
    )
    low = np.where(n_f > 0.0, np.clip(center - half, 0.0, 1.0), np.nan)
    high = np.where(n_f > 0.0, np.clip(center + half, 0.0, 1.0), np.nan)
    return low, high


def compute_mantel_haenszel_or(
    strat_df: pd.DataFrame,
    target_platform: str,
    comparator_platform: str,
    outcome_col: str = "DIED",
) -> MantelHaenszelResult:
    """Compute Crude OR vs. Mantel-Haenszel Age-Adjusted OR with Robins-Breslow-Greenland 95% CI."""
    sub = strat_df.loc[strat_df["vax_platform"].isin([target_platform, comparator_platform])].copy()
    is_t = sub["vax_platform"] == target_platform
    is_y = sub[outcome_col].astype(bool)

    # Crude 2x2 table across all valid-age patients
    a_c = float((is_t & is_y).sum())
    b_c = float((is_t & (~is_y)).sum())
    c_c = float(((~is_t) & is_y).sum())
    d_c = float(((~is_t) & (~is_y)).sum())

    crude_or = (a_c * d_c) / (b_c * c_c)
    se_crude = np.sqrt(1.0 / a_c + 1.0 / b_c + 1.0 / c_c + 1.0 / d_c)
    crude_low = float(np.exp(np.log(crude_or) - Z_95 * se_crude))
    crude_high = float(np.exp(np.log(crude_or) + Z_95 * se_crude))

    # Stratified Mantel-Haenszel with Robins-Breslow-Greenland (1986) variance
    r_list, s_list, p_list, q_list = [], [], [], []
    for _, grp in sub.groupby("age_stratum", observed=True):
        gt = grp["vax_platform"] == target_platform
        gy = grp[outcome_col].astype(bool)
        ak = float((gt & gy).sum())
        bk = float((gt & (~gy)).sum())
        ck = float(((~gt) & gy).sum())
        dk = float(((~gt) & (~gy)).sum())
        nk = ak + bk + ck + dk
        if nk == 0.0 or (ak + bk) == 0.0 or (ck + dk) == 0.0:
            continue
        r_list.append(ak * dk / nk)
        s_list.append(bk * ck / nk)
        p_list.append((ak + dk) / nk)
        q_list.append((bk + ck) / nk)

    R_arr = np.asarray(r_list, dtype=np.float64)
    S_arr = np.asarray(s_list, dtype=np.float64)
    P_arr = np.asarray(p_list, dtype=np.float64)
    Q_arr = np.asarray(q_list, dtype=np.float64)

    R = float(R_arr.sum())
    S = float(S_arr.sum())
    mh_or = R / S

    var_log_mh = (
        float(np.sum(P_arr * R_arr)) / (2.0 * R * R)
        + float(np.sum(P_arr * S_arr + Q_arr * R_arr)) / (2.0 * R * S)
        + float(np.sum(Q_arr * S_arr)) / (2.0 * S * S)
    )
    se_mh = float(np.sqrt(var_log_mh))
    mh_low = float(np.exp(np.log(mh_or) - Z_95 * se_mh))
    mh_high = float(np.exp(np.log(mh_or) + Z_95 * se_mh))

    return MantelHaenszelResult(
        comparison=f"{target_platform} vs. {comparator_platform} ({outcome_col})",
        crude_or=float(crude_or),
        crude_ci_low=crude_low,
        crude_ci_high=crude_high,
        mh_adjusted_or=float(mh_or),
        mh_ci_low=mh_low,
        mh_ci_high=mh_high,
        pct_change_or=float(((mh_or - crude_or) / crude_or) * 100.0),
        n_target_valid_age=int(a_c + b_c),
        n_comparator_valid_age=int(c_c + d_c),
    )


def run_age_stratified_confounder_audit(
    exposure_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[MantelHaenszelResult], dict[str, int]]:
    """Audit age-stratified mortality & hospitalization reporting rates and Simpson's Paradox.

    Retains only single-platform reports with plausible, non-null age for clean stratification.
    """
    df = exposure_df.copy()
    df["vax_platform"] = assign_vaccine_platform(df)

    # Deduplicate at (VAERS_ID, vax_platform) and exclude ambiguous multi-platform reports
    plat_per_id = df.groupby("VAERS_ID", sort=False)["vax_platform"].nunique()
    single_plat_ids = plat_per_id.index[plat_per_id == 1]
    n_multi_plat_excluded = int((plat_per_id > 1).sum())

    patient_plat = (
        df.loc[df["VAERS_ID"].isin(single_plat_ids)]
        .drop_duplicates(subset=["VAERS_ID"])
        .copy()
    )

    valid_age_mask = patient_plat["age_plausible"] & patient_plat["AGE_YRS"].notna()
    n_missing_or_implausible_age = int((~valid_age_mask).sum())
    valid = patient_plat.loc[valid_age_mask].copy()

    valid["age_stratum"] = pd.cut(
        valid["AGE_YRS"].astype(np.float64),
        bins=AGE_BINS,
        labels=AGE_LABELS,
        ordered=True,
    )

    agg = (
        valid.groupby(["vax_platform", "age_stratum"], observed=True)
        .agg(
            n_reports=("VAERS_ID", "size"),
            n_deaths=("DIED", "sum"),
            n_hosp=("HOSPITAL", "sum"),
            n_lthreat=("L_THREAT", "sum"),
        )
        .reset_index()
    )

    d_low, d_high = _wilson_ci(agg["n_deaths"].to_numpy(), agg["n_reports"].to_numpy())
    h_low, h_high = _wilson_ci(agg["n_hosp"].to_numpy(), agg["n_reports"].to_numpy())

    agg["death_pct"] = (agg["n_deaths"] / agg["n_reports"]) * 100.0
    agg["death_ci_low_pct"] = d_low * 100.0
    agg["death_ci_high_pct"] = d_high * 100.0
    agg["hosp_pct"] = (agg["n_hosp"] / agg["n_reports"]) * 100.0
    agg["hosp_ci_low_pct"] = h_low * 100.0
    agg["hosp_ci_high_pct"] = h_high * 100.0

    # Mantel-Haenszel confounder checks
    mh_results = [
        compute_mantel_haenszel_or(valid, "PFIZER-BIONTECH (mRNA)", "MODERNA (mRNA)", "DIED"),
        compute_mantel_haenszel_or(valid, "JANSSEN (Viral Vector)", "PFIZER-BIONTECH (mRNA)", "DIED"),
        compute_mantel_haenszel_or(valid, "PFIZER-BIONTECH (mRNA)", "NON-COVID VACCINES", "DIED"),
    ]

    audit_counts = {
        "total_single_platform_patients": int(len(patient_plat)),
        "excluded_multi_platform_patients": n_multi_plat_excluded,
        "excluded_missing_or_implausible_age": n_missing_or_implausible_age,
        "analyzed_valid_age_patients": int(len(valid)),
    }
    return agg, mh_results, audit_counts


def run_temporal_onset_latency_audit(
    patient_reconciled: pd.DataFrame,
    exposure_df: pd.DataFrame,
    meddra_long: pd.DataFrame,
    *,
    max_window_days: float = 42.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    """Profile vaccination-to-onset latency (NUMDAYS) across canonical biological archetypes."""
    covid_ids = exposure_df.loc[exposure_df["VAX_TYPE"] == "COVID19", "VAERS_ID"].unique()

    valid_patients = patient_reconciled.loc[
        patient_reconciled["VAERS_ID"].isin(covid_ids)
        & patient_reconciled["onset_plausible"]
        & patient_reconciled["NUMDAYS"].notna(),
        ["VAERS_ID", "NUMDAYS"],
    ].copy()

    target_pts = [pt for pt, _ in BIOLOGICAL_LATENCY_ARCHETYPES]
    mech_map = dict(BIOLOGICAL_LATENCY_ARCHETYPES)

    sub_meddra = meddra_long.loc[
        meddra_long["meddra_pt"].isin(target_pts)
        & meddra_long["VAERS_ID"].isin(valid_patients["VAERS_ID"].to_numpy())
    ].copy()
    sub_meddra["meddra_pt"] = sub_meddra["meddra_pt"].astype(str)

    merged = pd.merge(sub_meddra, valid_patients, on="VAERS_ID", how="inner", validate="many_to_one")
    merged["mechanism"] = merged["meddra_pt"].map(mech_map)

    rows = []
    kw_groups = []
    for pt, mech in BIOLOGICAL_LATENCY_ARCHETYPES:
        vals = merged.loc[merged["meddra_pt"] == pt, "NUMDAYS"].to_numpy(dtype=np.float64)
        if len(vals) == 0:
            continue
        kw_groups.append(vals)
        q25, med, q75, p90 = np.percentile(vals, [25.0, 50.0, 75.0, 90.0])
        rows.append(
            {
                "meddra_pt": pt,
                "mechanism": mech,
                "n_reports": int(len(vals)),
                "median_days": float(med),
                "iqr_25": float(q25),
                "iqr_75": float(q75),
                "p90_days": float(p90),
                "pct_within_48h": float(np.mean(vals <= 2.0) * 100.0),
                "pct_within_14d": float(np.mean(vals <= 14.0) * 100.0),
            }
        )

    summary_df = pd.DataFrame(rows)
    h_stat, kw_p = stats.kruskal(*kw_groups)
    kw_neg_log10_p = float(_chi2_neg_log10_p(h_stat, df=len(kw_groups) - 1))

    # Windowed records (0..max_window_days) for crisp publication plotting
    windowed_df = merged.loc[merged["NUMDAYS"] <= max_window_days].copy()
    kw_meta = {
        "n_covid_valid_onset_patients": int(len(valid_patients)),
        "kruskal_wallis_H": float(h_stat),
        "kruskal_wallis_p": float(kw_p),
        "kruskal_wallis_neg_log10_p": kw_neg_log10_p,
        "window_cap_days": float(max_window_days),
    }
    return summary_df, windowed_df, kw_meta
