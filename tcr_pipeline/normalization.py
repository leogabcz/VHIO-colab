"""
normalization.py

Per-sample depth offsets for count models.

    lib_t = D_t * s_t

D_t is the sample's total reads (or templates); s_t is a median-of-ratios size factor computed within each person
on abundant clones detected in every sample. Donors and patients must use the same call, since the noise
parameters are only meaningful relative to the offset they were fitted with.
TMM (tmm_normalize + attach_offset, lib = D_t * tmm_factor) is kept for comparison; on raw tables it is driven by
rare clones near the detection limit, which is why the size factors are the default.
"""

import warnings

from typing import Optional

import numpy as np
import pandas as pd


def _require(df: pd.DataFrame, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")


def size_factors(df: pd.DataFrame,
                 count_col: str = 'count',
                 depth_col: str = 'D_t',
                 min_freq: float = 1e-5) -> pd.DataFrame:
    """Per-sample size factors (median of ratios, as in DESeq2), within each person.

    Reference clones: detected (count >= 1) in EVERY sample of the person, with mean
    frequency (count / D_t) >= min_freq. For sample t,
        s_t = exp( median_c [ log F_ct - mean_t' log F_ct' ] ),   F_ct = x_ct / D_t,
    rescaled to geometric mean 1 within the person. The offset is then D_t * s_t.
    The median over thousands of abundant shared clones is robust to a minority of
    clones that really change; rare clones (whose counts depend strongly on depth and
    capture) are not used.

    Returns one row per (patient, day): D_t, n_ref_clones, size_factor.
    """
    _require(df, ['patient', 'day', 'clono', count_col, depth_col])
    out = []
    for p, g in df.groupby('patient', observed=True):
        days = np.sort(g['day'].unique())
        D = g.groupby('day', observed=True)[depth_col].first().reindex(days).to_numpy(float)
        X = (g.pivot_table(index='clono', columns='day', values=count_col, aggfunc='sum',
                           fill_value=0, observed=True)
               .reindex(columns=days, fill_value=0).to_numpy(float))
        F = X / D[None, :]
        ref = (X >= 1).all(axis=1) & (F.mean(axis=1) >= min_freq)
        if ref.sum() < 100:
            warnings.warn(f"{p}: only {int(ref.sum())} reference clones for size factors")
        if ref.sum() == 0:
            sf = np.ones(len(days))
        else:
            logF = np.log(F[ref])
            sf = np.exp(np.median(logF - logF.mean(axis=1, keepdims=True), axis=0))
            sf = sf / np.exp(np.mean(np.log(sf)))
        out.append(pd.DataFrame({'patient': p, 'day': days, depth_col: D,
                                 'n_ref_clones': int(ref.sum()), 'size_factor': sf}))
    return pd.concat(out, ignore_index=True)


def attach_size_factor_offset(df: pd.DataFrame,
                              count_col: str = 'count',
                              depth_col: str = 'D_t',
                              min_freq: float = 1e-5,
                              out_col: str = 'lib') -> pd.DataFrame:
    """Attach the GLM offset lib = D_t * size_factor (see ``size_factors``).

    Donors and patients must be built with the same call.
    """
    sf = size_factors(df, count_col=count_col, depth_col=depth_col, min_freq=min_freq)
    key = ['patient', 'day']
    d = df.drop(columns=['size_factor'], errors='ignore')
    d = d.merge(sf[key + ['size_factor']].astype({'patient': df['patient'].dtype}),
                 on=key, how='left')
    if d['size_factor'].isna().any():
        raise ValueError("size factor missing for some samples")
    d[out_col] = d[depth_col].astype(float) * d['size_factor']
    return d


# ---- TMM (kept for comparison with the size factors) ----

def tmm_normalize(
    df: pd.DataFrame,
    trim_m: float = 0.3,
    trim_a: float = 0.05,
    factor_col: str = "tmm_factor",
    lib_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Compute TMM (Trimmed Mean of M-values) normalization factors within each
    patient, using that patient's timepoints as the set of samples.

    Each timepoint's factor is computed relative to a reference timepoint
    (the one whose library size is closest to the patient's mean). The
    reference timepoint gets factor = 1.0.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format DataFrame with columns: patient, day, clono, count
        (plus `lib_col` if given).
    trim_m : float
        Fraction trimmed from each tail of the M-value distribution. Default 0.3.
    trim_a : float
        Fraction trimmed from each tail of the A-value distribution. Default 0.05.
    factor_col : str
        Name of the output column holding the raw TMM factor.
    lib_col : str, optional
        Column holding each sample's library size (constant within a
        (patient, day) sample), e.g. 'D_t', the true pre-filter depth.
        If None, library size is the sum of the counts present, which for
        SEQTR data is the POST-filter sum and understates depth by 3.5-12.5%.

    Returns
    -------
    pd.DataFrame
        Copy of the input with `factor_col` added: the raw per-(patient, day)
        multiplicative correction (centred near 1). Use it as
        lib = D_t * factor (see attach_offset); never divide counts by it.
    """
    result = df.copy()
    result[factor_col] = np.nan

    if lib_col is not None:
        if lib_col not in result.columns:
            raise KeyError(f"lib_col '{lib_col}' not in DataFrame")
        n_unique = result.groupby(["patient", "day"])[lib_col].nunique()
        if (n_unique > 1).any():
            raise ValueError(f"'{lib_col}' is not constant within (patient, day) samples")

    for patient, patient_df in result.groupby("patient"):
        pivot = patient_df.pivot_table(
            index="clono", columns="day", values="count",
            aggfunc="sum", fill_value=0
        )

        if lib_col is None:
            lib_sizes = pivot.sum(axis=0)
        else:
            lib_sizes = (patient_df.groupby("day")[lib_col].first()
                         .reindex(pivot.columns).astype(float))
            if lib_sizes.isna().any():
                raise ValueError(f"missing {lib_col} for some days of patient {patient}")

        mean_lib = lib_sizes.mean()
        ref_day = (lib_sizes - mean_lib).abs().idxmin()

        norm_factors = {}
        for day in pivot.columns:
            if day == ref_day:
                norm_factors[day] = 1.0
                continue
            counts_t = pivot[day].values.astype(float)
            counts_ref = pivot[ref_day].values.astype(float)
            lib_t = lib_sizes[day]
            lib_ref = lib_sizes[ref_day]

            keep = (counts_t > 0) & (counts_ref > 0)
            if keep.sum() < 3:
                norm_factors[day] = 1.0
                continue

            ct, cr = counts_t[keep], counts_ref[keep]
            log_t, log_ref = np.log2(ct / lib_t), np.log2(cr / lib_ref)
            m = log_t - log_ref
            a = 0.5 * (log_t + log_ref)

            m_lo, m_hi = np.quantile(m, [trim_m, 1 - trim_m])
            a_lo, a_hi = np.quantile(a, [trim_a, 1 - trim_a])
            trimmed = (m >= m_lo) & (m <= m_hi) & (a >= a_lo) & (a <= a_hi)
            if trimmed.sum() < 3:
                norm_factors[day] = 1.0
                continue

            weights = 1.0 / ct[trimmed] + 1.0 / cr[trimmed]
            norm_factors[day] = 2 ** np.average(m[trimmed], weights=weights)

        for day, factor in norm_factors.items():
            mask = (result["patient"] == patient) & (result["day"] == day)
            result.loc[mask, factor_col] = factor

    return result


def attach_offset(df: pd.DataFrame,
                  depth_col: str = 'D_t',
                  tmm_col: Optional[str] = 'tmm_factor',
                  out_col: str = 'lib') -> pd.DataFrame:
    """Attach the GLM library size: lib = D_t * tmm_factor.

    If ``tmm_col`` is None or absent, lib = D_t (with a warning when absent).
    Donors and patients must be built with the same call, since phi is only
    meaningful relative to the offset it was fitted with.
    """
    _require(df, [depth_col])
    d = df.copy()
    if tmm_col is not None and tmm_col in d.columns:
        d[out_col] = d[depth_col] * d[tmm_col]
    else:
        if tmm_col is not None:
            warnings.warn(f"'{tmm_col}' not found; using {depth_col} alone as the offset.")
        d[out_col] = d[depth_col].astype(float)
    bad = ~np.isfinite(d[out_col]) | (d[out_col] <= 0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows have non-finite or non-positive {out_col}")
    return d
