"""
utils.py

Helpers for long-format count tables (patient, day, clono, count).
"""

import pandas as pd


def short(p):
    """Short subject label for tables and plots (drops the _SEQTR / _ReSeq suffixes)."""
    return str(p).replace('_SEQTR', '').replace('_ReSeq', '')


def count_nan_trajectories(
    df,
    fmt: str = 'long',
    n_timepoints: int = None,
) -> pd.DataFrame:
    """
    For each clonotype, count missing timepoints and flag whether any are missing.

    Parameters
    ----------
    df : pd.DataFrame or dict[str, pd.DataFrame]
        Long-format: single DataFrame with columns patient, day, clono, count.
        Wide-format: dict of {patient: DataFrame} as returned by long_df_to_wide,
                     where rows=clonotypes, columns=days, NaN=missing.
    fmt : str
        'long' or 'wide'.
    n_timepoints : int, optional
        Long fmt only. Total timepoints per patient. If None, inferred per patient
        from df['day'].nunique(). Pass explicitly if the DataFrame may be
        pre-filtered and some timepoints are globally absent.

    Returns
    -------
    pd.DataFrame
        One row per (patient, clono) with columns:
            patient, clono, n_timepoints, n_nan, has_nan
    """
    if fmt == 'wide':
        frames = []
        for patient, wide in df.items():
            day_cols = [c for c in wide.columns]
            result = pd.DataFrame({'patient': patient, 'clono': wide.index})
            result['n_timepoints'] = len(day_cols)
            result['n_nan'] = wide.isna().sum(axis=1).values
            result['has_nan'] = result['n_nan'] > 0
            frames.append(result)
        return pd.concat(frames, ignore_index=True)[['patient', 'clono', 'n_timepoints', 'n_nan', 'has_nan']]

    if fmt == 'long':
        if n_timepoints is None:
            n_timepoints_per_patient = (
                df.groupby('patient')['day']
                .nunique()
                .rename('n_timepoints')
            )
        observed = (
            df.groupby(['patient', 'clono'])['day']
            .nunique()
            .rename('n_observed')
            .reset_index()
        )
        if n_timepoints is None:
            observed = observed.join(n_timepoints_per_patient, on='patient')
        else:
            observed['n_timepoints'] = n_timepoints
        observed['n_nan'] = observed['n_timepoints'] - observed['n_observed']
        observed['has_nan'] = observed['n_nan'] > 0
        return observed[['patient', 'clono', 'n_timepoints', 'n_nan', 'has_nan']]

    raise ValueError(f"fmt must be 'long' or 'wide', got '{fmt}'")

def summarize_nan_trajectories(
    df: pd.DataFrame,
    patient_col: str = "patient",
    clono_col: str = "clono",
    day_col: str = "day",
    count_col: str = "count",
) -> pd.DataFrame:
    """
    Summarize NaN trajectory counts across all patients in a long-format DataFrame.

    For each patient, reports the number of timepoints observed, total clonotype
    count, and the number/percentage of clonotypes missing 1, 2, 3, ... timepoints.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format DataFrame with columns: patient, day, clono, count.
        Can be the full healthy_df or any multi-patient long-format slice.
        NaNs in count_col are treated as missing observations.
    patient_col, clono_col, day_col, count_col : str
        Column name overrides.

    Returns
    -------
    pd.DataFrame
        One row per (patient, n_missing) combination, with columns:
            patient         : donor/patient identifier
            n_timepoints    : total timepoints for that patient (days observed)
            n_clonotypes    : total clonotypes for that patient
            n_missing       : number of missing timepoints (0, 1, 2, ...)
            n_clono         : number of clonotypes with exactly that many missing
            pct_clono       : percentage of clonotypes (out of n_clonotypes)
    """
    records = []

    for patient, pdf in df.groupby(patient_col):
        days = pdf[day_col].nunique()
        n_clono_total = pdf[clono_col].nunique()

        # Pivot to clono x day to detect structural absences as well as NaN counts
        pivot = pdf.pivot_table(
            index=clono_col,
            columns=day_col,
            values=count_col,
            aggfunc="first",   # one count per (clono, day) expected
        )

        # Each row: count NaN cells (absent or explicitly NaN)
        nan_counts = pivot.isna().sum(axis=1)  # Series: clono -> n_missing

        # Distribution over n_missing values
        dist = nan_counts.value_counts().sort_index()

        for n_missing, n_clono in dist.items():
            records.append({
                patient_col:     patient,
                "n_timepoints":  days,
                "n_clonotypes":  n_clono_total,
                "n_missing":     int(n_missing),
                "n_clono":       int(n_clono),
                "pct_clono":     round(100 * n_clono / n_clono_total, 2),
            })

    return pd.DataFrame(records).rename(columns={patient_col: patient_col})

def grid_complete(df, count_col='count'):
    """Every (day, clono) of each person, absent rows filled with count 0 (other columns dropped)."""
    frames = []
    for patient, g in df.groupby('patient'):
        days = g['day'].unique()
        clonos = g['clono'].unique()
        full_idx = pd.MultiIndex.from_product([[patient], days, clonos],
                                               names=['patient', 'day', 'clono'])
        g_full = (g.set_index(['patient', 'day', 'clono'])[count_col]
                    .reindex(full_idx, fill_value=0)
                    .reset_index())
        frames.append(g_full)
    return pd.concat(frames, ignore_index=True)

def count_matrix(df, subject, count_col='count', lib_col='lib', min_detect=1):
    """One person's long table as a clones x samples matrix for the model.

    Returns dict with
        X        (C, T) float counts, 0 = not detected
        clono    (C,) clonotype ids
        days     (T,) sampling days (sorted)
        G        geometric mean of the per-sample offsets lib_t (the reference depth)
        log_s    (T,) log(lib_t / G), the depth offset of the mean model
    Only clonotypes detected in >= min_detect samples are kept.
    """
    import numpy as np
    d = df[df['patient'].astype(str) == str(subject)]
    X = d.pivot_table(index='clono', columns='day', values=count_col, aggfunc='sum', fill_value=0, observed=True)
    X = X.reindex(columns=sorted(X.columns))
    lib = d.groupby('day', observed=True)[lib_col].first().reindex(X.columns).to_numpy(float)
    Xv = X.to_numpy(float)
    keep = (Xv > 0).sum(1) >= min_detect
    G = float(np.exp(np.log(lib).mean()))
    return dict(X=Xv[keep], clono=X.index.to_numpy()[keep], days=X.columns.to_numpy(), G=G, log_s=np.log(lib / G))
