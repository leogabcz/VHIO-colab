"""
tcr_pipeline
============
Data layer of the TCR trajectory pipeline: loading, handling and sample QC.
The NB noise model and trajectory tests are being rebuilt; until then they live in the notebooks.

Modules
-------
data_io        : dataset/group/subject layout, loaders (long format: patient, day, clono, count, D_t, freq),
                 per-sample QC (sample_qc, drop_failed_samples)
normalization  : per-sample size factors (median of ratios) and the depth offset lib = D_t * size_factor
utils          : missing-timepoint summaries, grid completion, count_matrix (model input), label helper
"""

from tcr_pipeline import data_io, normalization, utils, model
