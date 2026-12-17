"""
tcr_pipeline.model — NB trajectory model, rebuilt in stages.

counts     (B) NB / positive-truncated NB log-pmf and eta-derivatives
detection  (C) TruncatedOnly, Hurdle (with P(K >= k_min) conditioning)
likelihood     complete per-clone likelihood = counts + detection
solver     (A) one damped-Newton solver for any design; time_design helpers
dispersion (D) common / binned / trended phi (orthogonalized Cox-Reid), hurdle (a, b) fit
simulate       synthetic data from the model (tests, calibration)
lrt        (E) trend / step LR tests, Cauchy combination, BH, donor phi pooling
calibration(F) recovery of the dispersion fit by simulation; trend bias correction (more to come: LODO)
Stages to come: reporting (G).
"""

from tcr_pipeline.model import counts, detection, likelihood, solver, dispersion, simulate, lrt, calibration
from tcr_pipeline.model.detection import TruncatedOnly, Hurdle
from tcr_pipeline.model.likelihood import CloneLikelihood
from tcr_pipeline.model.solver import fit, time_design, FitResult
from tcr_pipeline.model.dispersion import fit_dispersion, DispersionFit
