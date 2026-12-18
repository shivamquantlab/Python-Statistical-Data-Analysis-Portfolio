"""
Python Statistical & Data Analysis Portfolio Package.

Provides modular utilities for:
- Parametric distribution fitting, goodness-of-fit testing, and bootstrap inference
- Exploratory data analysis, robust outlier detection, and A/B hypothesis testing
- Quantitative regression diagnostics, regularized modeling, and tail-risk estimation
"""

from .distributions import (
    fit_and_compare_distributions,
    simulate_clt_convergence,
    bootstrap_confidence_interval,
)
from .eda_utils import (
    statistical_profile,
    detect_outliers_iqr_and_mad,
    compute_vif,
    frequentist_ab_test,
    bayesian_ab_test,
)
from .modeling import (
    fit_ols_with_diagnostics,
    compare_regularized_models,
    compute_var_cvar,
)

__all__ = [
    "fit_and_compare_distributions",
    "simulate_clt_convergence",
    "bootstrap_confidence_interval",
    "statistical_profile",
    "detect_outliers_iqr_and_mad",
    "compute_vif",
    "frequentist_ab_test",
    "bayesian_ab_test",
    "fit_ols_with_diagnostics",
    "compare_regularized_models",
    "compute_var_cvar",
]
