"""
Statistical Distributions, MLE Fitting, Goodness-of-Fit Testing, and Resampling.
"""

from typing import Callable, Dict, Iterable, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats


CANDIDATE_DISTRIBUTIONS: Dict[str, stats.rv_continuous] = {
    "Normal": stats.norm,
    "Student-t": stats.t,
    "Laplace": stats.laplace,
    "Logistic": stats.logistic,
}


def fit_and_compare_distributions(
    data: Iterable[float],
    candidates: Dict[str, stats.rv_continuous] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, ...]]]:
    """
    Fit candidate continuous probability distributions via Maximum Likelihood Estimation (MLE)
    and evaluate goodness-of-fit using Log-Likelihood, AIC, BIC, and Kolmogorov-Smirnov tests.
    """
    arr = np.asarray(data, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n < 10:
        raise ValueError("Input sample must contain at least 10 valid numeric observations.")

    dists = candidates or CANDIDATE_DISTRIBUTIONS
    rows: List[Dict[str, float | str]] = []
    fitted_params: Dict[str, Tuple[float, ...]] = {}

    for name, dist in dists.items():
        params = dist.fit(arr)
        fitted_params[name] = params
        log_lik = float(np.sum(dist.logpdf(arr, *params)))
        k = len(params)
        aic = 2.0 * k - 2.0 * log_lik
        bic = k * np.log(n) - 2.0 * log_lik
        ks_stat, ks_pval = stats.kstest(arr, dist.cdf, args=params)

        rows.append(
            {
                "distribution": name,
                "num_params": k,
                "log_likelihood": round(log_lik, 3),
                "aic": round(aic, 3),
                "bic": round(bic, 3),
                "ks_statistic": round(float(ks_stat), 5),
                "ks_p_value": round(float(ks_pval), 5),
            }
        )

    results_df = pd.DataFrame(rows).sort_values("aic", ascending=True).reset_index(drop=True)
    return results_df, fitted_params


def simulate_clt_convergence(
    sample_sizes: List[int] | None = None,
    n_trials: int = 5000,
    exp_scale: float = 2.0,
    seed: int = 42,
) -> Tuple[Dict[int, np.ndarray], pd.DataFrame]:
    """
    Demonstrate Central Limit Theorem (CLT) convergence by sampling from a heavily
    right-skewed Exponential(scale=exp_scale) distribution across increasing sample sizes.
    """
    sizes = sample_sizes or [2, 5, 15, 50]
    rng = np.random.default_rng(seed)

    means_by_n: Dict[int, np.ndarray] = {}
    summary_rows: List[Dict[str, float | int]] = []

    for n in sizes:
        samples = rng.exponential(scale=exp_scale, size=(n_trials, n))
        sample_means = samples.mean(axis=1)
        means_by_n[n] = sample_means

        theo_se = exp_scale / np.sqrt(n)
        emp_se = float(np.std(sample_means, ddof=1))
        jb_stat, jb_pval = stats.jarque_bera(sample_means)

        summary_rows.append(
            {
                "sample_size_n": n,
                "empirical_mean": round(float(np.mean(sample_means)), 4),
                "theoretical_mean": round(exp_scale, 4),
                "empirical_se": round(emp_se, 4),
                "theoretical_se": round(theo_se, 4),
                "skewness": round(float(stats.skew(sample_means)), 4),
                "excess_kurtosis": round(float(stats.kurtosis(sample_means)), 4),
                "jarque_bera_p": round(float(jb_pval), 5),
            }
        )

    return means_by_n, pd.DataFrame(summary_rows)


def bootstrap_confidence_interval(
    data: Iterable[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_bootstrap: int = 5000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, float | np.ndarray]:
    """
    Compute non-parametric percentile and basic bootstrap confidence intervals for an
    arbitrary sample statistic.
    """
    arr = np.asarray(data, dtype=float)
    arr = arr[~np.isnan(arr)]
    rng = np.random.default_rng(seed)

    observed = float(statistic(arr))
    indices = rng.integers(0, len(arr), size=(n_bootstrap, len(arr)))
    boot_stats = np.array([statistic(arr[idx]) for idx in indices], dtype=float)

    alpha = 1.0 - confidence
    ci_low, ci_high = np.percentile(boot_stats, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)])
    boot_se = float(np.std(boot_stats, ddof=1))

    return {
        "observed_statistic": observed,
        "bootstrap_se": boot_se,
        "ci_lower": float(ci_low),
        "ci_upper": float(ci_high),
        "confidence_level": confidence,
        "distribution": boot_stats,
    }
