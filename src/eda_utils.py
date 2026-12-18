"""
Exploratory Data Analysis (EDA), Robust Outlier Diagnostics, Multicollinearity,
and Frequentist / Bayesian A/B Testing Utilities.
"""

from typing import Dict, List
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import proportions_ztest


def statistical_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Return a comprehensive numerical summary table including higher moments and missingness."""
    numeric_df = df.select_dtypes(include=[np.number])
    rows: List[Dict[str, float | int | str]] = []

    for col in numeric_df.columns:
        series = numeric_df[col]
        valid = series.dropna()
        rows.append(
            {
                "feature": col,
                "count": int(valid.count()),
                "missing_pct": round(float(series.isna().mean() * 100.0), 2),
                "mean": round(float(valid.mean()), 4),
                "std": round(float(valid.std(ddof=1)), 4),
                "median": round(float(valid.median()), 4),
                "iqr": round(float(valid.quantile(0.75) - valid.quantile(0.25)), 4),
                "skewness": round(float(stats.skew(valid)), 4),
                "excess_kurtosis": round(float(stats.kurtosis(valid)), 4),
                "min": round(float(valid.min()), 4),
                "max": round(float(valid.max()), 4),
            }
        )
    return pd.DataFrame(rows)


def detect_outliers_iqr_and_mad(
    series: pd.Series,
    iqr_multiplier: float = 1.5,
    mad_threshold: float = 3.5,
) -> Dict[str, float | int]:
    """
    Compare classical Tukey IQR fencing against robust Modified Z-Score (MAD)
    outlier detection on a numeric series.
    """
    valid = series.dropna().to_numpy(dtype=float)
    q1, q3 = np.percentile(valid, [25.0, 75.0])
    iqr = q3 - q1
    iqr_mask = (valid < (q1 - iqr_multiplier * iqr)) | (valid > (q3 + iqr_multiplier * iqr))

    median = np.median(valid)
    mad = np.median(np.abs(valid - median))
    if mad == 0:
        mod_z = np.zeros_like(valid)
    else:
        mod_z = 0.6745 * (valid - median) / mad
    mad_mask = np.abs(mod_z) > mad_threshold

    return {
        "n_valid": int(len(valid)),
        "iqr_outliers": int(iqr_mask.sum()),
        "iqr_outlier_pct": round(float(iqr_mask.mean() * 100.0), 2),
        "mad_outliers": int(mad_mask.sum()),
        "mad_outlier_pct": round(float(mad_mask.mean() * 100.0), 2),
        "overlap_count": int((iqr_mask & mad_mask).sum()),
    }


def compute_vif(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Calculate Variance Inflation Factors (VIF) to quantify feature multicollinearity."""
    X = df[feature_cols].dropna().copy()
    X_with_const = X.assign(_const=1.0)
    vif_rows = []
    for i, col in enumerate(feature_cols):
        vif_val = variance_inflation_factor(X_with_const.values, i)
        vif_rows.append({"feature": col, "vif": round(float(vif_val), 3)})
    return pd.DataFrame(vif_rows).sort_values("vif", ascending=False).reset_index(drop=True)


def frequentist_ab_test(df: pd.DataFrame) -> Dict[str, float]:
    """
    Conduct frequentist hypothesis tests on conversion rate (Two-Proportion Z-test)
    and revenue per user (Welch's t-test and non-parametric Mann-Whitney U test).
    """
    ctrl = df[df["group"] == "control"]
    trt = df[df["group"] == "treatment"]

    n_c, n_t = len(ctrl), len(trt)
    conv_c, conv_t = int(ctrl["converted"].sum()), int(trt["converted"].sum())
    rate_c, rate_t = conv_c / n_c, conv_t / n_t

    z_stat, z_pval = proportions_ztest([conv_t, conv_c], [n_t, n_c])

    # Revenue per user (Welch's t-test + Mann-Whitney U)
    rev_c = ctrl["revenue_usd"].to_numpy()
    rev_t = trt["revenue_usd"].to_numpy()
    t_stat, t_pval = stats.ttest_ind(rev_t, rev_c, equal_var=False)
    u_stat, u_pval = stats.mannwhitneyu(rev_t, rev_c, alternative="two-sided")

    # 95% Wald CI for absolute conversion lift
    lift = rate_t - rate_c
    se_diff = np.sqrt(rate_c * (1 - rate_c) / n_c + rate_t * (1 - rate_t) / n_t)
    ci_low, ci_high = lift - 1.96 * se_diff, lift + 1.96 * se_diff

    return {
        "control_n": n_c,
        "treatment_n": n_t,
        "control_conv_rate": round(float(rate_c), 5),
        "treatment_conv_rate": round(float(rate_t), 5),
        "absolute_lift": round(float(lift), 5),
        "relative_lift_pct": round(float((lift / rate_c) * 100.0), 2),
        "lift_ci_95_low": round(float(ci_low), 5),
        "lift_ci_95_high": round(float(ci_high), 5),
        "z_statistic": round(float(z_stat), 4),
        "z_p_value": round(float(z_pval), 6),
        "control_mean_rev": round(float(rev_c.mean()), 4),
        "treatment_mean_rev": round(float(rev_t.mean()), 4),
        "welch_t_stat": round(float(t_stat), 4),
        "welch_p_value": round(float(t_pval), 6),
        "mannwhitney_u_p_value": round(float(u_pval), 6),
    }


def bayesian_ab_test(
    df: pd.DataFrame,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    n_draws: int = 100_000,
    seed: int = 42,
) -> Dict[str, float | np.ndarray]:
    """
    Perform conjugate Beta-Binomial Bayesian inference for conversion rates.
    Computes P(p_treatment > p_control), expected lift, and expected loss.
    """
    ctrl = df[df["group"] == "control"]
    trt = df[df["group"] == "treatment"]

    c_succ, c_fail = int(ctrl["converted"].sum()), int(len(ctrl) - ctrl["converted"].sum())
    t_succ, t_fail = int(trt["converted"].sum()), int(len(trt) - trt["converted"].sum())

    rng = np.random.default_rng(seed)
    post_c = rng.beta(prior_alpha + c_succ, prior_beta + c_fail, size=n_draws)
    post_t = rng.beta(prior_alpha + t_succ, prior_beta + t_fail, size=n_draws)

    diff = post_t - post_c
    prob_t_better = float(np.mean(post_t > post_c))
    expected_loss_choosing_t = float(np.mean(np.maximum(post_c - post_t, 0.0)))
    hdi_low, hdi_high = np.percentile(diff, [2.5, 97.5])

    return {
        "posterior_alpha_control": prior_alpha + c_succ,
        "posterior_beta_control": prior_beta + c_fail,
        "posterior_alpha_treatment": prior_alpha + t_succ,
        "posterior_beta_treatment": prior_beta + t_fail,
        "prob_treatment_beats_control": round(prob_t_better, 5),
        "expected_lift": round(float(np.mean(diff)), 5),
        "lift_95_credible_interval": (round(float(hdi_low), 5), round(float(hdi_high), 5)),
        "expected_loss_if_shipped": round(expected_loss_choosing_t, 6),
        "samples_control": post_c,
        "samples_treatment": post_t,
    }
