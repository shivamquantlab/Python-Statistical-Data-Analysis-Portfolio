"""
End-to-End Reproducible Statistical & Quantitative Analysis Pipeline.

Executes all three analytical modules:
1. Distribution Fitting (MLE), Goodness-of-Fit & CLT Convergence
2. Exploratory Data Analysis, Outlier Audit & Frequentist/Bayesian A/B Testing
3. Multivariate OLS Diagnostics, Cross-Validated Regularization & Tail Risk (VaR/CVaR)

Generates 3 publication-quality 300-DPI figures in `figures/` and exports
exact numerical results to `reports/analysis_summary.md` and `reports/metrics.json`.
"""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.generate_datasets import main as generate_all_data
from src.distributions import (
    bootstrap_confidence_interval,
    fit_and_compare_distributions,
    simulate_clt_convergence,
)
from src.eda_utils import (
    bayesian_ab_test,
    compute_vif,
    detect_outliers_iqr_and_mad,
    frequentist_ab_test,
    statistical_profile,
)
from src.modeling import (
    compare_regularized_models,
    compute_var_cvar,
    fit_ols_with_diagnostics,
)

# High-contrast modern slate styling (looks sharp on both dark & light GitHub themes)
PALETTE = {
    "bg": "#0F172A",
    "panel": "#1E293B",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "grid": "#334155",
    "cyan": "#38BDF8",
    "amber": "#F59E0B",
    "coral": "#FB7185",
    "emerald": "#34D399",
    "violet": "#A78BFA",
}

def apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["panel"],
            "axes.edgecolor": PALETTE["grid"],
            "axes.labelcolor": PALETTE["text"],
            "text.color": PALETTE["text"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "grid.color": PALETTE["grid"],
            "grid.alpha": 0.45,
            "legend.facecolor": PALETTE["bg"],
            "legend.edgecolor": PALETTE["grid"],
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def run_pipeline() -> None:
    apply_plot_style()
    data_dir = ROOT / "data"
    fig_dir = ROOT / "figures"
    rep_dir = ROOT / "reports"
    fig_dir.mkdir(exist_ok=True)
    rep_dir.mkdir(exist_ok=True)

    # Ensure datasets exist deterministically
    if not (data_dir / "market_returns.csv").exists():
        generate_all_data()

    mkt = pd.read_csv(data_dir / "market_returns.csv", parse_dates=["date"])
    ab = pd.read_csv(data_dir / "ab_test_experiment.csv")
    energy = pd.read_csv(data_dir / "macro_energy_dataset.csv")

    # =========================================================================
    # MODULE 1: Statistical Distributions, MLE, CLT & Bootstrap
    # =========================================================================
    returns = mkt["equity_log_return"].to_numpy()
    dist_table, dist_params = fit_and_compare_distributions(returns)
    clt_means, clt_summary = simulate_clt_convergence(sample_sizes=[2, 5, 15, 50], n_trials=5000, exp_scale=2.0, seed=42)
    boot_res = bootstrap_confidence_interval(returns, statistic=lambda x: np.mean(x) * 252 * 100, n_bootstrap=5000, seed=42)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel A: Empirical Density vs Normal vs Student-t MLE
    ax = axes[0]
    x_grid = np.linspace(np.percentile(returns, 0.2), np.percentile(returns, 99.8), 400)
    ax.hist(returns, bins=60, density=True, color=PALETTE["cyan"], alpha=0.28, edgecolor="none", label="Empirical Returns")
    ax.plot(x_grid, stats.norm.pdf(x_grid, *dist_params["Normal"]), color=PALETTE["coral"], lw=2.2, ls="--", label="Normal MLE")
    ax.plot(x_grid, stats.t.pdf(x_grid, *dist_params["Student-t"]), color=PALETTE["emerald"], lw=2.5, label=f"Student-t MLE (df={dist_params['Student-t'][0]:.2f})")
    ax.set_title("MLE Distribution Fit: Fat-Tailed Returns")
    ax.set_xlabel("Daily Log-Return")
    ax.set_ylabel("Density")
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel B: CLT Convergence from Exponential(scale=2)
    ax = axes[1]
    colors_clt = [PALETTE["coral"], PALETTE["amber"], PALETTE["violet"], PALETTE["emerald"]]
    for n_val, col in zip([2, 5, 15, 50], colors_clt):
        sns.kdeplot(clt_means[n_val], ax=ax, lw=2.2, color=col, label=f"n = {n_val} (skew={clt_summary.loc[clt_summary['sample_size_n']==n_val, 'skewness'].values[0]:.2f})")
    ax.axvline(2.0, color=PALETTE["text"], ls=":", lw=1.3, alpha=0.8)
    ax.set_xlim(0.2, 5.0)
    ax.set_title("Central Limit Theorem: Exponential(λ=0.5)")
    ax.set_xlabel("Sample Mean")
    ax.set_ylabel("Density")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    # Panel C: Bootstrap Sampling Distribution of Annualized Return (%)
    ax = axes[2]
    ax.hist(boot_res["distribution"], bins=45, color=PALETTE["violet"], alpha=0.55, edgecolor="none")
    ax.axvline(boot_res["observed_statistic"], color=PALETTE["text"], lw=2.2, label=f"Observed: {boot_res['observed_statistic']:.2f}%")
    ax.axvline(boot_res["ci_lower"], color=PALETTE["amber"], lw=2.0, ls="--", label=f"95% CI: [{boot_res['ci_lower']:.2f}%, {boot_res['ci_upper']:.2f}%]")
    ax.axvline(boot_res["ci_upper"], color=PALETTE["amber"], lw=2.0, ls="--")
    ax.set_title("Non-Parametric Bootstrap (B=5,000)")
    ax.set_xlabel("Annualized Mean Return (%)")
    ax.set_ylabel("Frequency")
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Module 1 — Statistical Distributions, CLT Convergence & Bootstrap Inference", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_distribution_fit_and_clt.png", dpi=300, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)

    # =========================================================================
    # MODULE 2: EDA, Outliers, Multicollinearity & Frequentist/Bayesian A/B Test
    # =========================================================================
    ab_profile = statistical_profile(ab)
    outlier_audit = detect_outliers_iqr_and_mad(ab["session_duration_sec"])
    freq_ab = frequentist_ab_test(ab)
    bayes_ab = bayesian_ab_test(ab, n_draws=100_000, seed=42)

    energy_features = [
        "gdp_index",
        "industrial_output",
        "temp_deviation_sq",
        "renewable_share_pct",
        "electricity_price_usd",
        "urbanization_pct",
    ]
    vif_table = compute_vif(energy, energy_features)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel A: Bayesian Beta Posteriors for Conversion Rate
    ax = axes[0]
    sns.kdeplot(bayes_ab["samples_control"] * 100, ax=ax, fill=True, color=PALETTE["coral"], alpha=0.35, lw=2.2, label=f"Control ({freq_ab['control_conv_rate']*100:.2f}%)")
    sns.kdeplot(bayes_ab["samples_treatment"] * 100, ax=ax, fill=True, color=PALETTE["emerald"], alpha=0.35, lw=2.2, label=f"Treatment ({freq_ab['treatment_conv_rate']*100:.2f}%)")
    ax.set_title(f"Bayesian A/B Posterior | P(B > A) = {bayes_ab['prob_treatment_beats_control']*100:.2f}%")
    ax.set_xlabel("Conversion Rate (%)")
    ax.set_ylabel("Posterior Density")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    # Panel B: Segment-wise Conversion Lift (Device x Group)
    ax = axes[1]
    seg = ab.groupby(["device", "group"])["converted"].mean().unstack() * 100
    x_pos = np.arange(len(seg.index))
    width = 0.35
    ax.bar(x_pos - width / 2, seg["control"], width, color=PALETTE["coral"], alpha=0.85, label="Control")
    ax.bar(x_pos + width / 2, seg["treatment"], width, color=PALETTE["emerald"], alpha=0.85, label="Treatment")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([d.title() for d in seg.index])
    ax.set_title("Conversion Rate by Device Segment")
    ax.set_ylabel("Conversion Rate (%)")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8.5)

    # Panel C: Feature Correlation Matrix (Macro Energy Dataset)
    ax = axes[2]
    corr = energy[energy_features + ["energy_demand_mwh"]].corr()
    short_names = ["GDP", "IndOut", "Temp²", "Renew%", "Price", "Urban%", "Demand"]
    sns.heatmap(
        corr,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        xticklabels=short_names,
        yticklabels=short_names,
        cbar=False,
        annot_kws={"size": 8},
    )
    ax.set_title("Multivariate Correlation Structure (Energy)")

    fig.suptitle("Module 2 — Exploratory Data Analysis & Frequentist / Bayesian A/B Testing", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_eda_and_bayesian_ab_test.png", dpi=300, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)

    # =========================================================================
    # MODULE 3: Quantitative Modeling, OLS Diagnostics, Regularization & VaR/CVaR
    # =========================================================================
    ols_res = fit_ols_with_diagnostics(energy, energy_features, "energy_demand_mwh")
    reg_bench = compare_regularized_models(energy, energy_features, "energy_demand_mwh", seed=42)
    var_table = compute_var_cvar(returns, alpha=0.05, n_mc=100_000, seed=42)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel A: OLS Residuals vs Fitted (Heteroscedasticity Check)
    ax = axes[0]
    ax.scatter(ols_res["fitted_values"], ols_res["residuals"], s=18, alpha=0.6, color=PALETTE["cyan"], edgecolors="none")
    ax.axhline(0.0, color=PALETTE["coral"], ls="--", lw=1.8)
    ax.set_title(f"OLS Residuals vs Fitted (R²={ols_res['r2']:.4f})")
    ax.set_xlabel("Fitted Energy Demand (MWh)")
    ax.set_ylabel("Residual (MWh)")
    ax.grid(True)

    # Panel B: Normal Q-Q Plot of Residuals
    ax = axes[1]
    (osm, osr), (slope, intercept, _) = stats.probplot(ols_res["residuals"], dist="norm")
    ax.scatter(osm, osr, s=18, alpha=0.65, color=PALETTE["violet"], edgecolors="none", label="Residuals")
    ax.plot(osm, slope * osm + intercept, color=PALETTE["amber"], lw=2.0, label=f"Normal Ref (SW p={ols_res['shapiro_p_value']:.3f})")
    ax.set_title("Residual Normality Q-Q Diagnostic")
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Ordered Residuals")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    # Panel C: 95% VaR & CVaR Comparison Across Risk Models
    ax = axes[2]
    labels = ["Historical", "Normal", "Student-t", "MC (t)"]
    x_pos = np.arange(len(labels))
    w = 0.36
    ax.bar(x_pos - w / 2, var_table["var_95_pct"], w, color=PALETTE["amber"], alpha=0.9, label="95% VaR (%)")
    ax.bar(x_pos + w / 2, var_table["cvar_95_pct"], w, color=PALETTE["coral"], alpha=0.9, label="95% CVaR / ES (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_title("1-Day Tail Risk: VaR vs Expected Shortfall")
    ax.set_ylabel("Daily Loss Magnitude (%)")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8.5)

    fig.suptitle("Module 3 — Econometric Diagnostics, Regularization & Financial Tail Risk", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "03_regression_diagnostics_and_var.png", dpi=300, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)

    # =========================================================================
    # EXPORT STRUCTURED SUMMARY REPORT & METRICS JSON
    # =========================================================================
    metrics_payload = {
        "distributions_table": dist_table.to_dict(orient="records"),
        "clt_summary": clt_summary.to_dict(orient="records"),
        "bootstrap_annualized_return": {
            "observed_pct": round(boot_res["observed_statistic"], 4),
            "se_pct": round(boot_res["bootstrap_se"], 4),
            "ci_95_pct": [round(boot_res["ci_lower"], 4), round(boot_res["ci_upper"], 4)],
        },
        "ab_outlier_audit": outlier_audit,
        "frequentist_ab": freq_ab,
        "bayesian_ab": {
            "prob_treatment_beats_control": bayes_ab["prob_treatment_beats_control"],
            "expected_lift": bayes_ab["expected_lift"],
            "lift_95_credible_interval": list(bayes_ab["lift_95_credible_interval"]),
            "expected_loss_if_shipped": bayes_ab["expected_loss_if_shipped"],
        },
        "vif_table": vif_table.to_dict(orient="records"),
        "ols_diagnostics": {
            "r2": ols_res["r2"],
            "adj_r2": ols_res["adj_r2"],
            "shapiro_p_value": ols_res["shapiro_p_value"],
            "breusch_pagan_p_value": ols_res["breusch_pagan_p_value"],
            "durbin_watson": ols_res["durbin_watson"],
            "influential_obs_count": ols_res["influential_obs_count"],
        },
        "regularization_benchmark": reg_bench.to_dict(orient="records"),
        "var_cvar_table": var_table.to_dict(orient="records"),
    }

    with open(rep_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    report_md = f"""# Automated Quantitative Analysis Summary

This report is deterministically generated by `scripts/run_all_analyses.py`.

## 1. Distribution Fitting (MLE) — Daily Equity Log-Returns (`n = {len(returns)}`)

{dist_table.to_markdown(index=False)}

- **Bootstrap Annualized Return (B = 5,000):** `{boot_res["observed_statistic"]:.2f}%` (SE: `{boot_res["bootstrap_se"]:.2f}%`, 95% CI: `[{boot_res["ci_lower"]:.2f}%, {boot_res["ci_upper"]:.2f}%]`)

### Central Limit Theorem Convergence (`Exponential(scale=2.0)`, 5,000 trials)

{clt_summary.to_markdown(index=False)}

## 2. Exploratory Data Analysis & A/B Experiment (`n = {len(ab)}`)

- **Session Duration Outlier Audit:** Tukey IQR flagged `{outlier_audit["iqr_outliers"]}` ({outlier_audit["iqr_outlier_pct"]}%) points; Robust Modified Z-Score (MAD) flagged `{outlier_audit["mad_outliers"]}` ({outlier_audit["mad_outlier_pct"]}%) extreme anomalies.
- **Frequentist Two-Proportion Z-Test:** Control `{freq_ab["control_conv_rate"]*100:.2f}%` vs. Treatment `{freq_ab["treatment_conv_rate"]*100:.2f}%` | Absolute Lift: `+{freq_ab["absolute_lift"]*100:.2f} pp` (`+{freq_ab["relative_lift_pct"]:.2f}%` relative) | `Z = {freq_ab["z_statistic"]:.3f}`, `p = {freq_ab["z_p_value"]:.6f}`.
- **Bayesian Beta-Binomial Posterior:** `P(Treatment > Control) = {bayes_ab["prob_treatment_beats_control"]*100:.3f}%` | 95% Credible Interval for Lift: `[{bayes_ab["lift_95_credible_interval"][0]*100:.2f} pp, {bayes_ab["lift_95_credible_interval"][1]*100:.2f} pp]` | Expected Loss if Shipped: `{bayes_ab["expected_loss_if_shipped"]:.6f}`.

### Variance Inflation Factors (Macro Energy Features)

{vif_table.to_markdown(index=False)}

## 3. Quantitative Modeling & Tail-Risk Estimation

### OLS Regression Diagnostics (`energy_demand_mwh`, `n = {len(energy)}`)
- **$R^2$ / Adjusted $R^2$:** `{ols_res["r2"]:.5f}` / `{ols_res["adj_r2"]:.5f}`
- **Shapiro-Wilk Residual Normality:** `W = {ols_res["shapiro_stat"]:.5f}`, `p = {ols_res["shapiro_p_value"]:.5f}`
- **Breusch-Pagan Heteroscedasticity:** `p = {ols_res["breusch_pagan_p_value"]:.5f}` (justifies HC3 robust standard errors)
- **Durbin-Watson Autocorrelation:** `{ols_res["durbin_watson"]:.4f}`
- **Influential Observations (Cook's D > 4/n):** `{ols_res["influential_obs_count"]}`

### Regularized Model Comparison (5-Fold CV + 20% Holdout)

{reg_bench.to_markdown(index=False)}

### 1-Day 95% Value at Risk (VaR) & Expected Shortfall (CVaR)

{var_table.to_markdown(index=False)}
"""
    with open(rep_dir / "analysis_summary.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    print("Pipeline completed successfully. Figures and summary report saved.")


if __name__ == "__main__":
    run_pipeline()
