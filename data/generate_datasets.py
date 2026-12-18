"""
Deterministic Synthetic Dataset Generator for Reproducible Statistical Analysis.

Generates three structured datasets designed to mirror real-world quantitative challenges:
1. market_returns.csv: Daily multi-asset log-returns with fat tails (Student-t innovations)
   and GARCH(1,1)-style volatility clustering.
2. ab_test_experiment.csv: Digital product A/B experiment with user segments, conversion
   outcomes, session duration, and right-skewed revenue (Log-Normal).
3. macro_energy_dataset.csv: Multivariate industrial/regional energy demand dataset with
   controlled multicollinearity, nonlinear temperature effects, and mild heteroscedasticity.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_market_returns(n_days: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Simulate daily log-returns with volatility clustering and heavy tails."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2020-01-02", periods=n_days)

    # GARCH(1,1) conditional variance process with Student-t(df=5) standardized shocks
    omega, alpha, beta = 1.5e-6, 0.085, 0.895
    df_t = 5.0
    scale_std = np.sqrt((df_t - 2.0) / df_t)

    sigma2 = np.zeros(n_days)
    equity_ret = np.zeros(n_days)
    sigma2[0] = omega / (1.0 - alpha - beta)

    z_equity = rng.standard_t(df=df_t, size=n_days) * scale_std
    z_bond = rng.standard_t(df=8.0, size=n_days) * np.sqrt(6.0 / 8.0)
    z_commodity = rng.standard_t(df=6.0, size=n_days) * np.sqrt(4.0 / 6.0)

    mu_eq = 0.00038
    for t in range(n_days):
        if t > 0:
            sigma2[t] = omega + alpha * (equity_ret[t - 1] - mu_eq) ** 2 + beta * sigma2[t - 1]
        equity_ret[t] = mu_eq + np.sqrt(sigma2[t]) * z_equity[t]

    # Correlated secondary assets
    bond_ret = 0.00012 - 0.18 * equity_ret + 0.0032 * z_bond
    commodity_ret = 0.00022 + 0.35 * equity_ret + 0.0115 * z_commodity

    df = pd.DataFrame(
        {
            "date": dates,
            "equity_log_return": np.round(equity_ret, 6),
            "bond_log_return": np.round(bond_ret, 6),
            "commodity_log_return": np.round(commodity_ret, 6),
            "realized_vol_21d": pd.Series(equity_ret).rolling(21).std().bfill().round(6) * np.sqrt(252),
        }
    )
    return df


def generate_ab_test_data(n_users: int = 8000, seed: int = 101) -> pd.DataFrame:
    """Simulate a two-arm product A/B experiment across device segments."""
    rng = np.random.default_rng(seed)

    groups = rng.choice(["control", "treatment"], size=n_users, p=[0.5, 0.5])
    devices = rng.choice(["mobile", "desktop", "tablet"], size=n_users, p=[0.58, 0.34, 0.08])
    regions = rng.choice(["North", "South", "East", "West"], size=n_users, p=[0.30, 0.25, 0.20, 0.25])

    # Baseline conversion probabilities by device + treatment lift
    base_p = np.where(devices == "desktop", 0.145, np.where(devices == "tablet", 0.118, 0.095))
    lift = np.where(groups == "treatment", 0.0185, 0.0)
    conv_prob = np.clip(base_p + lift, 0.01, 0.95)
    converted = rng.binomial(1, conv_prob)

    # Session duration in seconds (Gamma distributed)
    shape = np.where(groups == "treatment", 3.4, 3.0)
    scale = np.where(devices == "desktop", 75.0, 52.0)
    session_sec = rng.gamma(shape=shape, scale=scale)

    # Order value conditioned on conversion (Log-Normal)
    rev_mu = np.where(groups == "treatment", 3.92, 3.84)
    order_value = np.where(converted == 1, rng.lognormal(mean=rev_mu, sigma=0.55), 0.0)

    # Inject a small fraction of realistic outliers & missingness for EDA demonstration
    outlier_idx = rng.choice(n_users, size=24, replace=False)
    session_sec[outlier_idx] *= rng.uniform(4.5, 8.0, size=24)

    df = pd.DataFrame(
        {
            "user_id": [f"USR_{i:05d}" for i in range(1, n_users + 1)],
            "group": groups,
            "device": devices,
            "region": regions,
            "session_duration_sec": np.round(session_sec, 2),
            "converted": converted,
            "revenue_usd": np.round(order_value, 2),
        }
    )

    # Controlled 1.2% missingness in session_duration_sec
    miss_idx = rng.choice(n_users, size=int(0.012 * n_users), replace=False)
    df.loc[miss_idx, "session_duration_sec"] = np.nan
    return df


def generate_macro_energy_data(n_samples: int = 600, seed: int = 2026) -> pd.DataFrame:
    """Simulate a multivariate industrial energy consumption dataset."""
    rng = np.random.default_rng(seed)

    gdp_index = rng.normal(105.0, 14.0, size=n_samples)
    industrial_output = 0.82 * gdp_index + rng.normal(12.0, 5.5, size=n_samples)  # collinear with GDP
    ambient_temp_c = rng.uniform(-5.0, 40.0, size=n_samples)
    renewable_share = np.clip(rng.beta(2.5, 4.5, size=n_samples) * 100.0, 2.0, 85.0)
    electricity_price = rng.lognormal(mean=2.35, sigma=0.22, size=n_samples)
    urbanization_pct = np.clip(rng.normal(62.0, 12.0, size=n_samples), 20.0, 95.0)

    # Nonlinear U-shaped temperature load (heating + cooling degree effect)
    temp_load = 0.085 * (ambient_temp_c - 19.0) ** 2

    # Mild heteroscedastic noise proportional to industrial scale
    noise_sd = 4.2 + 0.045 * np.maximum(industrial_output - 60.0, 0.0)
    eps = rng.normal(0.0, noise_sd)

    energy_mwh = (
        45.0
        + 1.35 * industrial_output
        + 0.42 * gdp_index
        + temp_load
        - 0.38 * renewable_share
        - 1.65 * electricity_price
        + 0.55 * urbanization_pct
        + eps
    )

    df = pd.DataFrame(
        {
            "gdp_index": np.round(gdp_index, 3),
            "industrial_output": np.round(industrial_output, 3),
            "ambient_temp_c": np.round(ambient_temp_c, 2),
            "temp_deviation_sq": np.round((ambient_temp_c - 19.0) ** 2, 2),
            "renewable_share_pct": np.round(renewable_share, 2),
            "electricity_price_usd": np.round(electricity_price, 2),
            "urbanization_pct": np.round(urbanization_pct, 2),
            "energy_demand_mwh": np.round(energy_mwh, 3),
        }
    )
    return df


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    generate_market_returns().to_csv(out_dir / "market_returns.csv", index=False)
    generate_ab_test_data().to_csv(out_dir / "ab_test_experiment.csv", index=False)
    generate_macro_energy_data().to_csv(out_dir / "macro_energy_dataset.csv", index=False)
    print(f"Generated 3 reproducible datasets in {out_dir}")


if __name__ == "__main__":
    main()
