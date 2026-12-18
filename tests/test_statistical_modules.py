"""
Automated Verification Suite for Statistical & Quantitative Modeling Modules.
Run via either:
    python -m unittest discover -s tests -v
or:
    pytest -v
"""

import unittest
import numpy as np

from data.generate_datasets import (
    generate_ab_test_data,
    generate_macro_energy_data,
    generate_market_returns,
)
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
)
from src.modeling import (
    compare_regularized_models,
    compute_var_cvar,
    fit_ols_with_diagnostics,
)


class TestStatisticalPortfolio(unittest.TestCase):
    def test_student_t_beats_normal_on_fat_tailed_returns(self):
        df = generate_market_returns(n_days=1500, seed=42)
        results, _ = fit_and_compare_distributions(df["equity_log_return"])
        aic_map = dict(zip(results["distribution"], results["aic"]))
        self.assertEqual(results.iloc[0]["distribution"], "Student-t")
        self.assertLess(aic_map["Student-t"], aic_map["Normal"] - 100.0)

    def test_clt_reduces_skewness_and_matches_theoretical_se(self):
        _, summary = simulate_clt_convergence(sample_sizes=[2, 50], n_trials=4000, exp_scale=2.0, seed=7)
        skew_n2 = summary.loc[summary["sample_size_n"] == 2, "skewness"].values[0]
        skew_n50 = summary.loc[summary["sample_size_n"] == 50, "skewness"].values[0]
        self.assertLess(skew_n50, skew_n2 * 0.35)
        emp_se_50 = summary.loc[summary["sample_size_n"] == 50, "empirical_se"].values[0]
        theo_se_50 = summary.loc[summary["sample_size_n"] == 50, "theoretical_se"].values[0]
        self.assertTrue(np.isclose(emp_se_50, theo_se_50, rtol=0.06))

    def test_bootstrap_ci_contains_true_mean(self):
        rng = np.random.default_rng(123)
        sample = rng.normal(loc=10.0, scale=2.0, size=500)
        res = bootstrap_confidence_interval(sample, statistic=np.mean, n_bootstrap=2000, seed=123)
        self.assertLess(res["ci_lower"], 10.0)
        self.assertGreater(res["ci_upper"], 10.0)

    def test_ab_testing_detects_positive_treatment_lift(self):
        df = generate_ab_test_data(n_users=6000, seed=101)
        freq = frequentist_ab_test(df)
        bayes = bayesian_ab_test(df, n_draws=30_000, seed=42)
        self.assertGreater(freq["absolute_lift"], 0)
        self.assertLess(freq["z_p_value"], 0.05)
        self.assertGreater(bayes["prob_treatment_beats_control"], 0.95)

    def test_vif_flags_collinear_features_and_outliers_detected(self):
        energy_df = generate_macro_energy_data(n_samples=400, seed=2026)
        vif_df = compute_vif(energy_df, ["gdp_index", "industrial_output", "renewable_share_pct"])
        top_vif = vif_df.iloc[0]["vif"]
        self.assertGreater(top_vif, 3.0)

        ab_df = generate_ab_test_data(n_users=2000, seed=101)
        outliers = detect_outliers_iqr_and_mad(ab_df["session_duration_sec"])
        self.assertGreater(outliers["iqr_outliers"], 0)
        self.assertGreater(outliers["mad_outliers"], 0)

    def test_ols_diagnostics_regularization_and_var_ordering(self):
        energy_df = generate_macro_energy_data(n_samples=500, seed=2026)
        features = [
            "gdp_index",
            "industrial_output",
            "temp_deviation_sq",
            "renewable_share_pct",
            "electricity_price_usd",
            "urbanization_pct",
        ]
        ols = fit_ols_with_diagnostics(energy_df, features, "energy_demand_mwh")
        self.assertGreater(ols["r2"], 0.85)

        bench = compare_regularized_models(energy_df, features, "energy_demand_mwh")
        self.assertEqual(len(bench), 4)
        self.assertTrue((bench["test_r2"] > 0.80).all())

        mkt = generate_market_returns(n_days=1000, seed=42)
        risk_df = compute_var_cvar(mkt["equity_log_return"].to_numpy(), alpha=0.05)
        self.assertTrue((risk_df["cvar_95_pct"] > risk_df["var_95_pct"]).all())


if __name__ == "__main__":
    unittest.main()
