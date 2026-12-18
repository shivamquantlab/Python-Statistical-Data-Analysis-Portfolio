"""
Quantitative Modeling: OLS Regression with Classical Diagnostics, Cross-Validated
Regularization (Ridge/Lasso/ElasticNet), and Tail-Risk Modeling (VaR / CVaR).
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson


def fit_ols_with_diagnostics(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
) -> Dict[str, Any]:
    """
    Fit an Ordinary Least Squares model (with HC3 robust standard errors comparison)
    and run residual diagnostics: Shapiro-Wilk, Breusch-Pagan, Durbin-Watson, and Cook's D.
    """
    X = sm.add_constant(df[feature_cols])
    y = df[target_col]

    model = sm.OLS(y, X).fit()
    model_hc3 = model.get_robustcov_results(cov_type="HC3")

    residuals = model.resid.to_numpy()
    fitted = model.fittedvalues.to_numpy()

    shapiro_stat, shapiro_p = stats.shapiro(residuals)
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(residuals, model.model.exog)
    dw_stat = float(durbin_watson(residuals))

    influence = model.get_influence()
    cooks_d = influence.cooks_distance[0]
    n_influential = int(np.sum(cooks_d > (4.0 / len(df))))

    coef_table = pd.DataFrame(
        {
            "feature": X.columns,
            "coef": np.round(model.params.values, 4),
            "std_err_ols": np.round(model.bse.values, 4),
            "std_err_hc3": np.round(model_hc3.bse, 4),
            "p_value_hc3": np.round(model_hc3.pvalues, 6),
        }
    )

    return {
        "model": model,
        "coef_table": coef_table,
        "r2": round(float(model.rsquared), 5),
        "adj_r2": round(float(model.rsquared_adj), 5),
        "aic": round(float(model.aic), 3),
        "bic": round(float(model.bic), 3),
        "shapiro_stat": round(float(shapiro_stat), 5),
        "shapiro_p_value": round(float(shapiro_p), 5),
        "breusch_pagan_p_value": round(float(bp_lm_p), 5),
        "durbin_watson": round(dw_stat, 4),
        "influential_obs_count": n_influential,
        "residuals": residuals,
        "fitted_values": fitted,
        "cooks_distance": cooks_d,
    }


def compare_regularized_models(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    test_size: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Benchmark OLS, RidgeCV, LassoCV, and ElasticNetCV using 5-fold cross-validation
    and held-out test-set RMSE, MAE, and R^2.
    """
    X = df[feature_cols].to_numpy()
    y = df[target_col].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)

    alphas = np.logspace(-3, 3, 60)
    models = {
        "OLS": Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
        "Ridge (L2)": Pipeline([("scaler", StandardScaler()), ("reg", RidgeCV(alphas=alphas))]),
        "Lasso (L1)": Pipeline([("scaler", StandardScaler()), ("reg", LassoCV(alphas=alphas, cv=cv, random_state=seed))]),
        "ElasticNet (L1+L2)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], alphas=alphas, cv=cv, random_state=seed)),
            ]
        ),
    }

    rows = []
    for name, pipe in models.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        reg = pipe.named_steps["reg"]
        best_alpha = float(getattr(reg, "alpha_", 0.0))

        rows.append(
            {
                "model": name,
                "cv_rmse_mean": round(float(-cv_scores.mean()), 4),
                "cv_rmse_std": round(float(cv_scores.std()), 4),
                "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
                "test_mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "test_r2": round(float(r2_score(y_test, preds)), 5),
                "selected_alpha": round(best_alpha, 5),
            }
        )

    return pd.DataFrame(rows).sort_values("test_rmse", ascending=True).reset_index(drop=True)


def compute_var_cvar(
    returns: np.ndarray,
    alpha: float = 0.05,
    n_mc: int = 100_000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Estimate 1-day Value at Risk (VaR) and Conditional Value at Risk (CVaR / Expected Shortfall)
    at confidence level (1 - alpha) across four methodologies:
    1. Historical Simulation (Empirical)
    2. Parametric Normal
    3. Parametric Student-t (Fat-tailed MLE)
    4. Monte Carlo Simulation (Student-t)
    Reported as positive loss percentages.
    """
    arr = np.asarray(returns, dtype=float)
    arr = arr[~np.isnan(arr)]
    rng = np.random.default_rng(seed)

    # 1. Historical
    hist_q = np.quantile(arr, alpha)
    hist_var = -hist_q
    hist_cvar = -arr[arr <= hist_q].mean()

    # 2. Parametric Normal
    mu_n, sd_n = stats.norm.fit(arr)
    z_a = stats.norm.ppf(alpha)
    norm_var = -(mu_n + sd_n * z_a)
    norm_cvar = -(mu_n - sd_n * stats.norm.pdf(z_a) / alpha)

    # 3. Parametric Student-t
    df_t, loc_t, scale_t = stats.t.fit(arr)
    t_q = stats.t.ppf(alpha, df_t)
    t_var = -(loc_t + scale_t * t_q)
    # Analytical Expected Shortfall for Student-t
    t_pdf = stats.t.pdf(t_q, df_t)
    t_es_std = -((df_t + t_q**2) / (df_t - 1.0)) * (t_pdf / alpha)
    t_cvar = -(loc_t + scale_t * t_es_std)

    # 4. Monte Carlo (Student-t)
    mc_draws = stats.t.rvs(df_t, loc=loc_t, scale=scale_t, size=n_mc, random_state=rng)
    mc_q = np.quantile(mc_draws, alpha)
    mc_var = -mc_q
    mc_cvar = -mc_draws[mc_draws <= mc_q].mean()

    return pd.DataFrame(
        [
            {"method": "Historical (Empirical)", "var_95_pct": round(hist_var * 100, 4), "cvar_95_pct": round(hist_cvar * 100, 4)},
            {"method": "Parametric Normal", "var_95_pct": round(norm_var * 100, 4), "cvar_95_pct": round(norm_cvar * 100, 4)},
            {"method": f"Parametric Student-t (df={df_t:.2f})", "var_95_pct": round(t_var * 100, 4), "cvar_95_pct": round(t_cvar * 100, 4)},
            {"method": "Monte Carlo (Student-t, 100k)", "var_95_pct": round(mc_var * 100, 4), "cvar_95_pct": round(mc_cvar * 100, 4)},
        ]
    )
