# Python Statistical & Data Analysis Portfolio

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Statistical%20Inference-8CAAE6?logo=scipy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Econometrics-4B8BBE)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Modeling-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-22C55E)

> **Reproducible open-source portfolio focused on statistical distributions, exploratory data analysis, and quantitative modeling using Python and Google Colab.**

Built with modular Python code (`src/`), deterministic synthetic-realistic datasets (`data/`), executed Google Colab notebooks (`notebooks/`), an end-to-end automated pipeline (`scripts/`), and unit tests (`tests/`) to demonstrate mathematically rigorous, reproducible data science workflows.

---

## Interactive Google Colab Notebooks

| # | Notebook | Core Topics Covered | Launch |
| :-: | :--- | :--- | :-: |
| **01** | [`01_statistical_distributions_and_inference.ipynb`](notebooks/01_statistical_distributions_and_inference.ipynb) | MLE distribution fitting (Normal, Student-$t$, Laplace, Logistic), AIC/BIC & KS goodness-of-fit, CLT Monte Carlo convergence, Non-parametric Bootstrap CIs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamquantlab/python-statistical-data-analysis-portfolio/blob/main/notebooks/01_statistical_distributions_and_inference.ipynb) |
| **02** | [`02_exploratory_data_analysis_and_hypothesis_testing.ipynb`](notebooks/02_exploratory_data_analysis_and_hypothesis_testing.ipynb) | Automated statistical profiling, Tukey IQR vs. Robust MAD outlier audit, Frequentist A/B testing (Z-test, Welch's $t$, Mann–Whitney $U$), Bayesian Beta–Binomial inference, VIF collinearity | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamquantlab/python-statistical-data-analysis-portfolio/blob/main/notebooks/02_exploratory_data_analysis_and_hypothesis_testing.ipynb) |
| **03** | [`03_quantitative_modeling_and_diagnostics.ipynb`](notebooks/03_quantitative_modeling_and_diagnostics.ipynb) | OLS regression with HC3 robust errors, Shapiro–Wilk / Breusch–Pagan / Durbin–Watson / Cook's $D$, 5-Fold CV regularization (Ridge, Lasso, ElasticNet), 1-Day 95% VaR & Expected Shortfall (CVaR) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamquantlab/python-statistical-data-analysis-portfolio/blob/main/notebooks/03_quantitative_modeling_and_diagnostics.ipynb) |

---

## Key Analytical Results & Visualizations

### Module 1 — Statistical Distributions, CLT & Bootstrap Inference
- **Fat-Tailed Return Modeling ($n = 1{,}500$ trading days):** Maximum Likelihood Estimation strongly rejects Gaussianity (**Normal**: $\text{AIC} = -10{,}246.6$, KS $p < 10^{-4}$) in favor of the heavy-tailed **Student-$t$** distribution ($\text{AIC} = -10{,}503.6$, KS $p = 0.7204$).
- **Central Limit Theorem Verification:** Sampling from a strongly skewed $\text{Exponential}(\text{scale}=2.0)$ distribution across $5{,}000$ trials reduced skewness from `1.3707` ($n=2$) to `0.2572` ($n=50$), matching the theoretical standard error $\sigma / \sqrt{n} = 0.2828$ (empirical `0.2834`).
- **Bootstrap Uncertainty ($B = 5{,}000$):** Estimated annualized return of `3.17%` with a 95% percentile CI of `[-6.78%, 13.52%]`.

![Module 1 — Distribution Fit, CLT & Bootstrap](figures/01_distribution_fit_and_clt.png)

---

### Module 2 — Exploratory Data Analysis & Frequentist / Bayesian A/B Testing
- **Outlier Diagnostics ($n = 8{,}000$):** On right-skewed session durations, classical Tukey IQR flagged `263` (`3.33%`) points while robust Modified Z-Score (MAD) isolated `147` (`1.86%`) extreme anomalies.
- **Frequentist A/B Test:** Treatment lifted conversion from `11.80%` to `13.51%` (`+1.70 pp` absolute / `+14.43%` relative; $Z = 2.291$, $p = 0.02197$).
- **Bayesian Beta–Binomial Posterior:** Posterior probability $P(p_{\text{treatment}} > p_{\text{control}}) = 98.87\%$ with a 95% credible interval of `[0.23 pp, 3.15 pp]` and negligible expected decision loss (`0.000028`).
- **Multicollinearity Audit:** VIF analysis on the macro-energy dataset flagged collinear predictors `gdp_index` (`VIF = 6.36`) and `industrial_output` (`VIF = 6.35`), informing downstream regularization.

![Module 2 — EDA & Frequentist/Bayesian A/B Testing](figures/02_eda_and_bayesian_ab_test.png)

---

### Module 3 — Econometric Diagnostics, Regularization & Tail Risk (VaR / CVaR)
- **OLS Diagnostics ($n = 600$):** Achieved $R^2 = 0.9585$ (Adjusted $R^2 = 0.9580$), Gaussian residuals (Shapiro–Wilk $p = 0.6812$), Durbin–Watson $= 1.7859$, and mild heteroscedasticity (Breusch–Pagan $p = 0.0806$), addressed via HC3 robust standard errors.
- **Cross-Validated Regularization:** 5-Fold CV + 20% holdout benchmarking across OLS, Ridge ($L_2$), Lasso ($L_1$), and ElasticNet achieved consistent holdout $R^2 \approx 0.9623$ and $\text{RMSE} \approx 5.93\text{ MWh}$.
- **Tail-Risk Coherence:** On daily equity returns, Parametric Normal underestimated 95% Expected Shortfall (`1.63%`) compared to Empirical (`1.80%`), Parametric Student-$t$ (`1.89%`), and 100k-path Student-$t$ Monte Carlo (`1.86%`).

| Tail-Risk Estimator | 1-Day 95% VaR (%) | 1-Day 95% CVaR / ES (%) |
| :--- | :---: | :---: |
| Historical (Empirical) | `1.2069%` | `1.8049%` |
| Parametric Normal | `1.2935%` | `1.6253%` |
| Parametric Student-$t$ ($\nu = 3.31$) | `1.1821%` | `1.8867%` |
| Monte Carlo (Student-$t$, 100k paths) | `1.1835%` | `1.8642%` |

![Module 3 — OLS Diagnostics, Regularization & VaR/CVaR](figures/03_regression_diagnostics_and_var.png)

---

## Repository Structure

```text
python-statistical-data-analysis-portfolio/
├── data/
│   ├── generate_datasets.py          # Deterministic dataset generator (fixed RNG seeds)
│   ├── market_returns.csv            # GARCH(1,1) + Student-t multi-asset returns (1,500 rows)
│   ├── ab_test_experiment.csv        # Two-arm product A/B experiment (8,000 rows)
│   └── macro_energy_dataset.csv      # Multivariate energy demand dataset (600 rows)
├── src/
│   ├── __init__.py
│   ├── distributions.py              # MLE fitting, AIC/BIC/KS, CLT simulation, Bootstrap
│   ├── eda_utils.py                  # Profiling, IQR/MAD outliers, VIF, Freq & Bayes A/B tests
│   └── modeling.py                   # OLS + HC3 diagnostics, Ridge/Lasso/ENet CV, VaR/CVaR
├── notebooks/
│   ├── 01_statistical_distributions_and_inference.ipynb
│   ├── 02_exploratory_data_analysis_and_hypothesis_testing.ipynb
│   └── 03_quantitative_modeling_and_diagnostics.ipynb
├── scripts/
│   └── run_all_analyses.py           # Master reproducible pipeline (figures + summary report)
├── figures/
│   ├── 01_distribution_fit_and_clt.png
│   ├── 02_eda_and_bayesian_ab_test.png
│   └── 03_regression_diagnostics_and_var.png
├── reports/
│   ├── analysis_summary.md           # Auto-generated quantitative markdown report
│   └── metrics.json                  # Machine-readable pipeline metrics
├── tests/
│   └── test_statistical_modules.py   # Automated verification suite (6 unit tests)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Reproducibility & Quickstart

### 1. Clone and Install Dependencies
```bash
git clone https://github.com/shivamquantlab/python-statistical-data-analysis-portfolio.git
cd python-statistical-data-analysis-portfolio
pip install -r requirements.txt
```

### 2. Regenerate Datasets & Execute Full Analytical Pipeline
```bash
python data/generate_datasets.py
python scripts/run_all_analyses.py
```
This deterministically reproduces all CSV datasets, all three 300-DPI figures in `figures/`, and the full metrics report in `reports/analysis_summary.md`.

### 3. Run Automated Statistical Verification Tests
```bash
python -m unittest discover -s tests -v
```

---

## Author

**Shivam Malik**  
B.Sc. in Physics, Statistics, and Mathematics  
GitHub: [@shivamquantlab](https://github.com/shivamquantlab) | Portfolio: [shivamquantlab.github.io](https://shivamquantlab.github.io)

## License

This project is released under the [MIT License](LICENSE).
