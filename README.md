# Monte Carlo & Parametric Tail-Risk Engine (VaR / Expected Shortfall)

A modular Python quantitative risk framework benchmarking **Historical Simulation**, **Closed-Form Parametric (Gaussian & Student-t)**, and **Geometric Brownian Motion (GBM) Monte Carlo** estimators for Value-at-Risk (\(\text{VaR}_\alpha\)) and Expected Shortfall (\(\text{CVaR}_\alpha\)).

---

## Quantitative Methodology

1. **Distribution Diagnostics:** Evaluates empirical daily return moments (annualized drift, volatility, skewness, excess kurtosis) and conducts Shapiro–Wilk normality testing to quantify fat-tail departure from Gaussian assumptions.
2. **Tail Risk Estimators (95% Confidence):**
   - **Historical Simulation:** Non-parametric empirical order-statistic quantile and tail conditional expectation.
   - **Parametric Closed-Form:** Analytical Gaussian and maximum-likelihood Student-t VaR and CVaR accounting for excess kurtosis.
   - **GBM Monte Carlo Engine:** Simulates multi-horizon price paths via \(S_t = S_{t-1}\exp\left((\mu - \tfrac{1}{2}\sigma^2)\Delta t + \sigma\sqrt{\Delta t}Z_t\right)\) to evaluate both 1-day return risk and T-day terminal loss distributions.
3. **Multi-Horizon Scaling:** Models horizon risk expansion using \(\text{VaR}_T = \text{VaR}_1\sqrt{T}\) alongside path-dependent simulated terminal drawdowns.

---

## Key Outputs & Visual Diagnostics

| Methodology | Output Diagnostic |
| :--- | :--- |
| **Empirical Tail Analysis** | ![Return Distribution](results/return_distribution_tail_risk.png) |
| **GBM Path Simulation (1,000 Runs)** | ![Monte Carlo Paths](results/gbm_monte_carlo_paths.png) |
| **Horizon Scaling (1–252 Days)** | ![Horizon VaR](results/horizon_scaled_var.png) |

---

## Repository Structure

```text
monte-carlo-var-cvar-engine/
├── src/
│   ├── risk_engine.py      # Core VaR, CVaR, distribution diagnostics, and GBM simulator
│   └── run_analysis.py     # Reproducible experiment runner & figure generator
├── tests/
│   └── test_risk_engine.py # Automated unit tests for tail monotonicity & scaling invariants
├── results/                # Exported high-DPI figures & CSV comparison tables
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python src/run_analysis.py
pytest -v
```
