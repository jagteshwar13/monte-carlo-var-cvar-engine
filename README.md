# Monte Carlo & Parametric Tail-Risk Engine (VaR / Expected Shortfall)

A modular Python quantitative risk framework benchmarking **Historical Simulation**, **Closed-Form Parametric (Gaussian & Student-t)**, and **Geometric Brownian Motion (GBM) Monte Carlo** estimators for Value-at-Risk (\(	ext{VaR}_lpha\)) and Expected Shortfall (\(	ext{CVaR}_lpha\)).

---

## Empirical Results Summary (AAPL, 2018–2024)

| Method                        |   1-Day 95% VaR (%) |   1-Day 95% CVaR (%) |
|:------------------------------|--------------------:|---------------------:|
| Historical Simulation         |              -2.954 |               -4.368 |
| Parametric (Gaussian)         |              -3.043 |               -3.848 |
| Parametric (Student-t)        |              -2.766 |               -4.382 |
| GBM Monte Carlo (1,000 paths) |              -3.059 |               -3.828 |

*Key takeaway: Gaussian parametric estimation understates empirical tail loss (\(	ext{CVaR}_{95\%}\)) due to negative skewness and excess kurtosis in equity returns, whereas MLE Student-t and historical order statistics capture fat-tail severity.*

---

## Quantitative Methodology

1. **Distribution Diagnostics:** Evaluates empirical daily return moments (annualized drift, volatility, skewness, excess kurtosis) and conducts Shapiro–Wilk normality testing to quantify fat-tail departure from Gaussian assumptions.
2. **Tail Risk Estimators (95% Confidence):**
   - **Historical Simulation:** Non-parametric empirical order-statistic quantile and tail conditional expectation.
   - **Parametric Closed-Form:** Analytical Gaussian and maximum-likelihood Student-t VaR and CVaR accounting for excess kurtosis.
   - **GBM Monte Carlo Engine:** Simulates multi-horizon price paths via:
     \[S_t = S_{t-1}\exp\left(\left(\mu - 	frac{1}{2}\sigma^2ight)\Delta t + \sigma\sqrt{\Delta t}Z_tight)\]
     evaluating both 1-day return risk and 100-day terminal loss distributions across 1,000 trajectories.
3. **Multi-Horizon Scaling:** Models horizon risk expansion using \(	ext{VaR}_T = 	ext{VaR}_1\sqrt{T}\) alongside path-dependent simulated terminal drawdowns.

---

## Visual Diagnostics

### 1. Empirical Return Distribution & Tail Risk Thresholds
![Return Distribution](results/return_distribution_tail_risk.png)

### 2. Geometric Brownian Motion Price Fan Chart (1,000 Paths, 100 Days)
![Monte Carlo Paths](results/gbm_monte_carlo_paths.png)

### 3. Horizon-Scaled 95% VaR (1–252 Trading Days)
![Horizon VaR](results/horizon_scaled_var.png)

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
