# Tail-Risk Engine: Monte Carlo & Parametric VaR / CVaR

Modular Python framework comparing Historical, Gaussian, Student-t, and GBM Monte Carlo estimators for $\text{VaR}_\alpha$ and $\text{CVaR}_\alpha$.

## AAPL Tail-Risk Benchmark (2018–2024)

| Method                        |   1D_VaR_95_% |   1D_CVaR_95_% |
|:------------------------------|--------------:|---------------:|
| Historical Simulation         |        -2.954 |         -4.368 |
| Parametric (Gaussian)         |        -3.043 |         -3.848 |
| Parametric (Student-t)        |        -2.766 |         -4.382 |
| GBM Monte Carlo (1,000 paths) |        -3.059 |         -3.828 |

*Gaussian assumptions understate $\text{CVaR}_{95\%}$ due to equity return skewness and excess kurtosis, whereas Student-t and empirical quantiles capture fat-tail losses.*

## Core Equations

- **GBM Price Dynamics:** $$S_t = S_{t-1}\exp\left(\left(\mu - \tfrac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}Z_t\right)$$
- **Horizon Scaling:** $$\text{VaR}_T = \text{VaR}_1\sqrt{T}$$

## Visual Diagnostics

### Empirical Distribution & Tail Thresholds
![Distribution](results/return_distribution_tail_risk.png)

### GBM Price Trajectories (1,000 Paths)
![GBM Paths](results/gbm_monte_carlo_paths.png)

### Horizon-Scaled 95% VaR (1–252 Days)
![Scaled VaR](results/horizon_scaled_var.png)

## Usage

```bash
pip install -r requirements.txt
python src/run_analysis.py
pytest -v
```
