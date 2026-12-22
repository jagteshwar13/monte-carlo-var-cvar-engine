"""End-to-end experiment runner generating summary metrics and publication figures."""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from risk_engine import (
    analyze_distribution,
    fetch_return_series,
    historical_var_cvar,
    parametric_var_cvar,
    scale_var_horizon,
    simulate_gbm_paths,
)

plt.style.use("seaborn-v0_8-whitegrid")

def main() -> None:
    os.makedirs("results", exist_ok=True)
    ticker = "AAPL"
    start, end = "2018-01-01", "2024-12-31"
    confidence = 0.95

    close, returns = fetch_return_series(ticker, start, end)
    stats = analyze_distribution(returns)

    hist_var, hist_cvar = historical_var_cvar(returns, confidence)
    norm_var, norm_cvar = parametric_var_cvar(returns, confidence, "normal")
    t_var, t_cvar = parametric_var_cvar(returns, confidence, "t")
    mc = simulate_gbm_paths(close, n_days=100, n_sims=1000, confidence=confidence, seed=42)

    summary = pd.DataFrame(
        [
            {"Method": "Historical Simulation", "1D_VaR_95": hist_var, "1D_CVaR_95": hist_cvar},
            {"Method": "Parametric (Gaussian)", "1D_VaR_95": norm_var, "1D_CVaR_95": norm_cvar},
            {"Method": "Parametric (Student-t)", "1D_VaR_95": t_var, "1D_CVaR_95": t_cvar},
            {"Method": "GBM Monte Carlo (1,000 paths)", "1D_VaR_95": mc["mc_1d_var"], "1D_CVaR_95": mc["mc_1d_cvar"]},
        ]
    )
    summary["1D_VaR_95_%"] = (summary["1D_VaR_95"] * 100).round(3)
    summary["1D_CVaR_95_%"] = (summary["1D_CVaR_95"] * 100).round(3)
    summary.to_csv("results/var_cvar_comparison.csv", index=False)
    print("\n=== 1-Day 95% VaR & Expected Shortfall Comparison ===")
    print(summary[["Method", "1D_VaR_95_%", "1D_CVaR_95_%"]].to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.hist(returns * 100, bins=80, density=True, alpha=0.55, color="#2b5c8f", label="Empirical Daily Returns")
    x = np.linspace(returns.min() * 100, returns.max() * 100, 400)
    ax.plot(
        x,
        norm.pdf(x, stats.daily_mean * 100, stats.daily_vol * 100),
        color="#111111",
        lw=2,
        label="Fitted Gaussian Density",
    )
    ax.axvline(hist_var * 100, color="#d95f02", ls="--", lw=2, label=f"Historical VaR 95% ({hist_var*100:.2f}%)")
    ax.axvline(hist_cvar * 100, color="#b2182b", ls="-", lw=2, label=f"Historical CVaR 95% ({hist_cvar*100:.2f}%)")
    ax.set_title(f"{ticker} Empirical Return Distribution & Tail Risk Thresholds ({start} to {end})", fontweight="bold")
    ax.set_xlabel("Daily Return (%)")
    ax.set_ylabel("Density")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig("results/return_distribution_tail_risk.png", dpi=220)
    plt.close(fig)

    scaled_df = scale_var_horizon(hist_var, horizon_days=252)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(scaled_df["Day"], scaled_df["Scaled_VaR"] * 100, color="#2b5c8f", lw=2.2)
    ax.set_title(f"{ticker} Horizon-Scaled 95% VaR (Square-Root-of-Time Rule, 1–252 Days)", fontweight="bold")
    ax.set_xlabel("Holding Horizon (Trading Days)")
    ax.set_ylabel("Forecasted VaR 95% Loss (%)")
    fig.tight_layout()
    fig.savefig("results/horizon_scaled_var.png", dpi=220)
    plt.close(fig)

    paths = mc["price_paths"]
    days = np.arange(paths.shape[0])
    p5, p50, p95 = np.percentile(paths, [5, 50, 95], axis=1)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(days, paths[:, :120], color="#4a7ebb", alpha=0.12, lw=0.9)
    ax.plot(days, p50, color="#111111", lw=2.2, label="Median Trajectory (50th pct)")
    ax.plot(days, p5, color="#b2182b", ls="--", lw=2.2, label=f"95% VaR Boundary (${p5[-1]:.2f})")
    ax.plot(days, p95, color="#1b7837", ls="--", lw=2.0, label=f"95th Percentile (${p95[-1]:.2f})")
    ax.set_title(f"{ticker} 100-Day Geometric Brownian Motion Simulation (1,000 Paths)", fontweight="bold")
    ax.set_xlabel("Forecast Horizon (Days)")
    ax.set_ylabel("Simulated Price ($)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig("results/gbm_monte_carlo_paths.png", dpi=220)
    plt.close(fig)

if __name__ == "__main__":
    main()
