"""
Quantitative Risk Engine: Historical, Parametric (Gaussian & Student-t),
and Geometric Brownian Motion (GBM) Monte Carlo VaR & Expected Shortfall (CVaR).
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t, skew, kurtosis, shapiro
import yfinance as yf

@dataclass
class DistributionStats:
    daily_mean: float
    annualized_return: float
    daily_vol: float
    annualized_vol: float
    annualized_var: float
    skewness: float
    excess_kurtosis: float
    shapiro_stat: float
    shapiro_pvalue: float

def fetch_return_series(ticker: str, start: str, end: str) -> Tuple[pd.Series, pd.Series]:
    """Download adjusted close prices and compute clean daily simple returns."""
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data downloaded for {ticker} between {start} and {end}.")
    close = df["Close"].squeeze().dropna()
    returns = close.pct_change().dropna()
    return close, returns

def analyze_distribution(returns: pd.Series, trading_days: int = 252) -> DistributionStats:
    """Compute return moments, annualized metrics, and Shapiro-Wilk normality diagnostics."""
    r = returns.to_numpy(dtype=float)
    mu = float(np.mean(r))
    sigma = float(np.std(r, ddof=1))
    ann_ret = float((1.0 + mu) ** trading_days - 1.0)
    ann_vol = float(sigma * np.sqrt(trading_days))
    stat, p_val = shapiro(r[:5000])

    return DistributionStats(
        daily_mean=mu,
        annualized_return=ann_ret,
        daily_vol=sigma,
        annualized_vol=ann_vol,
        annualized_var=ann_vol ** 2,
        skewness=float(skew(r)),
        excess_kurtosis=float(kurtosis(r)),
        shapiro_stat=float(stat),
        shapiro_pvalue=float(p_val),
    )

def historical_var_cvar(returns: pd.Series, confidence: float = 0.95) -> Tuple[float, float]:
    """Non-parametric Historical VaR and Expected Shortfall (CVaR) as negative return thresholds."""
    r = returns.to_numpy(dtype=float)
    alpha = (1.0 - confidence) * 100.0
    var = float(np.percentile(r, alpha))
    cvar = float(r[r <= var].mean())
    return var, cvar

def parametric_var_cvar(
    returns: pd.Series, confidence: float = 0.95, distribution: str = "normal"
) -> Tuple[float, float]:
    """Closed-form Parametric VaR and CVaR under Normal or Student-t assumptions."""
    r = returns.to_numpy(dtype=float)
    mu = float(np.mean(r))
    sigma = float(np.std(r, ddof=1))
    alpha = 1.0 - confidence

    if distribution == "normal":
        z_alpha = norm.ppf(alpha)
        var = float(mu + sigma * z_alpha)
        cvar = float(mu - sigma * (norm.pdf(z_alpha) / alpha))
        return var, cvar

    if distribution == "t":
        df_t, loc_t, scale_t = student_t.fit(r)
        t_alpha = student_t.ppf(alpha, df_t)
        var = float(loc_t + scale_t * t_alpha)
        pdf_val = student_t.pdf(t_alpha, df_t)
        cvar = float(
            loc_t - scale_t * (pdf_val / alpha) * ((df_t + t_alpha ** 2) / (df_t - 1.0))
        )
        return var, cvar

    raise ValueError("distribution must be 'normal' or 't'")

def scale_var_horizon(daily_var: float, horizon_days: int = 252) -> pd.DataFrame:
    """Scale 1-day VaR across horizons t = 1..T via square-root-of-time rule."""
    days = np.arange(1, horizon_days + 1)
    scaled = np.abs(daily_var) * np.sqrt(days)
    return pd.DataFrame({"Day": days, "Scaled_VaR": scaled})

def simulate_gbm_paths(
    close: pd.Series,
    n_days: int = 100,
    n_sims: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, object]:
    """Simulate asset price paths under Geometric Brownian Motion (GBM)."""
    rng = np.random.default_rng(seed)
    log_rets = np.log(close / close.shift(1)).dropna().to_numpy(dtype=float)

    u = float(np.mean(log_rets))
    var = float(np.var(log_rets, ddof=1))
    stdev = float(np.sqrt(var))
    drift = u - 0.5 * var

    z = rng.standard_normal((n_days, n_sims))
    daily_log_returns = drift + stdev * z
    daily_simple_returns = np.exp(daily_log_returns) - 1.0

    flat_rets = daily_simple_returns.ravel()
    alpha = (1.0 - confidence) * 100.0
    mc_1d_var = float(np.percentile(flat_rets, alpha))
    mc_1d_cvar = float(flat_rets[flat_rets <= mc_1d_var].mean())

    s0 = float(close.iloc[-1])
    price_paths = np.zeros((n_days + 1, n_sims))
    price_paths[0] = s0
    price_paths[1:] = s0 * np.exp(np.cumsum(daily_log_returns, axis=0))

    terminal_returns = (price_paths[-1] - s0) / s0
    mc_horizon_var = float(np.percentile(terminal_returns, alpha))
    mc_horizon_cvar = float(terminal_returns[terminal_returns <= mc_horizon_var].mean())

    return {
        "s0": s0,
        "drift": drift,
        "stdev": stdev,
        "price_paths": price_paths,
        "daily_simple_returns": daily_simple_returns,
        "mc_1d_var": mc_1d_var,
        "mc_1d_cvar": mc_1d_cvar,
        "mc_horizon_var": mc_horizon_var,
        "mc_horizon_cvar": mc_horizon_cvar,
    }
