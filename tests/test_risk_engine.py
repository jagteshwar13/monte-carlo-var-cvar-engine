import numpy as np
import pandas as pd
from src.risk_engine import historical_var_cvar, parametric_var_cvar, scale_var_horizon

def test_cvar_exceeds_var_magnitude():
    rng = np.random.default_rng(7)
    rets = pd.Series(rng.normal(0.0005, 0.015, size=2000))
    h_var, h_cvar = historical_var_cvar(rets, 0.95)
    p_var, p_cvar = parametric_var_cvar(rets, 0.95, "normal")
    assert h_cvar < h_var < 0
    assert p_cvar < p_var < 0

def test_sqrt_time_scaling():
    df = scale_var_horizon(-0.02, horizon_days=100)
    assert np.isclose(df.loc[df["Day"] == 100, "Scaled_VaR"].iloc[0], 0.20)
