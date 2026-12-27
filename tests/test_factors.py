"""Phase 2 tests for factor bounds, definitions, and strict causality (no lookahead)."""

import numpy as np
import pandas as pd

from src.data import load_cached_dataset, load_config
from src.factors import FACTOR_COLUMNS, compute_all_factors, factor_pullback, get_active_factor_columns


def _synthetic_ohlcv(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n)
    close = 100.0 + np.cumsum(rng.normal(0.05, 1.0, size=n))
    close = np.maximum(close, 20.0)
    open_p = close + rng.normal(0.0, 0.3, size=n)
    high = np.maximum(open_p, close) + np.abs(rng.normal(0.4, 0.2, size=n))
    low = np.minimum(open_p, close) - np.abs(rng.normal(0.4, 0.2, size=n))
    vix = 15.0 + np.cumsum(rng.normal(0.0, 0.5, size=n))
    vix = np.clip(vix, 9.0, 60.0)
    sp_ret = rng.normal(0.0003, 0.01, size=n)
    return pd.DataFrame(
        {
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": 100000.0,
            "vix_close": vix,
            "sp500_ret": sp_ret,
        },
        index=dates,
    )


def test_factor_bounds():
    cfg = load_config("config.yaml")
    df = _synthetic_ohlcv(400)
    fac = compute_all_factors(df, cfg)
    for col in FACTOR_COLUMNS:
        vals = fac[col].dropna()
        assert len(vals) > 0, f"{col} produced no valid values"
        assert (vals >= -1.0).all() and (vals <= 1.0).all(), f"{col} out of [-1, 1]"


def test_no_lookahead_truncation_invariance():
    """Phase 2 gate: truncating data at day t leaves factor scores up to t unchanged."""
    cfg = load_config("config.yaml")
    full_df = _synthetic_ohlcv(400)
    full_fac = compute_all_factors(full_df, cfg)

    for cut in (280, 320, 360):
        trunc_df = full_df.iloc[:cut].copy()
        trunc_fac = compute_all_factors(trunc_df, cfg)
        pd.testing.assert_frame_equal(
            full_fac.iloc[:cut],
            trunc_fac,
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )


def test_pullback_zeroed_in_downtrend():
    dates = pd.bdate_range("2020-01-01", periods=130)
    # Price rises then drops sharply below SMA100 so RSI5 is very low (< 20)
    close = np.concatenate([np.full(110, 120.0), np.linspace(115.0, 80.0, 20)])
    df = pd.DataFrame({"close": close}, index=dates)
    score = factor_pullback(df, rsi_window=5, sma_window=100)
    # On final day, close (80) < SMA100 (~115) and RSI5 is low -> positive raw score must be 0
    assert score.iloc[-1] == 0.0


def test_real_dataset_factors_bounds_and_truncation():
    cfg = load_config("config.yaml")
    df = load_cached_dataset("config.yaml")
    full_fac = compute_all_factors(df, cfg)
    for col in FACTOR_COLUMNS:
        vals = full_fac[col].dropna()
        assert len(vals) > 3000
        assert (vals >= -1.0).all() and (vals <= 1.0).all()

    cut = 2500
    trunc_fac = compute_all_factors(df.iloc[:cut], cfg)
    pd.testing.assert_frame_equal(
        full_fac.iloc[:cut],
        trunc_fac,
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )


def test_fear_modes_flipped_and_removed():
    cfg = load_config("config.yaml")
    df = _synthetic_ohlcv(300)
    fac_v1 = compute_all_factors(df, cfg)

    cfg_flip = {**cfg, "factors": {**cfg["factors"], "f3_mode": "flipped"}}
    fac_flip = compute_all_factors(df, cfg_flip)
    pd.testing.assert_series_equal(fac_flip["f3_fear"], -fac_v1["f3_fear"])
    assert get_active_factor_columns(cfg_flip) == FACTOR_COLUMNS

    cfg_rem = {**cfg, "factors": {**cfg["factors"], "f3_mode": "removed"}}
    assert get_active_factor_columns(cfg_rem) == [c for c in FACTOR_COLUMNS if c != "f3_fear"]
