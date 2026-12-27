"""Five trading factors, each implemented as a pure causal function returning scores in [-1, 1]."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Compute causal Average True Range (SMA of True Range over `window` days)."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def compute_rsi(close: pd.Series, window: int = 5) -> pd.Series:
    """Compute causal Wilder RSI using recursive EWM (no future lookahead)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rsi = pd.Series(np.nan, index=close.index, dtype=float)
    valid = avg_gain.notna() & avg_loss.notna()
    both_zero = valid & (avg_gain == 0.0) & (avg_loss == 0.0)
    zero_loss = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    normal = valid & (avg_loss > 0.0)

    rs = avg_gain[normal] / avg_loss[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    rsi.loc[zero_loss] = 100.0
    rsi.loc[both_zero] = 50.0
    return rsi


def factor_trend(
    df: pd.DataFrame,
    sma_window: int = 100,
    atr_window: int = 14,
    atr_scale: float = 5.0,
) -> pd.Series:
    """F1 Trend: clip((close - SMA100) / (5 * ATR14), -1, 1)."""
    sma = df["close"].rolling(window=sma_window, min_periods=sma_window).mean()
    atr = compute_atr(df, window=atr_window)
    raw = (df["close"] - sma) / (atr_scale * atr.replace(0.0, np.nan))
    return raw.clip(-1.0, 1.0).rename("f1_trend")


def factor_pullback(
    df: pd.DataFrame,
    rsi_window: int = 5,
    sma_window: int = 100,
    rsi_center: float = 50.0,
    rsi_scale: float = 30.0,
) -> pd.Series:
    """F2 Pullback: clip((50 - RSI5) / 30, -1, 1); set positive scores to 0 if close < SMA100."""
    rsi = compute_rsi(df["close"], window=rsi_window)
    sma = df["close"].rolling(window=sma_window, min_periods=sma_window).mean()
    raw = ((rsi_center - rsi) / rsi_scale).clip(-1.0, 1.0)
    # Only zero out positive scores when we have valid close, sma, and raw
    mask_downtrend_dip = (raw > 0.0) & (df["close"] < sma)
    score = raw.where(~mask_downtrend_dip, 0.0)
    score = score.where(sma.notna() & rsi.notna(), np.nan)
    return score.rename("f2_pullback")


def _percentile_last(arr: np.ndarray) -> float:
    cur = arr[-1]
    n = len(arr)
    if n <= 1:
        return 0.5
    less = float(np.sum(arr < cur))
    equal_other = float(np.sum(arr == cur) - 1)
    return (less + 0.5 * equal_other) / float(n - 1)


def factor_fear_regime(
    df: pd.DataFrame, vix_window: int = 252, flip: bool = False
) -> pd.Series:
    """F3 Fear regime: 1 - 2 * (252-day trailing percentile of India VIX), optionally flipped."""
    pct = (
        df["vix_close"]
        .rolling(window=vix_window, min_periods=vix_window)
        .apply(_percentile_last, raw=True)
    )
    score = (1.0 - 2.0 * pct).clip(-1.0, 1.0)
    if flip:
        score = -score
    return score.rename("f3_fear")


def factor_global_cue(
    df: pd.DataFrame, zscore_window: int = 252, zscore_scale: float = 2.0
) -> pd.Series:
    """F4 Global cue: clip(z-score of S&P 500 daily return / 2, -1, 1)."""
    ret = df["sp500_ret"]
    mean = ret.rolling(window=zscore_window, min_periods=zscore_window).mean()
    std = ret.rolling(window=zscore_window, min_periods=zscore_window).std(ddof=1)
    z = (ret - mean) / std.replace(0.0, np.nan)
    return (z / zscore_scale).clip(-1.0, 1.0).rename("f4_global")


def factor_tug_of_war(
    df: pd.DataFrame,
    tug_window: int = 10,
    zscore_window: int = 252,
    zscore_scale: float = 2.0,
) -> pd.Series:
    """F5 Tug-of-war: clip(z-score of (10d sum intraday ret - 10d sum overnight ret) / 2, -1, 1).

    Intraday = close / open - 1; Overnight = open / prev_close - 1.
    Inspired by Lou, Polk, and Skouras (2019) on overnight vs intraday return clienteles.
    """
    intraday = df["close"] / df["open"] - 1.0
    overnight = df["open"] / df["close"].shift(1) - 1.0
    spread = (
        intraday.rolling(window=tug_window, min_periods=tug_window).sum()
        - overnight.rolling(window=tug_window, min_periods=tug_window).sum()
    )
    mean = spread.rolling(window=zscore_window, min_periods=zscore_window).mean()
    std = spread.rolling(window=zscore_window, min_periods=zscore_window).std(ddof=1)
    z = (spread - mean) / std.replace(0.0, np.nan)
    return (z / zscore_scale).clip(-1.0, 1.0).rename("f5_tug_of_war")


FACTOR_COLUMNS = [
    "f1_trend",
    "f2_pullback",
    "f3_fear",
    "f4_global",
    "f5_tug_of_war",
]


def get_active_factor_columns(cfg: dict[str, Any]) -> list[str]:
    """Return active factor columns based on f3_mode ('v1', 'flipped', or 'removed')."""
    f3_mode = str(cfg.get("factors", {}).get("f3_mode", "v1")).lower()
    if f3_mode == "removed":
        return [c for c in FACTOR_COLUMNS if c != "f3_fear"]
    return list(FACTOR_COLUMNS)


def compute_all_factors(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute all five factor scores and ATR14 from market dataset."""
    fcfg = cfg["factors"]
    rcfg = cfg["risk"]
    f3_mode = str(fcfg.get("f3_mode", "v1")).lower()
    out = pd.DataFrame(index=df.index)
    out["f1_trend"] = factor_trend(
        df,
        sma_window=int(fcfg["f1_sma_window"]),
        atr_window=int(fcfg["f1_atr_window"]),
        atr_scale=float(fcfg["f1_atr_scale"]),
    )
    out["f2_pullback"] = factor_pullback(
        df,
        rsi_window=int(fcfg["f2_rsi_window"]),
        sma_window=int(fcfg["f1_sma_window"]),
        rsi_center=float(fcfg["f2_rsi_center"]),
        rsi_scale=float(fcfg["f2_rsi_scale"]),
    )
    out["f3_fear"] = factor_fear_regime(
        df,
        vix_window=int(fcfg["f3_vix_window"]),
        flip=(f3_mode == "flipped"),
    )
    out["f4_global"] = factor_global_cue(
        df,
        zscore_window=int(fcfg["f4_zscore_window"]),
        zscore_scale=float(fcfg["f4_zscore_scale"]),
    )
    out["f5_tug_of_war"] = factor_tug_of_war(
        df,
        tug_window=int(fcfg["f5_tug_window"]),
        zscore_window=int(fcfg["f5_zscore_window"]),
        zscore_scale=float(fcfg["f5_zscore_scale"]),
    )
    out["atr14"] = compute_atr(df, window=int(rcfg["atr_window"]))
    return out
