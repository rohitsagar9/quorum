"""Phase 1 tests for data integrity, split patching, and validation."""

import pandas as pd
import pytest

from src.data import load_cached_dataset, validate_dataset


def test_validate_dataset_rejects_duplicates():
    idx = pd.to_datetime(["2020-01-01", "2020-01-01"])
    df = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "vix_close": [12.0, 12.5],
            "sp500_ret": [0.001, -0.002],
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_dataset(df)


def test_validate_dataset_rejects_extreme_move():
    idx = pd.to_datetime(["2020-01-01", "2020-01-02"])
    df = pd.DataFrame(
        {
            "open": [100.0, 50.0],
            "high": [102.0, 52.0],
            "low": [99.0, 49.0],
            "close": [100.0, 50.0],
            "vix_close": [12.0, 20.0],
            "sp500_ret": [0.001, -0.01],
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="15%"):
        validate_dataset(df)


def test_cached_dataset_integrity():
    df = load_cached_dataset("config.yaml")
    assert not df.index.has_duplicates
    assert df.index.is_monotonic_increasing
    assert (df["close"].pct_change().abs().dropna() <= 0.15).all()

    # Verify date range ends at 2026-12-24 and Dec 2019 10:1 split bars are patched to ~130, not ~13
    assert df.index.max() == pd.Timestamp("2026-12-24")
    assert 120.0 < df.loc["2019-12-19", "close"] < 140.0
    assert 120.0 < df.loc["2019-12-20", "close"] < 140.0

    # Verify no NaNs in core columns from 2012-01-02 onward
    sub = df.loc["2012-01-02":]
    assert not sub[["open", "high", "low", "close", "vix_close", "sp500_ret"]].isna().any().any()
    assert (df["volume"] > 0).all()
    assert not (
        (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    ).any()


def test_validate_dataset_rejects_flat_and_zero_volume_bars():
    idx = pd.to_datetime(["2020-01-01", "2020-01-02"])
    df_flat = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [102.0, 101.0],
            "low": [99.0, 101.0],
            "close": [101.0, 101.0],
            "volume": [1000.0, 1000.0],
            "vix_close": [12.0, 12.5],
            "sp500_ret": [0.001, -0.002],
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="Flat OHLC"):
        validate_dataset(df_flat)

    df_vol0 = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [1000.0, 0.0],
            "vix_close": [12.0, 12.5],
            "sp500_ret": [0.001, -0.002],
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="Zero or negative volume"):
        validate_dataset(df_vol0)
