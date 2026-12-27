"""Phase 3 tests: hand-calculated trade verification with exact fees and slippage."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest
from src.data import load_config
from src.factors import FACTOR_COLUMNS


def test_hand_calculated_trade_with_costs():
    cfg = load_config("config.yaml")
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"])

    market_df = pd.DataFrame(
        {
            "open": [199.0, 200.0, 210.0, 210.0],
            "high": [201.0, 205.0, 212.0, 211.0],
            "low": [198.0, 198.0, 203.0, 208.0],
            "close": [200.0, 204.0, 205.0, 209.0],
            "volume": [10000.0] * 4,
        },
        index=dates,
    )

    # Set equal factor scores so composite == [0.6, 0.2, -0.1, -0.1]
    comp_vals = [0.6, 0.2, -0.1, -0.1]
    factors_df = pd.DataFrame(
        {col: comp_vals for col in FACTOR_COLUMNS},
        index=dates,
    )
    factors_df["atr14"] = 2.0

    # Disable monthly target for this pure trade-math test so monthly target doesn't interfere
    cfg["risk"]["monthly_target_pct"] = 0.50

    res = run_backtest(
        market_df=market_df,
        factors_df=factors_df,
        cfg=cfg,
        entry_threshold=0.5,
        exit_threshold=0.0,
        slippage_mult=1.0,
        use_risk_limits=True,
    )

    assert len(res.trades) == 1
    tr = res.trades.iloc[0]

    # Hand calculations
    buy_fill = 200.0 * 1.0005  # 200.10
    qty = 2500  # 1% of 1,000,000 / (2 * 2.0)
    notional_buy = qty * buy_fill  # 500,250.0
    buy_explicit = notional_buy * (0.00015 + 0.000031 + 0.000001 + (0.000031 + 0.000001) * 0.18)
    buy_slip = qty * 200.0 * 0.0005

    sell_fill = 210.0 * 0.9995  # 209.895
    notional_sell = qty * sell_fill  # 524,737.50
    sell_explicit = notional_sell * (0.00001 + 0.000031 + 0.000001 + (0.000031 + 0.000001) * 0.18) + 16.0
    sell_slip = qty * 210.0 * 0.0005

    expected_net_pnl = (notional_sell - sell_explicit) - (notional_buy + buy_explicit)
    expected_final_equity = 1_000_000.0 + expected_net_pnl

    assert tr["entry_date"] == "2020-01-02"
    assert tr["exit_date"] == "2020-01-06"
    assert tr["shares"] == qty
    assert tr["entry_price"] == pytest.approx(buy_fill, rel=1e-12)
    assert tr["exit_price"] == pytest.approx(sell_fill, rel=1e-12)
    assert tr["explicit_costs"] == pytest.approx(buy_explicit + sell_explicit, rel=1e-9)
    assert tr["slippage_costs"] == pytest.approx(buy_slip + sell_slip, rel=1e-9)
    assert tr["net_pnl"] == pytest.approx(expected_net_pnl, rel=1e-9)
    assert res.equity_curve["equity"].iloc[-1] == pytest.approx(expected_final_equity, rel=1e-9)
    assert tr["exit_rule"] == "COMPOSITE_EXIT"
