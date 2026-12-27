"""Phase 4 tests: gap-down stop, 8% drawdown pause + half-size, 10% permanent stop, +1.5% monthly target, 20-day time exit."""

import pandas as pd
import pytest

from src.backtest import run_backtest
from src.data import load_config
from src.factors import FACTOR_COLUMNS
from src.risk import calculate_position_size


def _make_inputs(opens, highs, lows, closes, composites, atr=2.0):
    dates = pd.bdate_range("2020-01-01", periods=len(closes))
    mdf = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [100000.0] * len(closes),
        },
        index=dates,
    )
    fdf = pd.DataFrame({c: composites for c in FACTOR_COLUMNS}, index=dates)
    fdf["atr14"] = atr
    return mdf, fdf


def test_stop_gap_down_fills_at_open():
    cfg = load_config("config.yaml")
    # Day 0: BUY signal; Day 1: entry open=200 (stop = 200.10 - 4.0 = 196.10)
    # Day 2: gap down open=180 < 196.10 -> must exit at open 180 (with slippage)
    mdf, fdf = _make_inputs(
        opens=[200.0, 200.0, 180.0, 185.0],
        highs=[201.0, 202.0, 182.0, 186.0],
        lows=[199.0, 198.0, 178.0, 184.0],
        closes=[200.0, 201.0, 181.0, 185.0],
        composites=[0.8, 0.8, 0.8, 0.8],
        atr=2.0,
    )
    res = run_backtest(mdf, fdf, cfg, entry_threshold=0.5, exit_threshold=0.0)
    tr = res.trades.iloc[0]
    assert tr["exit_rule"] == "STOP_LOSS_GAP"
    assert tr["exit_raw_price"] == 180.0
    assert tr["exit_price"] == pytest.approx(180.0 * (1 - cfg["costs"]["slippage_pct"]))


def test_drawdown_pause_and_half_size():
    cfg = load_config("config.yaml")
    # Use larger ATR=10? No, use small ATR=1.0 -> qty = 10000/2 = 5000 (notional ~10L -> capped at equity/entry ~4990 shares)
    # If qty ~ 4990 at price 200, a drop to 180 loses ~10% unless we drop 8.5% -> ~183
    # Let's set open=200, stop at 200 - 2*20 = 160 (atr=20 -> stop_dist=40 -> qty=250). Wait: 250 shares only risks 1%!
    # To hit 8% drawdown on close before stop triggers, use gap-down open or a gap that stays above stop? No, if gap > 8% below stop it fills at open!
    # E.g. atr=1.0 -> stop_dist=2.0 -> qty = min(10000/2, 1000000/200) = 4997 shares (full equity!).
    # Day 1: entry at 200.0. Day 2: gap down to 183.0 (-8.5%!) -> gap stop fills at 183.0, equity ~914,500 (-8.55% dd, > -10% permanent stop!).
    n = 30
    opens = [200.0, 200.0, 183.0] + [183.0] * (n - 3)
    highs = [201.0, 201.0, 184.0] + [184.0] * (n - 3)
    lows = [199.0, 199.5, 182.0] + [182.0] * (n - 3)
    closes = [200.0, 200.5, 183.0] + [183.0] * (n - 3)
    comps = [0.8] * n

    mdf, fdf = _make_inputs(opens, highs, lows, closes, comps, atr=1.0)
    res = run_backtest(mdf, fdf, cfg, entry_threshold=0.5, exit_threshold=0.0)

    assert res.risk_summary["pause_count"] == 1
    assert not res.risk_summary["permanent_stop_triggered"]
    # During the 20 trading day pause (days 3..22), all BUY attempts must be blocked
    pause_decisions = res.decisions.iloc[3:22]
    assert (pause_decisions["action"] == "STAY OUT").all()
    assert (pause_decisions["rule"] == "DRAWDOWN_PAUSE_BLOCK").all()
    # After 20 trading days pause expires (day 22 close ticks pause_remaining to 0), day 22 can BUY at half size
    assert res.decisions.iloc[22]["action"] == "BUY"
    assert len(res.trades) >= 1
    # Second trade (after pause) should be half size compared to normal risk/equity sizing
    second_entry_dec = res.decisions.iloc[22]
    normal_equity = res.equity_curve["equity"].iloc[22]
    # Half size max notional <= 0.5 * equity
    assert second_entry_dec["planned_qty"] * 183.0 <= 0.5 * normal_equity + 1e-6


def test_overall_max_loss_stops_permanently():
    cfg = load_config("config.yaml")
    # Day 1 entry full-ish equity at 200 (atr=1.0 -> ~4997 shares). Day 2 gap down to 175 (-12.5% -> equity ~874k <= 900k)
    n = 30
    opens = [200.0, 200.0, 175.0] + [175.0] * (n - 3)
    highs = [201.0, 201.0, 176.0] + [176.0] * (n - 3)
    lows = [199.0, 199.5, 174.0] + [174.0] * (n - 3)
    closes = [200.0, 200.5, 175.0] + [175.0] * (n - 3)
    comps = [0.8] * n

    mdf, fdf = _make_inputs(opens, highs, lows, closes, comps, atr=1.0)
    res = run_backtest(mdf, fdf, cfg, entry_threshold=0.5, exit_threshold=0.0)

    assert res.risk_summary["permanent_stop_triggered"] is True
    # Every decision from day 2 onward must stay out permanently
    post_stop = res.decisions.iloc[3:]
    assert (post_stop["action"] == "STAY OUT").all()
    assert (post_stop["rule"] == "PERMANENT_STOP_BLOCK").all()
    assert len(res.trades) == 1


def test_monthly_target_blocks_new_entries_same_month():
    cfg = load_config("config.yaml")
    # Same month (Jan 2020): Day 0 BUY, Day 1 enter at 200, Day 2 price jumps +5% and composite exits -> hits +1.5% target
    # Day 3 exits at open 210 (+2.4% equity). Day 4 composite=0.8 again in Jan -> must be blocked by MONTHLY_TARGET_BLOCK!
    # In Feb 2020 (day 23+), new entries allowed again.
    dates = pd.bdate_range("2020-01-01", periods=26)
    opens = [200.0, 200.0, 210.0, 210.0] + [210.0] * 22
    highs = [201.0, 212.0, 212.0, 212.0] + [212.0] * 22
    lows = [199.0, 199.5, 208.0, 208.0] + [208.0] * 22
    closes = [200.0, 210.0, 210.0, 210.0] + [210.0] * 22
    comps = [0.8, 0.8, -0.2, 0.8] + [0.8] * 22

    mdf = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": 100000.0},
        index=dates,
    )
    fdf = pd.DataFrame({c: comps for c in FACTOR_COLUMNS}, index=dates)
    fdf["atr14"] = 1.0

    res = run_backtest(mdf, fdf, cfg, entry_threshold=0.5, exit_threshold=0.0)
    assert "2020-01" in res.risk_summary["months_hitting_target"]

    jan_after_exit = res.decisions[
        (res.decisions["date"] >= "2020-01-06") & (res.decisions["date"] < "2020-02-01")
    ]
    assert (jan_after_exit["action"] == "STAY OUT").all()
    assert (jan_after_exit["rule"] == "MONTHLY_TARGET_BLOCK").all()

    # In Feb 2020, entry should be allowed again
    feb_first = res.decisions[res.decisions["date"] >= "2020-02-01"].iloc[0]
    assert feb_first["action"] == "BUY"


def test_time_exit_after_20_trading_days():
    cfg = load_config("config.yaml")
    n = 25
    mdf, fdf = _make_inputs(
        opens=[200.0] * n,
        highs=[201.0] * n,
        lows=[199.0] * n,
        closes=[200.0] * n,
        composites=[0.8] * n,
        atr=2.0,
    )
    res = run_backtest(mdf, fdf, cfg, entry_threshold=0.5, exit_threshold=0.0)
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["exit_rule"] == "TIME_EXIT"
    assert tr["hold_days"] == 20


def test_position_cap_30_percent_full_and_half_size():
    cfg = load_config("config.yaml")
    cfg["risk"]["max_position_pct"] = 0.30
    # Low ATR=0.5 -> stop_dist=1.0 -> 1% risk = 10,000 shares (20L notional), must cap at 30% of 10L = 3L (1500 shares)
    qty_full, _ = calculate_position_size(
        equity=1_000_000.0,
        cash=1_000_000.0,
        entry_price=200.0,
        atr14=0.5,
        risk_cfg=cfg["risk"],
        costs_cfg=cfg["costs"],
        half_size=False,
    )
    assert qty_full == 1500

    qty_half, _ = calculate_position_size(
        equity=1_000_000.0,
        cash=1_000_000.0,
        entry_price=200.0,
        atr14=0.5,
        risk_cfg=cfg["risk"],
        costs_cfg=cfg["costs"],
        half_size=True,
    )
    assert qty_half == 750
