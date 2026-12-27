"""Daily backtest loop with shared step helper, t+1 open fills, ATR stops, and costs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.engine import decide_action
from src.factors import FACTOR_COLUMNS, get_active_factor_columns
from src.risk import (
    RiskManager,
    calculate_position_size,
    compute_buy_costs,
    compute_sell_costs,
)


@dataclass
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    decisions: pd.DataFrame
    risk_summary: dict[str, Any]
    entry_threshold: float
    exit_threshold: float


@dataclass
class PortfolioState:
    cash: float
    prev_close_equity: float
    shares: int = 0
    entry_date_str: str = ""
    entry_raw_open: float = 0.0
    entry_fill_price: float = 0.0
    entry_explicit_cost: float = 0.0
    entry_slippage_cost: float = 0.0
    entry_reason: str = ""
    stop_price: float = 0.0
    hold_days: int = 0


def _execute_sell(
    state: PortfolioState,
    date_str: str,
    raw_exit_price: float,
    exit_rule: str,
    exit_reason: str,
    costs_cfg: dict[str, Any],
    slippage_mult: float,
    record_trade: bool = True,
) -> dict[str, Any] | None:
    sell_fill, scost = compute_sell_costs(
        state.shares, raw_exit_price, costs_cfg, slippage_mult=slippage_mult
    )
    proceeds = state.shares * sell_fill - scost.explicit_fees
    state.cash += proceeds
    trade_rec: dict[str, Any] | None = None
    if record_trade:
        gross_pnl = (sell_fill - state.entry_fill_price) * state.shares
        cost_basis = state.shares * state.entry_fill_price + state.entry_explicit_cost
        net_pnl = proceeds - cost_basis
        trade_rec = {
            "entry_date": state.entry_date_str,
            "exit_date": date_str,
            "shares": state.shares,
            "entry_raw_price": state.entry_raw_open,
            "entry_price": state.entry_fill_price,
            "exit_raw_price": raw_exit_price,
            "exit_price": sell_fill,
            "stop_price": state.stop_price,
            "hold_days": state.hold_days,
            "gross_pnl": gross_pnl,
            "explicit_costs": state.entry_explicit_cost + scost.explicit_fees,
            "slippage_costs": state.entry_slippage_cost + scost.slippage_cost,
            "total_costs": (
                state.entry_explicit_cost
                + scost.explicit_fees
                + state.entry_slippage_cost
                + scost.slippage_cost
            ),
            "net_pnl": net_pnl,
            "return_pct": net_pnl / cost_basis,
            "entry_reason": state.entry_reason,
            "exit_rule": exit_rule,
            "exit_reason": exit_reason,
        }
    state.shares = 0
    state.hold_days = 0
    state.stop_price = 0.0
    return trade_rec


def _execute_buy(
    state: PortfolioState,
    date_str: str,
    raw_open: float,
    atr14: float,
    entry_reason: str,
    risk_cfg: dict[str, Any],
    costs_cfg: dict[str, Any],
    half_size: bool,
    slippage_mult: float,
) -> bool:
    buy_fill_est, _ = compute_buy_costs(
        1, raw_open, costs_cfg, slippage_mult=slippage_mult
    )
    qty, init_stop = calculate_position_size(
        equity=state.prev_close_equity,
        cash=state.cash,
        entry_price=buy_fill_est,
        atr14=atr14,
        risk_cfg=risk_cfg,
        costs_cfg=costs_cfg,
        half_size=half_size,
        slippage_mult=slippage_mult,
    )
    if qty <= 0:
        return False
    buy_fill, bcost = compute_buy_costs(
        qty, raw_open, costs_cfg, slippage_mult=slippage_mult
    )
    total_outflow = qty * buy_fill + bcost.explicit_fees
    if total_outflow > state.cash + 1e-6:
        return False

    state.cash -= total_outflow
    state.shares = qty
    state.entry_date_str = date_str
    state.entry_raw_open = raw_open
    state.entry_fill_price = buy_fill
    state.entry_explicit_cost = bcost.explicit_fees
    state.entry_slippage_cost = bcost.slippage_cost
    state.entry_reason = entry_reason
    state.stop_price = init_stop
    state.hold_days = 0
    return True


def _check_stop_exit(
    state: PortfolioState,
    date_str: str,
    open_p: float,
    low_p: float,
    costs_cfg: dict[str, Any],
    slippage_mult: float,
    record_trade: bool,
) -> dict[str, Any] | None:
    if state.shares <= 0:
        return None
    state.hold_days += 1
    if open_p <= state.stop_price:
        stop_raw = open_p
        stop_rule = "STOP_LOSS_GAP"
        reason = f"Gap open {open_p:.2f} <= stop {state.stop_price:.2f}"
    elif low_p <= state.stop_price:
        stop_raw = state.stop_price
        stop_rule = "STOP_LOSS"
        reason = f"Intraday low {low_p:.2f} <= stop {state.stop_price:.2f}"
    else:
        return None
    return _execute_sell(
        state,
        date_str,
        stop_raw,
        stop_rule,
        reason,
        costs_cfg,
        slippage_mult,
        record_trade=record_trade,
    )


def step_portfolio_day(
    state: PortfolioState,
    date_str: str,
    open_p: float,
    low_p: float,
    close_p: float,
    pending_action: str | None,
    pending_atr: float,
    pending_rule: str,
    pending_reason: str,
    rm: RiskManager,
    risk_cfg: dict[str, Any],
    costs_cfg: dict[str, Any],
    slippage_mult: float = 1.0,
    use_risk_limits: bool = True,
    record_trade: bool = True,
) -> tuple[float, str | None, dict[str, Any] | None, bool, bool]:
    """Execute one trading day: open fill -> stop check -> mark-to-market -> risk update.

    Shared by both `run_backtest` and `run_random_entry_benchmark`.
    Returns `(equity, forced_exit_rule, closed_trade, opened_today, exited_today)`.
    """
    if use_risk_limits:
        rm.start_of_day(date_str, state.prev_close_equity)

    closed_trade: dict[str, Any] | None = None
    opened_today = False
    exited_today = False

    if pending_action == "SELL" and state.shares > 0:
        closed_trade = _execute_sell(
            state,
            date_str,
            open_p,
            pending_rule,
            pending_reason,
            costs_cfg,
            slippage_mult,
            record_trade=record_trade,
        )
        exited_today = True
    elif pending_action == "BUY" and state.shares == 0:
        half_sz = rm.half_size_mode if use_risk_limits else False
        opened_today = _execute_buy(
            state,
            date_str,
            open_p,
            pending_atr,
            pending_reason,
            risk_cfg,
            costs_cfg,
            half_sz,
            slippage_mult,
        )

    stop_trade = _check_stop_exit(
        state,
        date_str,
        open_p,
        low_p,
        costs_cfg,
        slippage_mult,
        record_trade=record_trade,
    )
    if state.shares == 0 and not exited_today and stop_trade is not None:
        closed_trade = stop_trade
        exited_today = True
    elif state.shares == 0 and not exited_today and pending_action != "BUY":
        pass

    equity = state.cash + state.shares * close_p
    forced_exit_rule = (
        rm.update_end_of_day(date_str, equity, has_position=(state.shares > 0))
        if use_risk_limits
        else None
    )
    return equity, forced_exit_rule, closed_trade, opened_today, exited_today


def _resolve_next_signal(
    state: PortfolioState,
    forced_exit_rule: str | None,
    scores_full: dict[str, float],
    comp_val: float,
    atr14: float,
    entry_threshold: float,
    exit_threshold: float,
    active_cols: list[str],
    rm: RiskManager,
    use_risk_limits: bool,
    can_queue_next: bool,
) -> tuple[str, str, str, str | None, str, str, float]:
    """Determine end-of-day decision and next-open pending order."""
    if forced_exit_rule is not None and state.shares > 0:
        reason = f"Risk limit triggered at close: {forced_exit_rule}."
        return "SELL", forced_exit_rule, reason, "SELL", forced_exit_rule, reason, float("nan")
    if use_risk_limits and state.shares > 0 and state.hold_days >= rm.max_hold_days:
        reason = f"Max holding period ({rm.max_hold_days} trading days) reached."
        return "SELL", "TIME_EXIT", reason, "SELL", "TIME_EXIT", reason, float("nan")

    block_reason = rm.entry_block_reason() if use_risk_limits else None
    dec = decide_action(
        scores=scores_full,
        composite=comp_val,
        is_long=(state.shares > 0),
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
        entry_block_reason=block_reason,
        active_cols=active_cols,
    )
    pending_action: str | None = None
    pending_rule = ""
    pending_reason = ""
    pending_atr = float("nan")
    if can_queue_next and dec.action in ("BUY", "SELL"):
        pending_action = dec.action
        pending_rule = dec.rule
        pending_reason = dec.reason
        if dec.action == "BUY":
            pending_atr = atr14
    return dec.action, dec.rule, dec.reason, pending_action, pending_rule, pending_reason, pending_atr


def _build_risk_summary(
    initial_capital: float,
    eq_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    rm: RiskManager,
) -> dict[str, Any]:
    return {
        "initial_capital": initial_capital,
        "final_equity": float(eq_df["equity"].iloc[-1]) if not eq_df.empty else initial_capital,
        "peak_equity": float(rm.peak_equity),
        "pause_events": rm.pause_events,
        "pause_count": len(rm.pause_events),
        "permanent_stop_triggered": rm.permanently_stopped,
        "permanent_stop_date": rm.permanent_stop_date,
        "months_hitting_target": sorted(rm.months_hitting_target),
        "months_hitting_target_count": len(rm.months_hitting_target),
        "worst_trade_pct": float(trades_df["return_pct"].min()) if not trades_df.empty else 0.0,
        "worst_trade_inr": float(trades_df["net_pnl"].min()) if not trades_df.empty else 0.0,
    }


def run_backtest(
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    cfg: dict[str, Any],
    entry_threshold: float,
    exit_threshold: float,
    start_date: str | None = None,
    end_date: str | None = None,
    slippage_mult: float = 1.0,
    factor_cols: list[str] | None = None,
    use_risk_limits: bool = True,
) -> BacktestResult:
    """Run causal daily backtest over [start_date, end_date]; day t close signals fill at t+1 open."""
    risk_cfg = cfg["risk"]
    costs_cfg = cfg["costs"]
    active_cols = factor_cols if factor_cols is not None else get_active_factor_columns(cfg)

    mask = pd.Series(True, index=market_df.index)
    if start_date is not None:
        mask &= market_df.index >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= market_df.index <= pd.Timestamp(end_date)
    mdf, fdf = market_df.loc[mask].copy(), factors_df.loc[mask].copy()

    vals = fdf[active_cols]
    composite_ser = vals.mean(axis=1).where(vals.notna().all(axis=1), np.nan)

    initial_capital = float(risk_cfg["initial_capital"])
    state = PortfolioState(cash=initial_capital, prev_close_equity=initial_capital)
    rm = RiskManager(risk_cfg)
    pending_action: str | None = None
    pending_rule = pending_reason = ""
    pending_atr = float("nan")

    equity_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []

    dates = mdf.index
    for i, dt in enumerate(dates):
        date_str = dt.strftime("%Y-%m-%d")
        row, frow = mdf.iloc[i], fdf.iloc[i]
        open_p, low_p, close_p = float(row["open"]), float(row["low"]), float(row["close"])
        atr14 = float(frow["atr14"]) if pd.notna(frow["atr14"]) else float("nan")

        equity, forced_rule, closed_trade, _, exited_today = step_portfolio_day(
            state=state,
            date_str=date_str,
            open_p=open_p,
            low_p=low_p,
            close_p=close_p,
            pending_action=pending_action,
            pending_atr=pending_atr,
            pending_rule=pending_rule,
            pending_reason=pending_reason,
            rm=rm,
            risk_cfg=risk_cfg,
            costs_cfg=costs_cfg,
            slippage_mult=slippage_mult,
            use_risk_limits=use_risk_limits,
            record_trade=True,
        )
        if closed_trade is not None:
            trade_rows.append(closed_trade)

        scores_full = {
            c: (float(frow[c]) if pd.notna(frow[c]) else float("nan"))
            for c in FACTOR_COLUMNS
        }
        comp_val = float(composite_ser.iloc[i]) if pd.notna(composite_ser.iloc[i]) else float("nan")

        action_str, rule_str, reason_str, pending_action, pending_rule, pending_reason, pending_atr = (
            _resolve_next_signal(
                state=state,
                forced_exit_rule=forced_rule,
                scores_full=scores_full,
                comp_val=comp_val,
                atr14=atr14,
                entry_threshold=entry_threshold,
                exit_threshold=exit_threshold,
                active_cols=active_cols,
                rm=rm,
                use_risk_limits=use_risk_limits,
                can_queue_next=(i + 1 < len(dates)),
            )
        )

        planned_stop, planned_qty = float("nan"), 0
        if pd.notna(atr14) and atr14 > 0:
            planned_qty, planned_stop = calculate_position_size(
                equity=equity,
                cash=state.cash if state.shares == 0 else equity,
                entry_price=close_p,
                atr14=atr14,
                risk_cfg=risk_cfg,
                costs_cfg=costs_cfg,
                half_size=(rm.half_size_mode if use_risk_limits else False),
                slippage_mult=slippage_mult,
            )

        decision_rows.append(
            {
                "date": date_str,
                "close": close_p,
                "atr14": atr14,
                **scores_full,
                "composite": comp_val,
                "action": action_str,
                "rule": rule_str,
                "reason": reason_str,
                "in_position": state.shares > 0,
                "planned_stop": planned_stop,
                "planned_qty": planned_qty,
            }
        )
        equity_rows.append(
            {
                "date": dt,
                "close": close_p,
                "cash": state.cash,
                "shares": state.shares,
                "position_value": state.shares * close_p,
                "invested_pct": (state.shares * close_p) / equity if equity > 0 else 0.0,
                "equity": equity,
                "daily_return": equity / state.prev_close_equity - 1.0 if i > 0 else 0.0,
                "in_market": state.shares > 0,
                "exited_today": exited_today,
            }
        )
        state.prev_close_equity = equity

    eq_df = pd.DataFrame(equity_rows).set_index("date")
    trades_df = pd.DataFrame(trade_rows)
    decisions_df = pd.DataFrame(decision_rows)
    return BacktestResult(
        equity_curve=eq_df,
        trades=trades_df,
        decisions=decisions_df,
        risk_summary=_build_risk_summary(initial_capital, eq_df, trades_df, rm),
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
    )
