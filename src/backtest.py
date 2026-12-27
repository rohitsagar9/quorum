"""Daily backtest loop with t+1 open fills, ATR stops, gap-down handling, and costs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.engine import compute_composite, decide_action
from src.factors import FACTOR_COLUMNS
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
    """Run causal daily backtest over [start_date, end_date].

    Signals computed after day t close fill at day t+1 open.
    """
    risk_cfg = cfg["risk"]
    costs_cfg = cfg["costs"]
    active_cols = factor_cols if factor_cols is not None else FACTOR_COLUMNS

    # Slice calendar window
    mask = pd.Series(True, index=market_df.index)
    if start_date is not None:
        mask &= market_df.index >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= market_df.index <= pd.Timestamp(end_date)

    mdf = market_df.loc[mask].copy()
    fdf = factors_df.loc[mask].copy()

    # Composite over active factor columns (supports ablation cleanly)
    vals = fdf[active_cols]
    valid_fac = vals.notna().all(axis=1)
    composite_ser = vals.mean(axis=1).where(valid_fac, np.nan)

    initial_capital = float(risk_cfg["initial_capital"])
    cash = initial_capital
    shares = 0
    entry_date_str = ""
    entry_fill_price = 0.0
    entry_raw_open = 0.0
    entry_explicit_cost = 0.0
    entry_slippage_cost = 0.0
    entry_reason = ""
    stop_price = 0.0
    hold_days = 0

    pending_action: str | None = None  # "BUY" or "SELL"
    pending_reason: str = ""
    pending_atr: float = float("nan")
    pending_rule: str = ""

    rm = RiskManager(risk_cfg)
    prev_close_equity = initial_capital

    equity_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []

    dates = mdf.index
    for i, dt in enumerate(dates):
        date_str = dt.strftime("%Y-%m-%d")
        row = mdf.iloc[i]
        frow = fdf.iloc[i]
        open_p = float(row["open"])
        high_p = float(row["high"])
        low_p = float(row["low"])
        close_p = float(row["close"])
        atr14 = float(frow["atr14"]) if pd.notna(frow["atr14"]) else float("nan")

        if use_risk_limits:
            rm.start_of_day(date_str, prev_close_equity)

        exited_today = False

        # 1. Execute pending t-1 signal at today's open
        if pending_action == "SELL" and shares > 0:
            sell_fill, scost = compute_sell_costs(
                shares, open_p, costs_cfg, slippage_mult=slippage_mult
            )
            proceeds = shares * sell_fill - scost.explicit_fees
            cash += proceeds
            gross_pnl = (sell_fill - entry_fill_price) * shares
            net_pnl = proceeds - (shares * entry_fill_price + entry_explicit_cost)
            trade_rows.append(
                {
                    "entry_date": entry_date_str,
                    "exit_date": date_str,
                    "shares": shares,
                    "entry_raw_price": entry_raw_open,
                    "entry_price": entry_fill_price,
                    "exit_raw_price": open_p,
                    "exit_price": sell_fill,
                    "stop_price": stop_price,
                    "hold_days": hold_days,
                    "gross_pnl": gross_pnl,
                    "explicit_costs": entry_explicit_cost + scost.explicit_fees,
                    "slippage_costs": entry_slippage_cost + scost.slippage_cost,
                    "total_costs": entry_explicit_cost + scost.explicit_fees + entry_slippage_cost + scost.slippage_cost,
                    "net_pnl": net_pnl,
                    "return_pct": net_pnl / (shares * entry_fill_price + entry_explicit_cost),
                    "entry_reason": entry_reason,
                    "exit_rule": pending_rule,
                    "exit_reason": pending_reason,
                }
            )
            shares = 0
            hold_days = 0
            stop_price = 0.0
            exited_today = True

        elif pending_action == "BUY" and shares == 0:
            raw_fill = open_p
            buy_fill_est, _ = compute_buy_costs(
                1, raw_fill, costs_cfg, slippage_mult=slippage_mult
            )
            half_sz = rm.half_size_mode if use_risk_limits else False
            qty, init_stop = calculate_position_size(
                equity=prev_close_equity,
                cash=cash,
                entry_price=buy_fill_est,
                atr14=pending_atr,
                risk_cfg=risk_cfg,
                costs_cfg=costs_cfg,
                half_size=half_sz,
                slippage_mult=slippage_mult,
            )
            if qty > 0:
                buy_fill, bcost = compute_buy_costs(
                    qty, raw_fill, costs_cfg, slippage_mult=slippage_mult
                )
                total_outflow = qty * buy_fill + bcost.explicit_fees
                if total_outflow <= cash + 1e-6:
                    cash -= total_outflow
                    shares = qty
                    entry_date_str = date_str
                    entry_raw_open = raw_fill
                    entry_fill_price = buy_fill
                    entry_explicit_cost = bcost.explicit_fees
                    entry_slippage_cost = bcost.slippage_cost
                    entry_reason = pending_reason
                    stop_price = init_stop
                    hold_days = 0

        pending_action = None
        pending_reason = ""
        pending_rule = ""

        # 2. Check stop loss during day t if holding shares
        if shares > 0:
            hold_days += 1
            stop_hit = False
            stop_raw_exit = 0.0
            stop_rule = ""
            if open_p <= stop_price:
                stop_hit = True
                stop_raw_exit = open_p
                stop_rule = "STOP_LOSS_GAP"
            elif low_p <= stop_price:
                stop_hit = True
                stop_raw_exit = stop_price
                stop_rule = "STOP_LOSS"

            if stop_hit:
                sell_fill, scost = compute_sell_costs(
                    shares, stop_raw_exit, costs_cfg, slippage_mult=slippage_mult
                )
                proceeds = shares * sell_fill - scost.explicit_fees
                cash += proceeds
                gross_pnl = (sell_fill - entry_fill_price) * shares
                net_pnl = proceeds - (shares * entry_fill_price + entry_explicit_cost)
                trade_rows.append(
                    {
                        "entry_date": entry_date_str,
                        "exit_date": date_str,
                        "shares": shares,
                        "entry_raw_price": entry_raw_open,
                        "entry_price": entry_fill_price,
                        "exit_raw_price": stop_raw_exit,
                        "exit_price": sell_fill,
                        "stop_price": stop_price,
                        "hold_days": hold_days,
                        "gross_pnl": gross_pnl,
                        "explicit_costs": entry_explicit_cost + scost.explicit_fees,
                        "slippage_costs": entry_slippage_cost + scost.slippage_cost,
                        "total_costs": entry_explicit_cost + scost.explicit_fees + entry_slippage_cost + scost.slippage_cost,
                        "net_pnl": net_pnl,
                        "return_pct": net_pnl / (shares * entry_fill_price + entry_explicit_cost),
                        "entry_reason": entry_reason,
                        "exit_rule": stop_rule,
                        "exit_reason": (
                            f"Gap open {open_p:.2f} <= stop {stop_price:.2f}"
                            if stop_rule == "STOP_LOSS_GAP"
                            else f"Intraday low {low_p:.2f} <= stop {stop_price:.2f}"
                        ),
                    }
                )
                shares = 0
                hold_days = 0
                stop_price = 0.0
                exited_today = True

        # 3. End-of-day mark-to-market & risk state update
        equity = cash + shares * close_p
        forced_exit_rule = (
            rm.update_end_of_day(date_str, equity, has_position=(shares > 0))
            if use_risk_limits
            else None
        )

        # 4. Generate signal after day t close (for t+1 open)
        scores_full = {
            col: (float(frow[col]) if pd.notna(frow[col]) else float("nan"))
            for col in FACTOR_COLUMNS
        }
        comp_val = float(composite_ser.iloc[i]) if pd.notna(composite_ser.iloc[i]) else float("nan")

        if forced_exit_rule is not None and shares > 0:
            pending_action = "SELL"
            pending_rule = forced_exit_rule
            pending_reason = f"Risk limit triggered at close: {forced_exit_rule}."
            action_str = "SELL"
            rule_str = forced_exit_rule
            reason_str = pending_reason
        elif use_risk_limits and shares > 0 and hold_days >= rm.max_hold_days:
            pending_action = "SELL"
            pending_rule = "TIME_EXIT"
            pending_reason = f"Max holding period ({rm.max_hold_days} trading days) reached."
            action_str = "SELL"
            rule_str = "TIME_EXIT"
            reason_str = pending_reason
        else:
            # Evaluate 5-factor decision engine
            block_reason = rm.entry_block_reason() if use_risk_limits else None
            # For ablation (fewer than 5 columns), evaluate composite directly without NaN on dropped col
            if factor_cols is not None and len(active_cols) < len(FACTOR_COLUMNS):
                active_scores = {
                    c: (float(frow[c]) if pd.notna(frow[c]) else float("nan"))
                    for c in active_cols
                }
                if np.isnan(comp_val):
                    action_str = "HOLD" if shares > 0 else "STAY OUT"
                    rule_str = "WARMUP"
                    reason_str = "Warm-up period."
                elif shares > 0:
                    if comp_val <= exit_threshold:
                        action_str = "SELL"
                        rule_str = "COMPOSITE_EXIT"
                        reason_str = f"Composite {comp_val:+.3f} <= exit {exit_threshold:+.3f}."
                    else:
                        action_str = "HOLD"
                        rule_str = "HOLD_POSITION"
                        reason_str = f"Composite {comp_val:+.3f} > exit {exit_threshold:+.3f}."
                else:
                    if comp_val >= entry_threshold:
                        if block_reason is not None:
                            action_str = "STAY OUT"
                            rule_str = block_reason
                            reason_str = f"Blocked by {block_reason}."
                        else:
                            action_str = "BUY"
                            rule_str = "COMPOSITE_ENTRY"
                            reason_str = f"Composite {comp_val:+.3f} >= entry {entry_threshold:+.3f}."
                    else:
                        action_str = "STAY OUT"
                        rule_str = "BELOW_ENTRY"
                        reason_str = f"Composite {comp_val:+.3f} < entry {entry_threshold:+.3f}."
            else:
                dec = decide_action(
                    scores=scores_full,
                    composite=comp_val,
                    is_long=(shares > 0),
                    entry_threshold=entry_threshold,
                    exit_threshold=exit_threshold,
                    entry_block_reason=block_reason,
                )
                action_str = dec.action
                rule_str = dec.rule
                reason_str = dec.reason

            if action_str == "BUY" and i + 1 < len(dates):
                pending_action = "BUY"
                pending_rule = rule_str
                pending_reason = reason_str
                pending_atr = atr14
            elif action_str == "SELL" and i + 1 < len(dates):
                pending_action = "SELL"
                pending_rule = rule_str
                pending_reason = reason_str

        # Compute planned stop & quantity for logging / Today view
        planned_stop = float("nan")
        planned_qty = 0
        if pd.notna(atr14) and atr14 > 0:
            half_sz = rm.half_size_mode if use_risk_limits else False
            planned_qty, planned_stop = calculate_position_size(
                equity=equity,
                cash=cash if shares == 0 else equity,
                entry_price=close_p,
                atr14=atr14,
                risk_cfg=risk_cfg,
                costs_cfg=costs_cfg,
                half_size=half_sz,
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
                "in_position": shares > 0,
                "planned_stop": planned_stop,
                "planned_qty": planned_qty,
            }
        )

        equity_rows.append(
            {
                "date": dt,
                "close": close_p,
                "cash": cash,
                "shares": shares,
                "equity": equity,
                "daily_return": equity / prev_close_equity - 1.0 if i > 0 else 0.0,
                "in_market": shares > 0,
                "exited_today": exited_today,
            }
        )
        prev_close_equity = equity

    eq_df = pd.DataFrame(equity_rows).set_index("date")
    trades_df = pd.DataFrame(trade_rows)
    decisions_df = pd.DataFrame(decision_rows)

    worst_trade_pct = (
        float(trades_df["return_pct"].min()) if not trades_df.empty else 0.0
    )
    worst_trade_inr = (
        float(trades_df["net_pnl"].min()) if not trades_df.empty else 0.0
    )

    risk_summary = {
        "initial_capital": initial_capital,
        "final_equity": float(eq_df["equity"].iloc[-1]) if not eq_df.empty else initial_capital,
        "peak_equity": float(rm.peak_equity),
        "pause_events": rm.pause_events,
        "pause_count": len(rm.pause_events),
        "permanent_stop_triggered": rm.permanently_stopped,
        "permanent_stop_date": rm.permanent_stop_date,
        "months_hitting_target": sorted(rm.months_hitting_target),
        "months_hitting_target_count": len(rm.months_hitting_target),
        "worst_trade_pct": worst_trade_pct,
        "worst_trade_inr": worst_trade_inr,
    }

    return BacktestResult(
        equity_curve=eq_df,
        trades=trades_df,
        decisions=decisions_df,
        risk_summary=risk_summary,
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
    )
