"""Performance metrics, monthly/annual tables, and idle-cash-yield calculation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_max_drawdown(equity: pd.Series) -> float:
    """Return maximum drawdown as a negative fraction (e.g., -0.085)."""
    if equity.empty:
        return 0.0
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    return float(dd.min())


def compute_cagr(equity: pd.Series, trading_days_per_year: int = 252) -> float:
    """Annualized compound growth rate using 252 trading days/year."""
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return 0.0
    years = (len(equity) - 1) / float(trading_days_per_year)
    if years <= 0:
        return 0.0
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def compute_sharpe(
    daily_returns: pd.Series,
    risk_free_rate: float = 0.06,
    trading_days_per_year: int = 252,
) -> float:
    """Annualized Sharpe ratio using stated annual risk-free rate."""
    if len(daily_returns) < 2:
        return 0.0
    rf_daily = (1.0 + risk_free_rate) ** (1.0 / trading_days_per_year) - 1.0
    excess = daily_returns - rf_daily
    std = float(excess.std(ddof=1))
    if std <= 1e-12 or np.isnan(std):
        return 0.0
    return float((excess.mean() / std) * np.sqrt(trading_days_per_year))


def compute_equity_with_cash_yield(
    equity_curve: pd.DataFrame,
    cash_return_rate: float = 0.06,
    trading_days_per_year: int = 252,
) -> pd.Series:
    """Second equity series where idle cash earns the stated annual cash rate."""
    if equity_curve.empty:
        return pd.Series(dtype=float)
    daily_cash_rate = (1.0 + cash_return_rate) ** (1.0 / trading_days_per_year) - 1.0
    accrued_interest = 0.0
    vals: list[float] = []
    for i, (_, row) in enumerate(equity_curve.iterrows()):
        if i > 0:
            accrued_interest += float(row["cash"]) * daily_cash_rate
        vals.append(float(row["equity"]) + accrued_interest)
    return pd.Series(vals, index=equity_curve.index, name="equity_with_cash_yield")


def summarize_performance(
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
    risk_summary: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute full performance summary dictionary for a backtest run."""
    ecfg = cfg["evaluation"]
    rf = float(ecfg["risk_free_rate"])
    cash_rate = float(ecfg["cash_return_rate"])

    eq = equity_curve["equity"]
    rets = equity_curve["daily_return"].iloc[1:] if len(equity_curve) > 1 else equity_curve["daily_return"]
    exposure = float(equity_curve["in_market"].mean()) if not equity_curve.empty else 0.0
    if "invested_pct" in equity_curve.columns and not equity_curve.empty:
        avg_capital_invested_pct = float(equity_curve["invested_pct"].mean())
    elif not equity_curve.empty:
        avg_capital_invested_pct = float(
            ((equity_curve["shares"] * equity_curve["close"]) / eq.replace(0.0, np.nan))
            .fillna(0.0)
            .mean()
        )
    else:
        avg_capital_invested_pct = 0.0
    cagr = compute_cagr(eq)
    total_ret = float(eq.iloc[-1] / eq.iloc[0] - 1.0) if len(eq) > 0 else 0.0
    max_dd = compute_max_drawdown(eq)
    sharpe = compute_sharpe(rets, risk_free_rate=rf)
    sharpe_rf0 = compute_sharpe(rets, risk_free_rate=0.0)

    # Cash-yield adjusted second line
    eq_cash = compute_equity_with_cash_yield(equity_curve, cash_return_rate=cash_rate)
    rets_cash = eq_cash.pct_change().dropna()
    cagr_cash = compute_cagr(eq_cash)
    sharpe_cash = compute_sharpe(rets_cash, risk_free_rate=rf)
    max_dd_cash = compute_max_drawdown(eq_cash)

    # Trade metrics
    n_trades = int(len(trades))
    if n_trades > 0:
        wins = trades[trades["net_pnl"] > 0]
        losses = trades[trades["net_pnl"] <= 0]
        win_rate = float(len(wins) / n_trades)
        avg_win_inr = float(wins["net_pnl"].mean()) if not wins.empty else 0.0
        avg_loss_inr = float(losses["net_pnl"].mean()) if not losses.empty else 0.0
        avg_win_pct = float(wins["return_pct"].mean()) if not wins.empty else 0.0
        avg_loss_pct = float(losses["return_pct"].mean()) if not losses.empty else 0.0
        avg_hold_days = float(trades["hold_days"].mean())
        total_costs_inr = float(trades["total_costs"].sum())
        explicit_costs_inr = float(trades["explicit_costs"].sum())
        slippage_costs_inr = float(trades["slippage_costs"].sum())
        raw_gross_pnl_inr = float(
            ((trades["exit_raw_price"] - trades["entry_raw_price"]) * trades["shares"]).sum()
        )
        realized_net_pnl_inr = float(trades["net_pnl"].sum())
    else:
        win_rate = 0.0
        avg_win_inr = avg_loss_inr = avg_win_pct = avg_loss_pct = 0.0
        avg_hold_days = 0.0
        total_costs_inr = explicit_costs_inr = slippage_costs_inr = 0.0
        raw_gross_pnl_inr = realized_net_pnl_inr = 0.0

    return {
        "start_date": equity_curve.index.min().strftime("%Y-%m-%d") if not equity_curve.empty else "",
        "end_date": equity_curve.index.max().strftime("%Y-%m-%d") if not equity_curve.empty else "",
        "trading_days": int(len(equity_curve)),
        "initial_capital": float(eq.iloc[0]) if not eq.empty else 0.0,
        "final_equity": float(eq.iloc[-1]) if not eq.empty else 0.0,
        "total_return": total_ret,
        "cagr": cagr,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "sharpe_rf0": sharpe_rf0,
        "risk_free_rate": rf,
        "exposure": exposure,
        "avg_capital_invested_pct": avg_capital_invested_pct,
        "cagr_per_exposure": float(cagr / exposure) if exposure > 1e-6 else 0.0,
        "cagr_per_capital_invested": (
            float(cagr / avg_capital_invested_pct) if avg_capital_invested_pct > 1e-6 else 0.0
        ),
        "cash_rate": cash_rate,
        "final_equity_with_cash": float(eq_cash.iloc[-1]) if not eq_cash.empty else 0.0,
        "cagr_with_cash": cagr_cash,
        "sharpe_with_cash": sharpe_cash,
        "max_drawdown_with_cash": max_dd_cash,
        "trade_count": n_trades,
        "win_rate": win_rate,
        "avg_win_inr": avg_win_inr,
        "avg_loss_inr": avg_loss_inr,
        "avg_win_pct": avg_win_pct,
        "avg_loss_pct": avg_loss_pct,
        "avg_hold_days": avg_hold_days,
        "raw_gross_pnl_inr": raw_gross_pnl_inr,
        "explicit_costs_inr": explicit_costs_inr,
        "slippage_costs_inr": slippage_costs_inr,
        "total_costs_inr": total_costs_inr,
        "realized_net_pnl_inr": realized_net_pnl_inr,
        "months_hitting_target_count": int(risk_summary.get("months_hitting_target_count", 0)),
        "pause_count": int(risk_summary.get("pause_count", 0)),
        "permanent_stop_triggered": bool(risk_summary.get("permanent_stop_triggered", False)),
        "worst_trade_pct": float(risk_summary.get("worst_trade_pct", 0.0)),
        "worst_trade_inr": float(risk_summary.get("worst_trade_inr", 0.0)),
    }


def compute_periodic_returns(equity_curve: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (annual_returns_df, monthly_returns_df) from daily equity curve."""
    eq = equity_curve["equity"]
    if eq.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Daily equity returns compounded by year and month
    daily_ret = eq.pct_change().fillna(0.0)
    tmp = pd.DataFrame({"ret": daily_ret, "equity": eq})
    tmp["year"] = tmp.index.year
    tmp["month"] = tmp.index.month

    annual_rows = []
    for yr, grp in tmp.groupby("year"):
        yr_ret = float((1.0 + grp["ret"]).prod() - 1.0)
        yr_dd = compute_max_drawdown(grp["equity"])
        annual_rows.append({"year": int(yr), "return_pct": yr_ret, "max_drawdown": yr_dd})
    annual_df = pd.DataFrame(annual_rows)

    monthly_rows = []
    for (yr, mo), grp in tmp.groupby(["year", "month"]):
        mo_ret = float((1.0 + grp["ret"]).prod() - 1.0)
        monthly_rows.append(
            {
                "year": int(yr),
                "month": int(mo),
                "ym": f"{int(yr):04d}-{int(mo):02d}",
                "return_pct": mo_ret,
            }
        )
    monthly_df = pd.DataFrame(monthly_rows)
    return annual_df, monthly_df
