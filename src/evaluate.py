"""Factor tests, benchmarks, ablation, cost stress tests, and block bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.backtest import BacktestResult, run_backtest
from src.factors import FACTOR_COLUMNS
from src.metrics import (
    compute_cagr,
    compute_max_drawdown,
    compute_sharpe,
    summarize_performance,
)
from src.risk import compute_buy_costs, compute_sell_costs


def run_factor_tests(
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Run training-only factor diagnostics against next 5-day return from t+1 open.

    Forward return at day t: close[t+5] / open[t+1] - 1.0.
    Reports both daily (overlapping) and non-overlapping (every 5th bar) Spearman rho.
    """
    mask = (market_df.index >= pd.Timestamp(start_date)) & (
        market_df.index <= pd.Timestamp(end_date)
    )
    mdf = market_df.loc[mask]
    fdf = factors_df.loc[mask, FACTOR_COLUMNS]

    fwd_5d = (mdf["close"].shift(-5) / mdf["open"].shift(-1) - 1.0).rename("fwd_5d")
    combined = fdf.join(fwd_5d).dropna()

    summary_rows = []
    yearly_rows = []
    bucket_rows = []

    for col in FACTOR_COLUMNS:
        x = combined[col]
        y = combined["fwd_5d"]
        rho_all, p_all = spearmanr(x, y)

        # Non-overlapping subsample (every 5th observation) to avoid serial dependence bias
        sub_nonov = combined.iloc[::5]
        rho_nonov, p_nonov = spearmanr(sub_nonov[col], sub_nonov["fwd_5d"])

        # By-year rank correlation stability
        pos_years = 0
        total_years = 0
        for yr, grp in combined.groupby(combined.index.year):
            if len(grp) < 20 or grp[col].nunique() < 3:
                continue
            r_yr, _ = spearmanr(grp[col], grp["fwd_5d"])
            if np.isnan(r_yr):
                continue
            total_years += 1
            if r_yr > 0:
                pos_years += 1
            yearly_rows.append(
                {
                    "factor": col,
                    "year": int(yr),
                    "spearman_rho": float(r_yr),
                    "n_obs": int(len(grp)),
                }
            )

        # Low / Middle / High tercile buckets
        q1, q2 = np.percentile(x, [33.33, 66.67])
        low_ret = float(y[x <= q1].mean())
        mid_ret = float(y[(x > q1) & (x <= q2)].mean())
        high_ret = float(y[x > q2].mean())

        bucket_rows.append(
            {
                "factor": col,
                "low_mean_5d_ret": low_ret,
                "mid_mean_5d_ret": mid_ret,
                "high_mean_5d_ret": high_ret,
                "high_minus_low": high_ret - low_ret,
            }
        )

        summary_rows.append(
            {
                "factor": col,
                "spearman_all": float(rho_all),
                "p_value_all": float(p_all),
                "spearman_nonoverlap_5d": float(rho_nonov),
                "p_value_nonoverlap": float(p_nonov),
                "n_obs": int(len(combined)),
                "n_nonoverlap": int(len(sub_nonov)),
                "positive_years": pos_years,
                "total_years": total_years,
                "low_mean_5d_ret": low_ret,
                "mid_mean_5d_ret": mid_ret,
                "high_mean_5d_ret": high_ret,
            }
        )

    corr_matrix = combined[FACTOR_COLUMNS].corr(method="pearson")
    return {
        "summary": pd.DataFrame(summary_rows),
        "yearly": pd.DataFrame(yearly_rows),
        "buckets": pd.DataFrame(bucket_rows),
        "correlation": corr_matrix,
    }


def _slice_period(df: pd.DataFrame, start_date: str, end_date: str | None) -> pd.DataFrame:
    mask = df.index >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= df.index <= pd.Timestamp(end_date)
    return df.loc[mask]


def run_buy_and_hold(
    market_df: pd.DataFrame,
    cfg: dict[str, Any],
    start_date: str,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Buy-and-hold benchmark entering at day 1 open of the period with transaction costs."""
    mdf = _slice_period(market_df, start_date, end_date)
    init_cap = float(cfg["risk"]["initial_capital"])
    costs_cfg = cfg["costs"]
    rf = float(cfg["evaluation"]["risk_free_rate"])

    open_0 = float(mdf["open"].iloc[1]) if len(mdf) > 1 else float(mdf["open"].iloc[0])
    buy_fill, bcost = compute_buy_costs(1, open_0, costs_cfg)
    fee_rate = bcost.explicit_fees / buy_fill
    qty = int(np.floor(init_cap / (buy_fill * (1.0 + fee_rate))))
    _, bcost_full = compute_buy_costs(qty, open_0, costs_cfg)
    cash = init_cap - (qty * buy_fill + bcost_full.explicit_fees)

    eq_vals = []
    for i, dt in enumerate(mdf.index):
        if i == 0 and len(mdf) > 1:
            eq_vals.append(init_cap)
        else:
            eq_vals.append(cash + qty * float(mdf["close"].iloc[i]))
    eq = pd.Series(eq_vals, index=mdf.index, name="buy_and_hold")
    rets = eq.pct_change().dropna()
    return {
        "name": "Buy & Hold",
        "equity": eq,
        "cagr": compute_cagr(eq),
        "max_drawdown": compute_max_drawdown(eq),
        "sharpe": compute_sharpe(rets, risk_free_rate=rf),
        "exposure": 1.0,
        "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1.0),
    }


def run_scaled_buy_and_hold(
    bh_equity: pd.Series,
    target_exposure: float,
    risk_free_rate: float = 0.06,
) -> dict[str, Any]:
    """Buy & Hold daily returns scaled by target_exposure (rest at 0% idle cash)."""
    bh_ret = bh_equity.pct_change().fillna(0.0)
    scaled_ret = bh_ret * target_exposure
    eq = float(bh_equity.iloc[0]) * (1.0 + scaled_ret).cumprod()
    eq.iloc[0] = float(bh_equity.iloc[0])
    return {
        "name": f"Buy & Hold ({target_exposure:.1%} exposure)",
        "equity": eq,
        "cagr": compute_cagr(eq),
        "max_drawdown": compute_max_drawdown(eq),
        "sharpe": compute_sharpe(scaled_ret.iloc[1:], risk_free_rate=risk_free_rate),
        "exposure": target_exposure,
        "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1.0),
    }


def run_sma200_benchmark(
    market_df: pd.DataFrame,
    cfg: dict[str, Any],
    start_date: str,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Causal 200-day SMA trend rule: close[t] > SMA200[t] -> long at t+1 open."""
    sma200 = market_df["close"].rolling(200, min_periods=200).mean()
    mdf = _slice_period(market_df, start_date, end_date)
    sma_slice = _slice_period(sma200.to_frame("sma200"), start_date, end_date)["sma200"]

    init_cap = float(cfg["risk"]["initial_capital"])
    costs_cfg = cfg["costs"]
    rf = float(cfg["evaluation"]["risk_free_rate"])

    cash = init_cap
    shares = 0
    pending: str | None = None
    eq_vals = []
    in_mkt = []

    for i in range(len(mdf)):
        op = float(mdf["open"].iloc[i])
        cl = float(mdf["close"].iloc[i])
        s = sma_slice.iloc[i]

        if pending == "BUY" and shares == 0:
            buy_fill, bcost1 = compute_buy_costs(1, op, costs_cfg)
            fee_rate = bcost1.explicit_fees / buy_fill
            qty = int(np.floor(cash / (buy_fill * (1.0 + fee_rate))))
            if qty > 0:
                _, bcost = compute_buy_costs(qty, op, costs_cfg)
                cash -= qty * buy_fill + bcost.explicit_fees
                shares = qty
        elif pending == "SELL" and shares > 0:
            sell_fill, scost = compute_sell_costs(shares, op, costs_cfg)
            cash += shares * sell_fill - scost.explicit_fees
            shares = 0
        pending = None

        if pd.notna(s):
            if shares == 0 and cl > float(s):
                pending = "BUY"
            elif shares > 0 and cl <= float(s):
                pending = "SELL"

        eq_vals.append(cash + shares * cl)
        in_mkt.append(shares > 0)

    eq = pd.Series(eq_vals, index=mdf.index, name="sma200_rule")
    rets = eq.pct_change().dropna()
    return {
        "name": "200-Day SMA Rule",
        "equity": eq,
        "cagr": compute_cagr(eq),
        "max_drawdown": compute_max_drawdown(eq),
        "sharpe": compute_sharpe(rets, risk_free_rate=rf),
        "exposure": float(np.mean(in_mkt)),
        "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1.0),
    }


def run_random_entry_benchmark(
    market_df: pd.DataFrame,
    system_result: BacktestResult,
    cfg: dict[str, Any],
    start_date: str,
    end_date: str | None = None,
) -> dict[str, Any]:
    """1,000 random-entry runs matching system trade count and holding durations."""
    mdf = _slice_period(market_df, start_date, end_date)
    ecfg = cfg["evaluation"]
    n_runs = int(ecfg["random_benchmark_runs"])
    seed = int(ecfg["seed"])
    rf = float(ecfg["risk_free_rate"])
    costs_cfg = cfg["costs"]
    init_cap = float(cfg["risk"]["initial_capital"])

    trades = system_result.trades
    n_days = len(mdf)
    if trades.empty or n_days < 10:
        return {
            "n_runs": n_runs,
            "mean_cagr": 0.0,
            "median_cagr": 0.0,
            "p05_cagr": 0.0,
            "p95_cagr": 0.0,
            "mean_sharpe": 0.0,
            "median_sharpe": 0.0,
            "p05_sharpe": 0.0,
            "p95_sharpe": 0.0,
            "system_cagr_percentile": 50.0,
            "system_sharpe_percentile": 50.0,
        }

    hold_lengths = trades["hold_days"].astype(int).tolist()
    n_trades = len(hold_lengths)
    opens = mdf["open"].to_numpy(dtype=float)
    closes = mdf["close"].to_numpy(dtype=float)

    # Approximate average position fraction of equity from system trades
    sys_summary = summarize_performance(
        system_result.equity_curve, trades, system_result.risk_summary, cfg
    )
    avg_pos_frac = min(
        1.0,
        float((trades["shares"] * trades["entry_price"]).mean() / init_cap),
    )

    rng = np.random.default_rng(seed)
    cagrs = np.empty(n_runs, dtype=float)
    sharpes = np.empty(n_runs, dtype=float)

    avg_hold = max(1, int(round(np.mean(hold_lengths))))
    # Precompute cost multipliers
    buy_fee_rate = compute_buy_costs(1, 100.0, costs_cfg)[1].explicit_fees / (
        100.0 * (1.0 + float(costs_cfg["slippage_pct"]))
    )
    slip = float(costs_cfg["slippage_pct"])
    sell_fee_rate = (
        float(costs_cfg["stt_sell_pct"])
        + float(costs_cfg["exchange_charge_pct"])
        + float(costs_cfg["sebi_fee_pct"])
    )
    sell_fee_rate += (
        float(costs_cfg["exchange_charge_pct"]) + float(costs_cfg["sebi_fee_pct"])
    ) * float(costs_cfg["gst_pct"])

    for r in range(n_runs):
        # Sample non-overlapping random entry indices matching trade count & hold length
        eq_arr = np.full(n_days, init_cap, dtype=float)
        cur_eq = init_cap
        # Place trades sequentially with random gaps
        max_start = max(1, n_days - avg_hold - 1)
        starts = np.sort(rng.integers(1, max_start + 1, size=n_trades))
        cursor = 1
        in_trade_mask = np.zeros(n_days, dtype=bool)
        for idx_t, st in enumerate(starts):
            s_idx = max(int(st), cursor)
            dur = hold_lengths[idx_t]
            e_idx = min(s_idx + dur, n_days - 1)
            if s_idx >= n_days - 1:
                break
            entry_p = opens[s_idx] * (1.0 + slip)
            alloc = cur_eq * avg_pos_frac
            shares = int(np.floor(alloc / (entry_p * (1.0 + buy_fee_rate))))
            if shares <= 0:
                cursor = e_idx + 1
                continue
            cost_in = shares * entry_p * (1.0 + buy_fee_rate)
            cash = cur_eq - cost_in
            for d in range(s_idx, e_idx):
                eq_arr[d] = cash + shares * closes[d]
                in_trade_mask[d] = True
            exit_p = opens[e_idx] * (1.0 - slip)
            proceeds = shares * exit_p * (1.0 - sell_fee_rate) - float(
                costs_cfg["dp_charge_sell_inr"]
            )
            cur_eq = cash + proceeds
            eq_arr[e_idx:] = cur_eq
            cursor = e_idx + 1

        eq_ser = pd.Series(eq_arr, index=mdf.index)
        cagrs[r] = compute_cagr(eq_ser)
        sharpes[r] = compute_sharpe(eq_ser.pct_change().dropna(), risk_free_rate=rf)

    return {
        "n_runs": n_runs,
        "mean_cagr": float(np.mean(cagrs)),
        "median_cagr": float(np.median(cagrs)),
        "p05_cagr": float(np.percentile(cagrs, 5)),
        "p95_cagr": float(np.percentile(cagrs, 95)),
        "mean_sharpe": float(np.mean(sharpes)),
        "median_sharpe": float(np.median(sharpes)),
        "p05_sharpe": float(np.percentile(sharpes, 5)),
        "p95_sharpe": float(np.percentile(sharpes, 95)),
        "system_cagr_percentile": float(np.mean(cagrs <= sys_summary["cagr"]) * 100.0),
        "system_sharpe_percentile": float(np.mean(sharpes <= sys_summary["sharpe"]) * 100.0),
    }


def run_ablation(
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    cfg: dict[str, Any],
    entry_threshold: float,
    exit_threshold: float,
    start_date: str,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Leave-one-factor-out ablation using frozen entry/exit thresholds."""
    base = run_backtest(
        market_df,
        factors_df,
        cfg,
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
        start_date=start_date,
        end_date=end_date,
    )
    base_sum = summarize_performance(base.equity_curve, base.trades, base.risk_summary, cfg)

    rows = [
        {
            "variant": "All 5 Factors (Baseline)",
            "dropped_factor": "None",
            "cagr": base_sum["cagr"],
            "sharpe": base_sum["sharpe"],
            "max_drawdown": base_sum["max_drawdown"],
            "trade_count": base_sum["trade_count"],
            "win_rate": base_sum["win_rate"],
            "delta_sharpe": 0.0,
            "delta_max_dd": 0.0,
            "delta_cagr": 0.0,
        }
    ]
    for col in FACTOR_COLUMNS:
        keep_cols = [c for c in FACTOR_COLUMNS if c != col]
        res = run_backtest(
            market_df,
            factors_df,
            cfg,
            entry_threshold=entry_threshold,
            exit_threshold=exit_threshold,
            start_date=start_date,
            end_date=end_date,
            factor_cols=keep_cols,
        )
        s = summarize_performance(res.equity_curve, res.trades, res.risk_summary, cfg)
        rows.append(
            {
                "variant": f"Without {col}",
                "dropped_factor": col,
                "cagr": s["cagr"],
                "sharpe": s["sharpe"],
                "max_drawdown": s["max_drawdown"],
                "trade_count": s["trade_count"],
                "win_rate": s["win_rate"],
                "delta_sharpe": s["sharpe"] - base_sum["sharpe"],
                "delta_max_dd": s["max_drawdown"] - base_sum["max_drawdown"],
                "delta_cagr": s["cagr"] - base_sum["cagr"],
            }
        )
    return pd.DataFrame(rows)


def run_cost_stress_tests(
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    cfg: dict[str, Any],
    entry_threshold: float,
    exit_threshold: float,
    start_date: str,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Stress test backtest at 1x, 2x, and 3x slippage."""
    rows = []
    for mult in (1.0, 2.0, 3.0):
        res = run_backtest(
            market_df,
            factors_df,
            cfg,
            entry_threshold=entry_threshold,
            exit_threshold=exit_threshold,
            start_date=start_date,
            end_date=end_date,
            slippage_mult=mult,
        )
        s = summarize_performance(res.equity_curve, res.trades, res.risk_summary, cfg)
        rows.append(
            {
                "slippage_mult": f"{int(mult)}x",
                "slippage_bps": float(cfg["costs"]["slippage_pct"]) * mult * 10000.0,
                "cagr": s["cagr"],
                "sharpe": s["sharpe"],
                "max_drawdown": s["max_drawdown"],
                "total_return": s["total_return"],
                "total_costs_inr": s["total_costs_inr"],
                "trade_count": s["trade_count"],
            }
        )
    return pd.DataFrame(rows)


def block_bootstrap_ci(
    daily_returns: pd.Series,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Circular block bootstrap 90% confidence intervals for CAGR and Sharpe."""
    ecfg = cfg["evaluation"]
    n_runs = int(ecfg["bootstrap_runs"])
    block_size = int(ecfg["bootstrap_block_size"])
    seed = int(ecfg["seed"])
    rf = float(ecfg["risk_free_rate"])

    rets = daily_returns.dropna().to_numpy(dtype=float)
    n = len(rets)
    if n < block_size:
        return {
            "cagr_p05": 0.0,
            "cagr_p50": 0.0,
            "cagr_p95": 0.0,
            "sharpe_p05": 0.0,
            "sharpe_p50": 0.0,
            "sharpe_p95": 0.0,
        }

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    cagrs = np.empty(n_runs, dtype=float)
    sharpes = np.empty(n_runs, dtype=float)

    for r in range(n_runs):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) % n for s in starts])[:n]
        sample = rets[idx]
        eq = pd.Series(np.concatenate([[1.0], np.cumprod(1.0 + sample)]))
        cagrs[r] = compute_cagr(eq)
        sharpes[r] = compute_sharpe(pd.Series(sample), risk_free_rate=rf)

    return {
        "cagr_p05": float(np.percentile(cagrs, 5)),
        "cagr_p50": float(np.percentile(cagrs, 50)),
        "cagr_p95": float(np.percentile(cagrs, 95)),
        "sharpe_p05": float(np.percentile(sharpes, 5)),
        "sharpe_p50": float(np.percentile(sharpes, 50)),
        "sharpe_p95": float(np.percentile(sharpes, 95)),
    }
