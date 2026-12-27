"""Factor tests, benchmarks, ablation, cost stress tests, and block bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.backtest import BacktestResult, run_backtest
from src.engine import compute_composite
from src.factors import FACTOR_COLUMNS, compute_all_factors, compute_atr, get_active_factor_columns
from src.metrics import (
    compute_cagr,
    compute_max_drawdown,
    compute_sharpe,
    summarize_performance,
)
from src.risk import (
    RiskManager,
    calculate_position_size,
    compute_buy_costs,
    compute_sell_costs,
)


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
    """1,000 random-entry runs using identical costs, ATR stops, sizing, pauses, and exposure."""
    atr_full = compute_atr(market_df, window=int(cfg["risk"]["atr_window"]))
    mdf = _slice_period(market_df, start_date, end_date)
    atr_slice = _slice_period(atr_full.to_frame("atr14"), start_date, end_date)["atr14"]

    ecfg = cfg["evaluation"]
    risk_cfg = cfg["risk"]
    costs_cfg = cfg["costs"]
    n_runs = int(ecfg["random_benchmark_runs"])
    seed = int(ecfg["seed"])
    rf = float(ecfg["risk_free_rate"])
    init_cap = float(risk_cfg["initial_capital"])

    trades = system_result.trades
    n_days = len(mdf)
    if trades.empty or n_days < 10:
        return {
            "n_runs": n_runs,
            "target_exposure": 0.0,
            "mean_random_exposure": 0.0,
            "mean_random_hold_days": 0.0,
            "mean_random_trades": 0.0,
            "permanent_stop_rate": 0.0,
            "mean_cagr": 0.0,
            "median_cagr": 0.0,
            "p05_cagr": 0.0,
            "p95_cagr": 0.0,
            "p05_max_drawdown": 0.0,
            "median_max_drawdown": 0.0,
            "p95_max_drawdown": 0.0,
            "mean_sharpe_rf0": 0.0,
            "median_sharpe_rf0": 0.0,
            "p05_sharpe_rf0": 0.0,
            "p95_sharpe_rf0": 0.0,
            "mean_sharpe": 0.0,
            "median_sharpe": 0.0,
            "p05_sharpe": 0.0,
            "p95_sharpe": 0.0,
            "system_cagr_percentile": 50.0,
            "system_max_drawdown_percentile": 50.0,
            "system_sharpe_rf0_percentile": 50.0,
            "system_sharpe_percentile": 50.0,
        }

    opens = mdf["open"].to_numpy(dtype=float)
    lows = mdf["low"].to_numpy(dtype=float)
    closes = mdf["close"].to_numpy(dtype=float)
    atrs = atr_slice.to_numpy(dtype=float)
    dates_str = [d.strftime("%Y-%m-%d") for d in mdf.index]

    sys_summary = summarize_performance(
        system_result.equity_curve, trades, system_result.risk_summary, cfg
    )
    target_exp = float(sys_summary["exposure"])
    sig_exits = trades[trades["exit_rule"].isin(["COMPOSITE_EXIT", "TIME_EXIT"])][
        "hold_days"
    ].to_numpy(dtype=int)
    if len(sig_exits) == 0:
        sig_exits = trades["hold_days"].to_numpy(dtype=int)
    mean_hold = float(trades["hold_days"].mean())

    def _simulate_once(
        rng: np.random.Generator, p_enter: float
    ) -> tuple[np.ndarray, float, int, float, bool]:
        cash = init_cap
        shares = 0
        stop_price = 0.0
        hold_days = 0
        target_hold = 1
        pending: str | None = None
        pending_atr = float("nan")
        rm = RiskManager(risk_cfg)
        prev_eq = init_cap
        eq_arr = np.empty(n_days, dtype=float)
        in_mkt = 0
        n_tr = 0
        holds: list[int] = []

        for i in range(n_days):
            op, lo, cl, atr = opens[i], lows[i], closes[i], atrs[i]
            dstr = dates_str[i]
            rm.start_of_day(dstr, prev_eq)

            if pending == "SELL" and shares > 0:
                sf, sc = compute_sell_costs(shares, op, costs_cfg)
                cash += shares * sf - sc.explicit_fees
                holds.append(hold_days)
                n_tr += 1
                shares = 0
                hold_days = 0
                stop_price = 0.0
            elif pending == "BUY" and shares == 0:
                bf_est, _ = compute_buy_costs(1, op, costs_cfg)
                qty, init_stop = calculate_position_size(
                    prev_eq,
                    cash,
                    bf_est,
                    pending_atr,
                    risk_cfg,
                    costs_cfg,
                    half_size=rm.half_size_mode,
                )
                if qty > 0:
                    bf, bc = compute_buy_costs(qty, op, costs_cfg)
                    outflow = qty * bf + bc.explicit_fees
                    if outflow <= cash + 1e-6:
                        cash -= outflow
                        shares = qty
                        stop_price = init_stop
                        hold_days = 0
                        target_hold = int(rng.choice(sig_exits))
            pending = None

            if shares > 0:
                hold_days += 1
                stop_raw = None
                if op <= stop_price:
                    stop_raw = op
                elif lo <= stop_price:
                    stop_raw = stop_price
                if stop_raw is not None:
                    sf, sc = compute_sell_costs(shares, stop_raw, costs_cfg)
                    cash += shares * sf - sc.explicit_fees
                    holds.append(hold_days)
                    n_tr += 1
                    shares = 0
                    hold_days = 0
                    stop_price = 0.0

            eq = cash + shares * cl
            forced = rm.update_end_of_day(dstr, eq, has_position=(shares > 0))

            if i + 1 < n_days:
                if forced is not None and shares > 0:
                    pending = "SELL"
                elif shares > 0 and (hold_days >= rm.max_hold_days or hold_days >= target_hold):
                    pending = "SELL"
                elif shares == 0 and np.isfinite(atr) and atr > 0:
                    if rm.entry_block_reason() is None and rng.random() < p_enter:
                        pending = "BUY"
                        pending_atr = atr

            if shares > 0:
                in_mkt += 1
            eq_arr[i] = eq
            prev_eq = eq

        return (
            eq_arr,
            in_mkt / float(n_days),
            n_tr,
            (float(np.mean(holds)) if holds else 0.0),
            bool(rm.permanently_stopped),
        )

    # Calibrate entry probability via 80 pilot runs so random exposure matches system exposure
    p_guess = min(0.5, max(0.01, target_exp / max(1e-6, (1.0 - target_exp) * mean_hold)))
    pilot_rng = np.random.default_rng(seed + 999)
    pilot_exps = [_simulate_once(pilot_rng, p_guess)[1] for _ in range(80)]
    mean_pilot_exp = float(np.mean(pilot_exps))
    if mean_pilot_exp > 1e-4:
        cur_odds = mean_pilot_exp / max(1e-6, 1.0 - mean_pilot_exp)
        tgt_odds = target_exp / max(1e-6, 1.0 - target_exp)
        p_enter = min(0.8, max(0.005, p_guess * (tgt_odds / cur_odds)))
    else:
        p_enter = p_guess

    rng = np.random.default_rng(seed)
    cagrs = np.empty(n_runs, dtype=float)
    maxdds = np.empty(n_runs, dtype=float)
    sharpes_rf0 = np.empty(n_runs, dtype=float)
    sharpes_rf6 = np.empty(n_runs, dtype=float)
    exps = np.empty(n_runs, dtype=float)
    tr_cnts = np.empty(n_runs, dtype=float)
    perm_stops = np.empty(n_runs, dtype=bool)
    h_means: list[float] = []

    for r in range(n_runs):
        eq_arr, exp, n_tr, hm, pstop = _simulate_once(rng, p_enter)
        eq_ser = pd.Series(eq_arr, index=mdf.index)
        rets = eq_ser.pct_change().iloc[1:]
        cagrs[r] = compute_cagr(eq_ser)
        maxdds[r] = compute_max_drawdown(eq_ser)
        sharpes_rf0[r] = compute_sharpe(rets, risk_free_rate=0.0)
        sharpes_rf6[r] = compute_sharpe(rets, risk_free_rate=rf)
        exps[r] = exp
        tr_cnts[r] = n_tr
        perm_stops[r] = pstop
        if hm > 0:
            h_means.append(hm)

    return {
        "n_runs": n_runs,
        "target_exposure": target_exp,
        "mean_random_exposure": float(np.mean(exps)),
        "mean_random_hold_days": float(np.mean(h_means)) if h_means else 0.0,
        "mean_random_trades": float(np.mean(tr_cnts)),
        "permanent_stop_rate": float(np.mean(perm_stops)),
        "mean_cagr": float(np.mean(cagrs)),
        "median_cagr": float(np.median(cagrs)),
        "p05_cagr": float(np.percentile(cagrs, 5)),
        "p95_cagr": float(np.percentile(cagrs, 95)),
        "p05_max_drawdown": float(np.percentile(maxdds, 5)),
        "median_max_drawdown": float(np.percentile(maxdds, 50)),
        "p95_max_drawdown": float(np.percentile(maxdds, 95)),
        "mean_sharpe_rf0": float(np.mean(sharpes_rf0)),
        "median_sharpe_rf0": float(np.median(sharpes_rf0)),
        "p05_sharpe_rf0": float(np.percentile(sharpes_rf0, 5)),
        "p95_sharpe_rf0": float(np.percentile(sharpes_rf0, 95)),
        "mean_sharpe": float(np.mean(sharpes_rf6)),
        "median_sharpe": float(np.median(sharpes_rf6)),
        "p05_sharpe": float(np.percentile(sharpes_rf6, 5)),
        "p95_sharpe": float(np.percentile(sharpes_rf6, 95)),
        "system_cagr_percentile": float(np.mean(cagrs <= sys_summary["cagr"]) * 100.0),
        "system_max_drawdown_percentile": float(
            np.mean(maxdds <= sys_summary["max_drawdown"]) * 100.0
        ),
        "system_sharpe_rf0_percentile": float(
            np.mean(sharpes_rf0 <= sys_summary["sharpe_rf0"]) * 100.0
        ),
        "system_sharpe_percentile": float(
            np.mean(sharpes_rf6 <= sys_summary["sharpe"]) * 100.0
        ),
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
    active_cols = get_active_factor_columns(cfg)
    base = run_backtest(
        market_df,
        factors_df,
        cfg,
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
        start_date=start_date,
        end_date=end_date,
        factor_cols=active_cols,
    )
    base_sum = summarize_performance(base.equity_curve, base.trades, base.risk_summary, cfg)

    rows = [
        {
            "variant": f"All {len(active_cols)} Factors (Baseline)",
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
    for col in active_cols:
        keep_cols = [c for c in active_cols if c != col]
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


def select_fear_variant_on_train(
    market_df: pd.DataFrame,
    cfg: dict[str, Any],
    train_start: str,
    train_end: str,
) -> tuple[str, pd.DataFrame]:
    """Compare v1, removed, and flipped Fear variants on 2012-2021 ONLY.

    Ranks by resulting COMPOSITE score against non-overlapping 5-day forward returns
    from t+1 open: primary = count of training years with rho > 0, secondary = full-train rho.
    Tie-breaker: keep 'v1'.
    """
    fwd_5d = (market_df["close"].shift(-5) / market_df["open"].shift(-1) - 1.0).rename("fwd_5d")
    rows = []
    for variant in ("v1", "removed", "flipped"):
        vcfg = {
            **cfg,
            "factors": {**cfg["factors"], "f3_mode": variant},
        }
        fdf = compute_all_factors(market_df, vcfg)
        active = get_active_factor_columns(vcfg)
        comp = compute_composite(fdf, active_cols=active)

        mask = (comp.index >= pd.Timestamp(train_start)) & (comp.index <= pd.Timestamp(train_end))
        sub = pd.concat([comp.loc[mask], fwd_5d.loc[mask]], axis=1).dropna()
        nonov = sub.iloc[::5]
        rho_nonov, p_nonov = spearmanr(nonov["composite"], nonov["fwd_5d"])

        pos_years = 0
        total_years = 0
        yearly_rhos: dict[int, float] = {}
        for yr, grp in nonov.groupby(nonov.index.year):
            if len(grp) < 10 or grp["composite"].nunique() < 3:
                continue
            r_yr, _ = spearmanr(grp["composite"], grp["fwd_5d"])
            if np.isnan(r_yr):
                continue
            total_years += 1
            yearly_rhos[int(yr)] = float(r_yr)
            if r_yr > 0:
                pos_years += 1

        rows.append(
            {
                "variant": variant,
                "active_factors": len(active),
                "positive_years_nonoverlap": pos_years,
                "total_years": total_years,
                "spearman_nonoverlap_5d": float(rho_nonov),
                "p_value_nonoverlap": float(p_nonov),
                "n_nonoverlap": int(len(nonov)),
                "yearly_rhos": yearly_rhos,
            }
        )

    res_df = pd.DataFrame(rows)
    # Sort by primary (positive_years_nonoverlap desc), secondary (spearman_nonoverlap_5d desc),
    # tie-breaker: v1 preferred (priority 0 for v1, 1 for others)
    res_df["_tie_pref"] = res_df["variant"].map(lambda v: 0 if v == "v1" else 1)
    res_df["_rho_round"] = res_df["spearman_nonoverlap_5d"].round(6)
    res_df = res_df.sort_values(
        by=["positive_years_nonoverlap", "_rho_round", "_tie_pref"],
        ascending=[False, False, True],
    ).drop(columns=["_tie_pref", "_rho_round"]).reset_index(drop=True)
    winner = str(res_df.iloc[0]["variant"])
    return winner, res_df
