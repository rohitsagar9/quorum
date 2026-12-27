"""Main pipeline runner for 5-Factor Trading Decision System."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.backtest import BacktestResult, run_backtest
from src.data import build_dataset, load_config
from src.engine import calibrate_thresholds, compute_composite
from src.evaluate import (
    block_bootstrap_ci,
    run_ablation,
    run_buy_and_hold,
    run_cost_stress_tests,
    run_factor_tests,
    run_random_entry_benchmark,
    run_scaled_buy_and_hold,
    run_sma200_benchmark,
)
from src.factors import compute_all_factors
from src.metrics import (
    compute_equity_with_cash_yield,
    compute_periodic_returns,
    summarize_performance,
)


def _save_period_outputs(
    name: str,
    res: BacktestResult,
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    cfg: dict[str, Any],
    start_date: str,
    end_date: str | None,
    out_dir: Path,
    run_bootstrap: bool = False,
    run_random: bool = True,
) -> dict[str, Any]:
    pdir = out_dir / name
    pdir.mkdir(parents=True, exist_ok=True)

    summary = summarize_performance(res.equity_curve, res.trades, res.risk_summary, cfg)
    eq_df = res.equity_curve.copy()
    eq_df["equity_with_cash"] = compute_equity_with_cash_yield(
        res.equity_curve, float(cfg["evaluation"]["cash_return_rate"])
    )

    bh = run_buy_and_hold(market_df, cfg, start_date, end_date)
    sma200 = run_sma200_benchmark(market_df, cfg, start_date, end_date)
    bh_scaled = run_scaled_buy_and_hold(
        bh["equity"],
        target_exposure=summary["exposure"],
        risk_free_rate=float(cfg["evaluation"]["risk_free_rate"]),
    )

    eq_df["bh_equity"] = bh["equity"].reindex(eq_df.index)
    eq_df["bh_scaled_equity"] = bh_scaled["equity"].reindex(eq_df.index)
    eq_df["sma200_equity"] = sma200["equity"].reindex(eq_df.index)
    eq_df.to_csv(pdir / "equity_curve.csv")

    res.trades.to_csv(pdir / "trades.csv", index=False)
    res.decisions.to_csv(pdir / "decisions.csv", index=False)

    annual_df, monthly_df = compute_periodic_returns(res.equity_curve)
    annual_df.to_csv(pdir / "annual_returns.csv", index=False)
    monthly_df.to_csv(pdir / "monthly_returns.csv", index=False)

    ablation_df = run_ablation(
        market_df,
        factors_df,
        cfg,
        entry_threshold=res.entry_threshold,
        exit_threshold=res.exit_threshold,
        start_date=start_date,
        end_date=end_date,
    )
    ablation_df.to_csv(pdir / "ablation.csv", index=False)

    stress_df = run_cost_stress_tests(
        market_df,
        factors_df,
        cfg,
        entry_threshold=res.entry_threshold,
        exit_threshold=res.exit_threshold,
        start_date=start_date,
        end_date=end_date,
    )
    stress_df.to_csv(pdir / "stress_tests.csv", index=False)

    benchmarks = {
        "buy_and_hold": {
            k: v for k, v in bh.items() if k != "equity"
        },
        "buy_and_hold_scaled": {
            k: v for k, v in bh_scaled.items() if k != "equity"
        },
        "sma200": {
            k: v for k, v in sma200.items() if k != "equity"
        },
    }
    if run_random:
        benchmarks["random_entry"] = run_random_entry_benchmark(
            market_df, res, cfg, start_date, end_date
        )

    bootstrap = {}
    if run_bootstrap:
        rets = res.equity_curve["daily_return"].iloc[1:]
        bootstrap = block_bootstrap_ci(rets, cfg)

    payload = {
        "summary": summary,
        "risk": res.risk_summary,
        "benchmarks": benchmarks,
        "bootstrap": bootstrap,
        "entry_threshold": res.entry_threshold,
        "exit_threshold": res.exit_threshold,
    }
    with open(pdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Factor Trading Decision System")
    parser.add_argument(
        "--phase",
        choices=["train_val", "full"],
        default="full",
        help="'train_val' runs only through validation (never touches holdout); 'full' runs frozen config through holdout.",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Force re-download of market data.",
    )
    args = parser.parse_args()

    cfg = load_config("config.yaml")
    pcfg = cfg["periods"]
    ecfg = cfg["engine"]
    out_dir = Path(cfg["evaluation"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    market_df = build_dataset("config.yaml", force_refresh=args.refresh_data)
    factors_df = compute_all_factors(market_df, cfg)
    composite_all = compute_composite(factors_df)

    # Phase 5: Training-only factor diagnostics (never uses val/holdout)
    ftests = run_factor_tests(
        market_df,
        factors_df,
        start_date=pcfg["train_start"],
        end_date=pcfg["train_end"],
    )
    ft_dir = out_dir / "factor_tests"
    ft_dir.mkdir(parents=True, exist_ok=True)
    ftests["summary"].to_csv(ft_dir / "summary.csv", index=False)
    ftests["yearly"].to_csv(ft_dir / "yearly.csv", index=False)
    ftests["buckets"].to_csv(ft_dir / "buckets.csv", index=False)
    ftests["correlation"].to_csv(ft_dir / "correlation.csv")

    print("\n=== FACTOR TESTS (TRAINING: 2012-2021) ===")
    print(ftests["summary"].to_string(index=False))
    print("\n=== FACTOR CORRELATION MATRIX (TRAINING) ===")
    print(ftests["correlation"].round(3).to_string())

    # Calibrate thresholds from training composite distribution only
    train_mask = (composite_all.index >= pd.Timestamp(pcfg["train_start"])) & (
        composite_all.index <= pd.Timestamp(pcfg["train_end"])
    )
    train_comp = composite_all.loc[train_mask]

    if ecfg.get("entry_threshold") is not None and ecfg.get("exit_threshold") is not None:
        entry_thr = float(ecfg["entry_threshold"])
        exit_thr = float(ecfg["exit_threshold"])
        print(f"\nUsing frozen thresholds from config.yaml: entry={entry_thr:.6f}, exit={exit_thr:.6f}")
    else:
        if args.phase == "full":
            raise RuntimeError(
                "Refusing to run 'full' (including holdout) before entry_threshold and exit_threshold "
                "are frozen in config.yaml. Run with '--phase train_val' first."
            )
        entry_pct = float(ecfg["entry_percentile"])
        exit_pct = float(ecfg["exit_percentile"])
        entry_thr, exit_thr = calibrate_thresholds(train_comp, entry_pct, exit_pct)
        print(
            f"\nCalibrated thresholds from train composite (p{int(entry_pct)}/p{int(exit_pct)}): "
            f"entry={entry_thr:.6f}, exit={exit_thr:.6f}"
        )

    # Run Train backtest
    train_res = run_backtest(
        market_df,
        factors_df,
        cfg,
        entry_threshold=entry_thr,
        exit_threshold=exit_thr,
        start_date=pcfg["train_start"],
        end_date=pcfg["train_end"],
    )

    # Rule: if training gives fewer than 60 round trips and thresholds aren't already frozen, lower entry to 60th pct
    if (
        ecfg.get("entry_threshold") is None
        and len(train_res.trades) < int(ecfg["min_train_trades"])
        and float(ecfg["entry_percentile"]) > 60.0
    ):
        print(
            f"Training trades = {len(train_res.trades)} < {ecfg['min_train_trades']}; "
            "lowering entry percentile to 60th percentile per protocol."
        )
        entry_thr, exit_thr = calibrate_thresholds(
            train_comp, 60.0, float(ecfg["exit_percentile"])
        )
        train_res = run_backtest(
            market_df,
            factors_df,
            cfg,
            entry_threshold=entry_thr,
            exit_threshold=exit_thr,
            start_date=pcfg["train_start"],
            end_date=pcfg["train_end"],
        )

    train_payload = _save_period_outputs(
        "train",
        train_res,
        market_df,
        factors_df,
        cfg,
        pcfg["train_start"],
        pcfg["train_end"],
        out_dir,
        run_bootstrap=False,
        run_random=True,
    )
    print("\n=== TRAIN SUMMARY ===")
    print(json.dumps(train_payload["summary"], indent=2))

    # Run Validation backtest
    val_res = run_backtest(
        market_df,
        factors_df,
        cfg,
        entry_threshold=entry_thr,
        exit_threshold=exit_thr,
        start_date=pcfg["val_start"],
        end_date=pcfg["val_end"],
    )
    val_payload = _save_period_outputs(
        "validation",
        val_res,
        market_df,
        factors_df,
        cfg,
        pcfg["val_start"],
        pcfg["val_end"],
        out_dir,
        run_bootstrap=True,
        run_random=True,
    )
    print("\n=== VALIDATION SUMMARY ===")
    print(json.dumps(val_payload["summary"], indent=2))

    if args.phase == "train_val":
        print("\n[--phase train_val] Holdout NOT executed. Inspect results, freeze thresholds in config.yaml, tag 'frozen', then run 'python run.py'.")
        return

    # Phase 6+: Holdout (2024 onward) — run only once frozen
    holdout_res = run_backtest(
        market_df,
        factors_df,
        cfg,
        entry_threshold=entry_thr,
        exit_threshold=exit_thr,
        start_date=pcfg["holdout_start"],
        end_date=None,
    )
    holdout_payload = _save_period_outputs(
        "holdout",
        holdout_res,
        market_df,
        factors_df,
        cfg,
        pcfg["holdout_start"],
        None,
        out_dir,
        run_bootstrap=True,
        run_random=True,
    )
    print("\n=== HOLDOUT SUMMARY (2024 ONWARD) ===")
    print(json.dumps(holdout_payload["summary"], indent=2))

    # Full continuous run (2012 -> latest) for Today view and overall equity curve
    full_res = run_backtest(
        market_df,
        factors_df,
        cfg,
        entry_threshold=entry_thr,
        exit_threshold=exit_thr,
        start_date=pcfg["train_start"],
        end_date=None,
    )
    _save_period_outputs(
        "full",
        full_res,
        market_df,
        factors_df,
        cfg,
        pcfg["train_start"],
        None,
        out_dir,
        run_bootstrap=False,
        run_random=False,
    )

    # Save latest decision snapshot for Streamlit Today page
    latest_dec = full_res.decisions.iloc[-1].to_dict()
    latest_dec["entry_threshold"] = entry_thr
    latest_dec["exit_threshold"] = exit_thr
    with open(out_dir / "latest_decision.json", "w", encoding="utf-8") as f:
        json.dump(latest_dec, f, indent=2)
    print(f"\nLatest decision ({latest_dec['date']}): {latest_dec['action']} | {latest_dec['reason']}")


if __name__ == "__main__":
    main()
