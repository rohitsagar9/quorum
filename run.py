"""Main pipeline runner reproducing original v1/v2 and post-hoc data-corrected v1/v2."""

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
    select_fear_variant_on_train,
)
from src.factors import compute_all_factors, get_active_factor_columns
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
    rf = float(cfg["evaluation"]["risk_free_rate"])
    bh_scaled_capital = run_scaled_buy_and_hold(
        bh["equity"],
        target_exposure=summary["avg_capital_invested_pct"],
        risk_free_rate=rf,
    )
    bh_scaled_capital["name"] = f"Buy & Hold ({summary['avg_capital_invested_pct']:.1%} avg capital)"
    bh_scaled_days = run_scaled_buy_and_hold(
        bh["equity"],
        target_exposure=summary["exposure"],
        risk_free_rate=rf,
    )
    bh_scaled_days["name"] = f"Buy & Hold ({summary['exposure']:.1%} days in market)"

    eq_df["bh_equity"] = bh["equity"].reindex(eq_df.index)
    eq_df["bh_scaled_equity"] = bh_scaled_capital["equity"].reindex(eq_df.index)
    eq_df["bh_scaled_days_equity"] = bh_scaled_days["equity"].reindex(eq_df.index)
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
        "buy_and_hold": {k: v for k, v in bh.items() if k != "equity"},
        "buy_and_hold_scaled": {k: v for k, v in bh_scaled_capital.items() if k != "equity"},
        "buy_and_hold_scaled_days": {k: v for k, v in bh_scaled_days.items() if k != "equity"},
        "sma200": {k: v for k, v in sma200.items() if k != "equity"},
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


def _prepare_inputs_and_diagnostics(
    config_path: str | Path,
    cfg: dict[str, Any],
    out_dir: Path,
    refresh_data: bool,
    etf_ticker: str | None,
    cache_prefix: str | None,
    patch_flat_zero_vol: bool,
    validate_flat_zero_vol: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load/build dataset, compute factors + composite, and save training factor diagnostics."""
    pcfg = cfg["periods"]
    market_df = build_dataset(
        config_path,
        force_refresh=refresh_data,
        etf_ticker=etf_ticker,
        cache_prefix=cache_prefix,
        patch_flat_zero_vol=patch_flat_zero_vol,
        validate_flat_zero_vol=validate_flat_zero_vol,
    )
    factors_df = compute_all_factors(market_df, cfg)
    composite_all = compute_composite(factors_df, active_cols=get_active_factor_columns(cfg))

    ftests = run_factor_tests(
        market_df, factors_df, start_date=pcfg["train_start"], end_date=pcfg["train_end"]
    )
    ft_dir = out_dir / "factor_tests"
    ft_dir.mkdir(parents=True, exist_ok=True)
    ftests["summary"].to_csv(ft_dir / "summary.csv", index=False)
    ftests["yearly"].to_csv(ft_dir / "yearly.csv", index=False)
    ftests["buckets"].to_csv(ft_dir / "buckets.csv", index=False)
    ftests["correlation"].to_csv(ft_dir / "correlation.csv")

    if cfg.get("factors", {}).get("f3_mode", "v1") != "v1" and etf_ticker is None:
        _, sel_df = select_fear_variant_on_train(
            market_df, cfg, pcfg["train_start"], pcfg["train_end"]
        )
        sel_df.drop(columns=["yearly_rhos"]).to_csv(
            ft_dir / "fear_variant_selection.csv", index=False
        )
    return market_df, factors_df, composite_all


def _resolve_thresholds(
    cfg: dict[str, Any],
    composite_all: pd.Series,
    phase: str,
    recalibrate: bool,
    label: str,
) -> tuple[float, float]:
    """Return frozen config thresholds or calibrate 70th/50th percentiles on 2012-2021."""
    ecfg = cfg["engine"]
    pcfg = cfg["periods"]
    if not recalibrate and ecfg.get("entry_threshold") is not None and ecfg.get("exit_threshold") is not None:
        return float(ecfg["entry_threshold"]), float(ecfg["exit_threshold"])
    if phase == "full" and not recalibrate:
        raise RuntimeError(
            "Refusing to run 'full' before entry_threshold and exit_threshold are frozen."
        )
    train_mask = (composite_all.index >= pd.Timestamp(pcfg["train_start"])) & (
        composite_all.index <= pd.Timestamp(pcfg["train_end"])
    )
    entry_thr, exit_thr = calibrate_thresholds(
        composite_all.loc[train_mask],
        float(ecfg["entry_percentile"]),
        float(ecfg["exit_percentile"]),
    )
    print(f"[{label}] Recomputed 2012-2021 thresholds: entry={entry_thr:.6f}, exit={exit_thr:.6f}")
    return entry_thr, exit_thr


def _run_and_save_period(
    name: str,
    title: str,
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    cfg: dict[str, Any],
    entry_thr: float,
    exit_thr: float,
    start_date: str,
    end_date: str | None,
    out_dir: Path,
    run_bootstrap: bool,
    run_random: bool,
    print_summary: bool = True,
) -> BacktestResult:
    """Run one period backtest, write outputs, and optionally print summary JSON."""
    res = run_backtest(
        market_df,
        factors_df,
        cfg,
        entry_threshold=entry_thr,
        exit_threshold=exit_thr,
        start_date=start_date,
        end_date=end_date,
    )
    payload = _save_period_outputs(
        name,
        res,
        market_df,
        factors_df,
        cfg,
        start_date,
        end_date,
        out_dir,
        run_bootstrap=run_bootstrap,
        run_random=run_random,
    )
    if print_summary:
        print(f"\n=== {title} ===")
        print(json.dumps(payload["summary"], indent=2))
    return res


def run_pipeline(
    config_path: str | Path = "config.yaml",
    phase: str = "full",
    refresh_data: bool = False,
    out_dir_override: str | Path | None = None,
    etf_ticker: str | None = None,
    cache_prefix: str | None = None,
    label: str = "SYSTEM",
    recalibrate: bool = False,
    patch_flat_zero_vol: bool = True,
    validate_flat_zero_vol: bool = True,
) -> None:
    cfg = load_config(config_path)
    pcfg = cfg["periods"]
    out_dir = Path(out_dir_override or cfg["evaluation"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    market_df, factors_df, composite_all = _prepare_inputs_and_diagnostics(
        config_path,
        cfg,
        out_dir,
        refresh_data,
        etf_ticker,
        cache_prefix,
        patch_flat_zero_vol,
        validate_flat_zero_vol,
    )
    entry_thr, exit_thr = _resolve_thresholds(cfg, composite_all, phase, recalibrate, label)

    _run_and_save_period(
        "train", f"[{label}] TRAIN SUMMARY", market_df, factors_df, cfg,
        entry_thr, exit_thr, pcfg["train_start"], pcfg["train_end"], out_dir,
        run_bootstrap=False, run_random=True,
    )
    _run_and_save_period(
        "validation", f"[{label}] VALIDATION SUMMARY", market_df, factors_df, cfg,
        entry_thr, exit_thr, pcfg["val_start"], pcfg["val_end"], out_dir,
        run_bootstrap=True, run_random=True,
    )
    if phase == "train_val":
        print(f"\n[{label} --phase train_val] 2024-2026 NOT executed.")
        return

    _run_and_save_period(
        "holdout", f"[{label}] 2024-2026 SUMMARY", market_df, factors_df, cfg,
        entry_thr, exit_thr, pcfg["holdout_start"], None, out_dir,
        run_bootstrap=True, run_random=True,
    )
    full_res = _run_and_save_period(
        "full", f"[{label}] FULL SUMMARY", market_df, factors_df, cfg,
        entry_thr, exit_thr, pcfg["train_start"], None, out_dir,
        run_bootstrap=False, run_random=False, print_summary=False,
    )

    latest_dec = full_res.decisions.iloc[-1].to_dict()
    latest_dec["entry_threshold"] = entry_thr
    latest_dec["exit_threshold"] = exit_thr
    with open(out_dir / "latest_decision.json", "w", encoding="utf-8") as f:
        json.dump(latest_dec, f, indent=2)
    print(f"\n[{label}] Latest ({latest_dec['date']}): {latest_dec['action']} | {latest_dec['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Factor Trading Decision System")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument("--out-dir", default=None, help="Override outputs directory.")
    parser.add_argument(
        "--phase",
        choices=["train_val", "full", "posthoc", "all"],
        default="all",
        help="'all' reproduces original v1, original v2, post-hoc corrected v1/v2, and JUNIORBEES appendix.",
    )
    parser.add_argument("--refresh-data", action="store_true", help="Force re-download.")
    args = parser.parse_args()

    if args.phase == "all":
        run_pipeline(
            "config.yaml", phase="full", refresh_data=args.refresh_data,
            out_dir_override="outputs", cache_prefix="orig_v1",
            label="v1 (Frozen Headline)", patch_flat_zero_vol=False, validate_flat_zero_vol=False,
        )
        if Path("config_v2.yaml").exists():
            run_pipeline(
                "config_v2.yaml", phase="full", refresh_data=False,
                out_dir_override="outputs/v2", cache_prefix="orig_v1",
                label="v2 (2024-2026 SEEN DATA)", patch_flat_zero_vol=False, validate_flat_zero_vol=False,
            )
            run_pipeline(
                "config.yaml", phase="full", refresh_data=args.refresh_data,
                out_dir_override="outputs/posthoc_v1",
                label="v1 (Post-Hoc Data Correction)", recalibrate=True,
                patch_flat_zero_vol=True, validate_flat_zero_vol=True,
            )
            run_pipeline(
                "config_v2.yaml", phase="full", refresh_data=False,
                out_dir_override="outputs/posthoc_v2",
                label="v2 (Post-Hoc Data Correction)", recalibrate=True,
                patch_flat_zero_vol=True, validate_flat_zero_vol=True,
            )
            run_pipeline(
                "config_v2.yaml", phase="full", refresh_data=False,
                out_dir_override="outputs/appendix_juniorbees",
                etf_ticker="JUNIORBEES.NS", cache_prefix="juniorbees",
                label="Appendix: JUNIORBEES.NS (Frozen v2, No Tuning)",
                patch_flat_zero_vol=False, validate_flat_zero_vol=False,
            )
    elif args.phase == "posthoc":
        run_pipeline(
            "config.yaml", phase="full", refresh_data=args.refresh_data,
            out_dir_override="outputs/posthoc_v1",
            label="v1 (Post-Hoc Data Correction)", recalibrate=True,
            patch_flat_zero_vol=True, validate_flat_zero_vol=True,
        )
        if Path("config_v2.yaml").exists():
            run_pipeline(
                "config_v2.yaml", phase="full", refresh_data=False,
                out_dir_override="outputs/posthoc_v2",
                label="v2 (Post-Hoc Data Correction)", recalibrate=True,
                patch_flat_zero_vol=True, validate_flat_zero_vol=True,
            )
    else:
        run_pipeline(
            args.config, phase=args.phase, refresh_data=args.refresh_data,
            out_dir_override=args.out_dir, label=Path(args.config).stem,
        )


if __name__ == "__main__":
    main()
