# 5-Factor Trading Decision System (NIFTYBEES)

A transparent, causal, daily 5-factor trading decision system and backtest for `NIFTYBEES.NS` (Nifty 50 ETF on NSE), built with strict train/validation/holdout separation, hard risk limits, transaction cost modeling, and a Streamlit + Plotly dashboard.

## Quickstart (Fresh Clone)

Cached input CSVs (`data/*.csv`, original and corrected through `2026-12-24`) are committed in the repository so a fresh clone reproduces all outputs offline without depending on Yahoo Finance or NSE:

```bash
pip install -r requirements.txt
python run.py
python -m streamlit run app.py
python -m pytest -v
```

> Note: On Windows if `Scripts/` is not on `PATH`, invoke `python -m pytest` and `python -m streamlit run app.py`. Both configs set `end_date: "2026-12-25"` because `yfinance` treats `end` as exclusive, so the last bar is `2026-12-24`.

## Project Layout

```text
config.yaml          Frozen v1 parameters, thresholds, risk limits, and NSE cost rates (untouched)
config_v2.yaml       Frozen v2 parameters (flipped F3, 30% position cap, recomputed train thresholds)
V2_PLAN.md           Pre-registered v2 design and evaluation rules
data/                Committed cached input CSVs (original & NSE-corrected NIFTYBEES, India VIX, S&P 500, JUNIORBEES)
run.py               End-to-end runner reproducing original v1 (outputs/), posthoc_v1, v2, posthoc_v2, and JUNIORBEES appendix
app.py               Streamlit + Plotly dashboard opening on Original v1 (Headline) with Corrected v1 alongside it, and v2/JUNIORBEES under Experiments
src/
  data.py            Loads/downloads NIFTYBEES.NS, ^INDIAVIX, ^GSPC; patches Dec 2019 split glitch & flat/zero-vol bars from NSE Bhavcopy
  factors.py         Pure causal functions for F1-F5 (each bounded in [-1, 1]) and ATR14
  engine.py          Equal-weight composite, threshold calibration, action, plain-English reason
  risk.py            1% ATR sizing, NSE cost + slippage model, drawdown pause, permanent stop, monthly target
  backtest.py        Daily event loop (signal computed overnight before day t+1 open -> fill at day t+1 open)
  metrics.py         CAGR, Sharpe, drawdown, monthly/annual tables, 6% idle-cash sensitivity line
  evaluate.py        Training factor tests, Buy & Hold / SMA200 / 1,000 random runs, ablation, stress tests, bootstrap
tests/               Data validation, no-lookahead truncation, hand-calculated trade math, risk limits, and app tests
REPORT.md            One-page design, results, limits, and excluded items summary
AI_LOG.md            Honest log of real bugs/quirks encountered, how they were caught, and what changed
```

## Five Factors & Timing

1. **F1 Trend:** `clip((close - SMA100) / (5 * ATR14))`
2. **F2 Pullback:** `clip((50 - RSI5) / 30)` (positive scores zeroed when `close < SMA100`)
3. **F3 Fear Regime:** `1 - 2 * percentile_252(India VIX)`
4. **F4 Global Cue:** `clip(zscore_252(S&P 500 daily return) / 2)` — uses the **same-date `t` S&P 500 session** (closes overnight `~01:30–02:30 IST` before the `t+1` NSE open), so the final signal/decision is made overnight before the next NSE open. **Limitation:** because US returns are reindexed onto the NSE trading calendar, US sessions falling on Indian market holidays are skipped.
5. **F5 Tug-of-War:** `clip(zscore_252(sum_10(intraday) - sum_10(overnight)) / 2)` (Lou, Polk & Skouras variant; fallback specified in our build plan, selected in Phase 1 after NSE bulk participant-OI downloads hit Akamai `403` rate-limits)

## Live-Call Configuration Guide

All strategy parameters live in `config.yaml` and `src/`:
- **Move the BUY threshold:** edit `engine.entry_threshold` in `config.yaml`.
- **Change stop to `3 × ATR`:** edit `risk.stop_atr_mult` in `config.yaml`.
- **Add a cost:** edit `costs` in `config.yaml` (used by `src/risk.py`).
- **Swap a factor:** edit or replace a pure function in `src/factors.py` and update `FACTOR_COLUMNS`.
- **Block entries above a VIX level:** add a check on `vix_close` in `src/backtest.py` before passing `entry_block_reason` to `decide_action()`.
