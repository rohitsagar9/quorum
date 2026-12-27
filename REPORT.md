# 5-Factor Trading Decision System — Design & Evaluation Report (v1 Frozen)

## 1. Design Overview & Five Hypotheses
**Product & Timing:** `NIFTYBEES.NS` (Nifty 50 ETF on NSE), daily bars (`2011-01-03` to `2026-12-24`), long-only (`BUY`, `SELL`, `HOLD`, `STAY OUT`), starting capital `₹10,00,000`, no leverage. Signals are computed strictly after day $t$ closes using only data available before day $t+1$ open, and all orders fill at day $t+1$ open. Data splits: **Training** (`2012-01-01` to `2021-12-31`), **Validation** (`2022-01-01` to `2023-12-31`), and **Holdout** (`2024-01-01` to `2026-12-24`, locked under git tag `frozen` at commit `04e883a` and run once). `git diff 04e883a 660ed46` confirms zero changes to `src/`, `config.yaml`, `run.py`, or core strategy/risk tests after freezing.

Each factor maps to `[-1, +1]`; `composite` is their equal-weight mean.

| Factor | Formula | Hypothesis |
|---|---|---|
| **F1: Trend** | $\text{clip}((\text{close} - \text{SMA}_{100}) / (5 \times \text{ATR}_{14}))$ | Trends persist; ATR scaling adapts to volatility regimes. |
| **F2: Pullback** | $\text{clip}((50 - \text{RSI}_5) / 30)$; clamped to $0$ if positive and $\text{close} < \text{SMA}_{100}$ | Short-term dips recover in uptrends; avoid catching falling knives in downtrends. |
| **F3: Fear Regime** | $1 - 2 \times \text{percentile}_{252}(\text{India VIX})$ | Elevated implied volatility signals higher tail risk per trade. |
| **F4: Global Cue** | $\text{clip}(z_{252}(\text{S\&P 500 daily return}) / 2)$ | US closes before India opens next day and drives overnight risk appetite. |
| **F5: Tug-of-War (Own / Plan Fallback)** | $\text{clip}(z_{252}(\sum_{10}\text{intraday} - \sum_{10}\text{overnight}) / 2)$ | Intraday vs. overnight return clientele divergence (Lou, Polk & Skouras, 2019). Fallback from our own build plan (`PLAN (3).md`), used after Phase 1 bulk NSE participant-OI downloads hit Akamai `403` rate-limits. |

**Decision Rules:** Entry threshold (`+0.1613`, 70th percentile of training composite) and exit threshold (`+0.0265`, 50th percentile) were calibrated solely on `2012–2021` composite scores (`133` training round trips $\ge 60$ minimum) and frozen before running validation or holdout.

**Risk & Costs:** Stop = $\text{entry} - 2 \times \text{ATR}_{14}$ (gap-downs below stop fill at open); size = $\lfloor \min(1\% \times \text{equity} / (2 \times \text{ATR}_{14}), \text{equity}/\text{entry}) \rfloor$; 8% peak drawdown triggers exit + 20-trading-day pause + half-size trading until a new equity peak; **10% permanent stop (`<= ₹9,00,000`) is measured from starting capital (`₹10,00,000`), not from peak equity**; +1.5% monthly return blocks new entries that month; 20-day time exit. Costs include STT (`0.001%` sell), stamp duty (`0.015%` buy), NSE/SEBI charges (`0.0032%`), 18% GST on exchange/SEBI fees, `₹16` DP fee per sell, and `0.05%` per-side slippage. Income tax is excluded.

---

## 2. Backtest Results (Idle Cash Sensitivity = 6.0% p.a.)

| Period | Final Equity (0% cash) | CAGR (0% / 6% cash) | Sharpe (`rf=0%` / `rf=6%`) | Max DD | Exposure | Trades (Win%) | Raw Gross PnL | Total Costs (Slip + Fees) | Net Realized PnL | Worst Trade | Target Months (+1.5%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train (2012–2021)** | ₹11,65,181 | +1.58% / +5.77% | +0.43 / -1.11 | -9.11% | 35.9% | 133 (47.4%) | +₹2,43,466 | ₹78,286 | +₹1,65,181 | -14.95% (-₹18,368) | 16 |
| **Validation (2022–2023)** | ₹9,18,479 | -4.26% / +1.00% | -0.96 / -2.28 | -10.55% | 39.4% | 29 (34.5%) | -₹74,876 | ₹6,645 | -₹81,521 | -12.41% (-₹53,459) | 0 |
| **Holdout (2024–2026)** | ₹9,31,594 | -2.41% / +2.55% | -0.78 / -2.68 | -10.03% | 33.4% | 43 (48.8%) | -₹44,297 | ₹20,087 | -₹64,384 | -3.38% (-₹14,981) | 1 |
| **Continuous (2012–2026)** | ₹10,45,365 | +0.30% / +4.50% | +0.11 / -1.66 | **-18.25%** | 35.7% | 209 (45.9%) | +₹1,47,398 | ₹97,526 | +₹49,873 | -14.95% (-₹30,923) | 17 |

- **Continuous Drawdown & Permanent Stop Note:** On the continuous `2012–2026` run, drawdown from the 2021 peak (`₹12,78,742`) reached **-18.25%** (triggering a second drawdown pause on `2025-10-16` at **-15.19%** drawdown). Because the 10% permanent stop (`<= ₹9,00,000`) is measured from starting capital (`₹10,00,000`) rather than peak equity, it was never triggered (`min equity = ₹9,99,951` in Train, `₹9,15,882` in Validation, `₹9,31,594` in Holdout).
- **`2022-12-08` Validation Gap Audit:** Official NSE Bhavcopy (`cm08DEC2022bhav.csv.zip`, `sec_bhavdata_full_08122022.csv`) confirms `NIFTYBEES` traded `OPEN = ₹176.50`, `LOW = ₹176.50`, `CLOSE = ₹203.62`, `VOL = 1,374,081` (`PREV_CLOSE = ₹202.87`). That stray `-13%` opening tick triggered `STOP_LOSS_GAP` (`-₹53,459.14`). Official validation keeps this trade; an accounting exclusion of that single trade's PnL would yield `₹9,71,938` (`-1.45%` CAGR, `-4.50%` Max DD, Sharpe `-0.81` at `rf=0%` / `-4.08` at `rf=6%`).
- **Holdout Annual Breakdown:** 2024: `+1.23%` (max DD `-3.38%`, target hit `2024-09`); 2025: `-5.42%` (max DD `-6.85%`); 2026 (through Dec 24): `-2.70%` (max DD `-2.98%`, 8% pause triggered `2026-01-09` at `-8.09%` from `₹10,35,428` peak).

**Benchmarks, Full-Rule 1,000 Random-Entry Runs, and Bootstrap (Holdout `2024–2026`):**
- **Buy & Hold (100%):** `+6.36%` CAGR, Sharpe(`rf=6%`) `+0.09`, Max DD `-15.23%`. **Scaled (33.4% exp):** `+2.25%` CAGR, Sharpe `-0.85`, Max DD `-5.30%`. **200-Day SMA Rule (66.5% exp):** `+2.88%` CAGR, Sharpe `-0.28`, Max DD `-17.93%`.
- **1,000 Full-Rule Random-Entry Runs** *(using identical NSE costs, ATR sizing, `2×ATR14` stops, pauses, monthly targets, and matched exposure; `p05 / p50 / p95`)*:
  - **Train (exp 35.5%):** CAGR `-1.10% / -0.46% / +0.91%` (sys `98.9%`ile); Max DD `-15.98% / -11.86% / -8.10%` (sys `85.4%`ile); Sharpe(`rf=0%`) `-0.53 / -0.14 / +0.29` (sys `98.7%`ile); Sharpe(`rf=6%`) `-3.37 / -2.18 / -1.36` (sys `98.7%`ile).
  - **Validation (exp 37.7%):** CAGR `-5.37% / -2.65% / +2.37%` (sys `20.8%`ile); Max DD `-11.02% / -8.00% / -3.30%` (sys `7.9%`ile); Sharpe(`rf=0%`) `-1.55 / -0.70 / +0.66` (sys `31.5%`ile); Sharpe(`rf=6%`) `-3.67 / -2.19 / -0.94` (sys `43.8%`ile).
  - **Holdout (exp 32.7%):** CAGR `-3.60% / -2.39% / +0.07%` (sys `49.6%`ile); Max DD `-11.43% / -9.32% / -5.17%` (sys `33.5%`ile); Sharpe(`rf=0%`) `-1.53 / -0.84 / +0.04` (sys `55.1%`ile); Sharpe(`rf=6%`) `-4.05 / -2.92 / -1.79` (sys `63.3%`ile).
- **Block-Bootstrap 90% CI (Holdout):** CAGR `[-5.53%, +0.51%]`, Sharpe(`rf=6%`) `[-3.73, -1.71]`.
- **Cost Stress Test (Holdout):** 1× (`5 bps`): `-2.41%` CAGR (`₹20,087` costs); 2× (`10 bps`): `-2.93%` (`₹35,847`); 3× (`15 bps`): `-2.98%` (`₹49,495`).

**Training Factor Diagnostics & Leave-One-Factor-Out Ablation:**
- Highest pairwise training correlation was `0.443` (`F1` vs `F3`), below the `0.70` redundancy cutoff.
- **Ablation Sign & Threshold Rule:** Thresholds (`+0.1613` / `+0.0265`) were **held fixed (not recalibrated)** when dropping each factor. $\Delta\text{Sharpe} = \text{Sharpe(without factor)} - \text{Sharpe(baseline)}$: **negative** $\Delta\text{Sharpe}$ means removing the factor hurt (the factor **helped**); **positive** $\Delta\text{Sharpe}$ means removing the factor improved Sharpe (the factor **hurt**).
- In Train, all 5 factors helped ($\Delta\text{Sharpe}$: `F1` `-0.57`, `F2` `-0.10`, `F3` `-0.44`, `F4` `-0.45`, `F5` `-0.15`). In Holdout, `F1` (`-0.96`), `F4` (`-0.10`), and `F5` (`-0.06`) helped while `F2` (`+0.82`) and `F3` (`+0.50`) hurt.

---

## 3. Limits, Excluded Items & AI Log Summary
1. **`NIFTYBEES.NS` 09:15 AM Opening-Print Microstructure:** Across `3,937` bars, `open` averages `+0.50%` above `close` (with stray opening prints up to `±19%`, such as `2022-12-08`), hurting any `t+1 open` swing strategy—including random entries (`-2.39%` median CAGR in Holdout).
2. **VIX Sign Inversion:** `F3` assumes high VIX hurts 5-day returns, whereas high VIX spikes mean-revert (`-0.071` non-overlapping 5-day training Spearman).
3. **Excluded:** ARIMAX (low daily autocorrelation / overfitting), ML weights (~133 training trades too few), shorting/options/intraday bars (cash-market constraints), news sentiment (lookahead risk), and income tax. See [AI_LOG.md](AI_LOG.md) for full bug/fix log.
