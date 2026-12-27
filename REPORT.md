# 5-Factor Trading Decision System — v1 (Headline) & v2 Report

## 1. Design Overview & Five Hypotheses
**Product & Timing:** `NIFTYBEES.NS` (Nifty 50 ETF on NSE), daily bars (`2011-01-03` to `2026-12-24`; `end_date: "2026-12-25"` because `yfinance` `end` is exclusive), long-only (`BUY`, `SELL`, `HOLD`, `STAY OUT`), starting capital `₹10,00,000`, no leverage. India ETF and VIX inputs close on day $t$ (`15:30 IST`), while Factor 4 uses the **same-date $t$ S&P 500 session** (`~01:30–02:30 IST` close); therefore the composite signal and order decision are made **overnight after the US close and strictly before the next NSE day $t+1$ open**, where all orders fill.

- **`v1` (Official Headline Result):** Frozen at tag `frozen` (`04e883a`). `git diff 04e883a 660ed46` confirms zero changes to `src/`, `config.yaml`, `run.py`, or core strategy/risk tests after freezing.
- **`v2` (Pre-Registered Revision on Branch `v2`, `V2_PLAN.md`):** Tagged `v2-frozen` (`99406b9`) after `2022–2023`. Because `2024–2026` had already been observed in `v1`, every `v2` figure on `2024–2026` is explicitly labelled **"seen data, not out-of-sample"**. `v1` remains the official headline result.

| Factor | Formula (`v1`) | Hypothesis |
|---|---|---|
| **F1: Trend** | $\text{clip}((\text{close} - \text{SMA}_{100}) / (5 \times \text{ATR}_{14}))$ | Trends persist; ATR scaling adapts to volatility regimes. |
| **F2: Pullback** | $\text{clip}((50 - \text{RSI}_5) / 30)$; clamped to $0$ if positive and $\text{close} < \text{SMA}_{100}$ | Short-term dips recover in uptrends; avoid catching falling knives in downtrends. |
| **F3: Fear Regime** | `v1`: $1 - 2 \times \text{percentile}_{252}(\text{India VIX})$; `v2`: sign flipped ($2 \times \text{pct}_{252} - 1$) | `v1`: lower VIX = lower risk; `v2`: high VIX spikes mean-revert (data-driven change selected on `2012–2021` only). |
| **F4: Global Cue** | $\text{clip}(z_{252}(\text{S\&P 500 daily return}) / 2)$ | Same-date $t$ US session closes overnight (`~01:30–02:30 IST`) before NSE day $t+1$ opens and drives overnight risk appetite. |
| **F5: Tug-of-War (Own / Plan Fallback)** | $\text{clip}(z_{252}(\sum_{10}\text{intraday} - \sum_{10}\text{overnight}) / 2)$ | Intraday vs. overnight return clientele divergence (Lou, Polk & Skouras, 2019). Fallback from our own build plan (`PLAN (3).md`), used after Phase 1 bulk NSE participant-OI downloads hit Akamai `403` rate-limits. |

**Pre-Registered `v2` Changes (Exactly Two, [V2_PLAN.md](V2_PLAN.md)):**
1. **Fear Factor Selection on `2012–2021` Composite Only (Data-Driven):** Ranking resulting composite scores against non-overlapping 5-day forward returns (`close[t+5]/open[t+1] - 1`): `flipped` won (`7/10` positive years, $\rho = +0.1105$, $p = 0.0144$), ahead of `removed` (`6/10` years, $\rho = +0.0718$, $p = 0.1126$) and `v1` (`5/10` years, $\rho = +0.0184$, $p = 0.6850$). Thresholds recomputed on `2012–2021` by the same `70th / 50th` percentile rule (`v1`: `+0.1613` / `+0.0265`; `v2`: `+0.0829` / `-0.0223`).
2. **30% Position Size Cap (`15%` in half-size mode):** Limits a `10%` overnight gap to ~`3%` of equity. *Disclosure:* Proposed after observing the `2022-12-08` validation loss (`-₹53,459` on a `42.7%` position), so it is not independent of validation data.

**Risk & Costs:** Stop = $\text{entry} - 2 \times \text{ATR}_{14}$ (gap-downs fill at open); 1% planned equity risk per trade; 8% peak drawdown triggers exit + 20-trading-day pause + half-size trading until new peak; **10% permanent stop (`<= ₹9,00,000`) is measured from starting capital (`₹10,00,000`), not from peak equity**; +1.5% monthly return blocks new entries that month; 20-day time exit. Costs include STT (`0.001%` sell), stamp duty (`0.015%` buy), NSE/SEBI charges (`0.0032%`), 18% GST on exchange/SEBI fees, `₹16` DP fee per sell, and `0.05%` per-side slippage. Income tax is excluded.

---

## 2. Side-by-Side Backtest Results: `v1` (Headline) vs. `v2` (Seen Data on 2024–2026)

**Exposure Note:** `Days in Market` = fraction of trading days holding shares; `Avg Capital Invested` = daily mean of $(\text{shares} \times \text{close}) / \text{equity}$. Idle cash sensitivity assumes `6.0%` p.a.

| Model & Period | Final Equity (0% cash) | CAGR (0% / 6% cash) | Sharpe (`rf=0%` / `rf=6%`) | Max DD | Days / Avg Capital | Trades (Win%) | Raw Gross PnL | Total Costs | Realized Net PnL | Worst Trade | Pauses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **v1 Train (2012–2021)** | ₹11,65,181 | +1.58% / +5.77% | +0.43 / -1.11 | -9.11% | 35.9% / 15.7% | 133 (47.4%) | +₹2,43,466 | ₹78,286 | +₹1,65,181 | -14.95% (-₹18,368) | 1 |
| **v2 Train (2012–2021)** | ₹10,47,295 | +0.47% / +4.80% | +0.17 / -1.79 | -7.83% | 36.1% / 9.4% | 210 (53.3%) | +₹1,20,077 | ₹72,783 | +₹47,295 | -12.34% (-₹15,311) | 0 |
| **v1 Validation (2022–2023)** | ₹9,18,479 | -4.26% / +1.00% | -0.96 / -2.28 | -10.55% | 39.4% / 8.1% | 29 (34.5%) | -₹74,876 | ₹6,645 | -₹81,521 | -12.41% (-₹53,459) | 1 |
| **v2 Validation (2022–2023)** | ₹9,89,300 | -0.55% / +4.84% | -0.19 / -2.36 | -3.50% | 30.4% / 5.4% | 35 (48.6%) | -₹9,870 | ₹8,920 | -₹18,789 | -8.69% (-₹10,221) | 0 |
| **v1 Holdout (2024–2026, Headline)** | ₹9,31,594 | -2.41% / +2.55% | -0.78 / -2.68 | -10.03% | 33.4% / 13.0% | 43 (48.8%) | -₹44,297 | ₹20,087 | -₹64,384 | -3.38% (-₹14,981) | 1 |
| **v2 (2024–2026: Seen Data, Not OOS)** | ₹9,65,249 | -1.21% / +3.68% | -0.47 / -2.77 | -6.48% | 45.5% / 12.9% | 56 (48.2%) | -₹8,787 | ₹20,606 | -₹29,393 | -3.63% (-₹10,150) | 0 |
| **v1 Continuous (2012–2026)** | ₹10,45,365 | +0.30% / +4.50% | +0.11 / -1.66 | **-18.25%** | 35.7% / 12.6% | 209 (45.9%) | +₹1,47,398 | ₹97,526 | +₹49,873 | -14.95% (-₹30,923) | 2 |
| **v2 Continuous (2012–2026, Seen 24–26)** | ₹9,95,198 | -0.03% / +4.07% | +0.00 / -2.07 | -8.73% | 37.1% / 9.3% | 301 (51.8%) | +₹1,19,864 | ₹1,02,431 | +₹17,433 | -12.34% (-₹15,311) | 1 |

- **Continuous Drawdown & Permanent Stop:** On continuous `2012–2026`, `v1` reached **-18.25%** drawdown (triggering a second pause on `2025-10-16` at **-15.19%**). Neither `v1` nor `v2` triggered the 10% permanent stop (`<= ₹9,00,000` from starting capital) on `NIFTYBEES.NS`.
- **`2022-12-08` Audit:** Official NSE Bhavcopy confirms `NIFTYBEES` opened/low at `₹176.50` vs prior close `₹202.87` and close `₹203.62` (`1,374,081` vol). Official `v1` keeps that `-₹53,459.14` gap-stop; removing it from the ledger would yield `₹9,71,938` (`-1.45%` CAGR, `-4.50%` Max DD). Under `v2`'s 30% cap, its validation CAGR was `-0.55%` (`-3.50%` Max DD) versus `v1`'s `-4.26%` (`-10.55%` Max DD).

### Benchmarks, Full-Rule 1,000 Random-Entry Runs, and Bootstrap (`2024–2026`)
- **Buy & Hold (100%):** `+6.36%` CAGR, Sharpe(`rf=6%`) `+0.09`, Max DD `-15.23%`. **200-Day SMA Rule (66.5% days):** `+2.88%` CAGR, Sharpe `-0.28`, Max DD `-17.93%`.
- **Buy & Hold Scaled by Avg Capital Invested** *(with old days-in-market scaled figure in parentheses)*:
  - `v1` Holdout (`13.0%` capital): `+0.89%` CAGR, Max DD `-2.09%`, Sharpe `-3.06` (`33.4%` days: `+2.25%` CAGR).
  - `v2` Seen Data (`12.9%` capital): `+0.88%` CAGR, Max DD `-2.07%`, Sharpe `-3.10` (`45.5%` days: `+3.04%` CAGR).
- **1,000 Full-Rule Random-Entry Runs** *(matching costs, ATR stops, sizing, pauses, monthly target, holding times, and exposure)*:
  - **`v1` Train:** exp `35.5%` (vs `35.9%`), avg trades `166.5` (vs `133`), perm stop rate `22.0%`; CAGR median `-0.46%` (`98.9%`ile), Max DD `-11.86%` (`85.4%`ile), Sharpe `rf=0%` `-0.14` (`98.7%`ile) / `rf=6%` `-2.18` (`98.7%`ile).
  - **`v1` Validation:** exp `37.7%` (vs `39.4%`), avg trades `33.9` (vs `29`), perm stop rate `12.1%`; CAGR median `-2.65%` (`20.8%`ile), Max DD `-8.00%` (`7.9%`ile), Sharpe `rf=0%` `-0.70` (`31.5%`ile) / `rf=6%` `-2.19` (`43.8%`ile).
  - **`v1` Holdout:** exp `32.7%` (vs `33.4%`), avg trades `55.4` (vs `43`), perm stop rate `15.4%`; CAGR median `-2.39%` (`49.6%`ile), Max DD `-9.32%` (`33.5%`ile), Sharpe `rf=0%` `-0.84` (`55.1%`ile) / `rf=6%` `-2.92` (`63.3%`ile).
  - **`v2` Seen `2024–2026`:** exp `44.2%` (vs `45.5%`), avg trades `68.2` (vs `56`), perm stop rate `7.6%`; CAGR median `-2.10%` (`77.8%`ile), Max DD `-8.59%` (`84.6%`ile), Sharpe `rf=0%` `-0.80` (`75.6%`ile) / `rf=6%` `-3.05` (`65.9%`ile).
- **Block-Bootstrap 90% CI (`2024–2026`):** `v1` CAGR `[-5.53%, +0.51%]`, Sharpe(`6%`) `[-3.73, -1.71]`; `v2` (seen) CAGR `[-3.41%, +1.30%]`, Sharpe(`6%`) `[-3.76, -1.77]`.
- **Cost Stress (`2024–2026`):** `v1` `1×/2×/3×` slippage: `-2.41% / -2.93% / -2.98%` CAGR; `v2` (seen): `-1.21% / -1.69% / -2.01%` CAGR.

**Ablation Sign & Thresholds:** Thresholds were **held fixed (not recalibrated)** when dropping each factor. $\Delta\text{Sharpe} = \text{Sharpe(without)} - \text{Sharpe(baseline)}$ (negative = factor helped; positive = factor hurt). On `2024–2026`, `v1` `F3` hurt (`+0.50`), whereas `v2` flipped `F3` helped (`-0.26`).

---

## 3. Appendix: Untuned Frozen `v2` on `JUNIORBEES.NS`
- **Data Quality:** `3,937` bars (`2011-01-03`–`2026-12-24`), `0` nulls, `0` moves `>15%`, but wide opening-print bias (`mean(open/close - 1) = +0.69%`, range `-14.6%` to `+19.4%`).
- **Results (Zero Tuning):** Train (`2012–2021`): `-1.11%` CAGR (`+3.46%` with 6% cash), Max DD `-10.80%`, **triggered 10% permanent stop**; `2022–2023`: `-0.41%` CAGR (`+5.18%` cash), Max DD `-3.72%`; `2024–2026`: `-1.77%` CAGR (`+3.26%` cash), Max DD `-6.79%`, `59` trades (`50.8%` win rate).

---

## 4. Limits, Excluded Items & AI Log
- **Large Opening Prints (Observed Data Feature, Possible Cause of Losses):** Large opening prints (`+0.50%` mean `open/close - 1` and `120` bars opening `>5%` from both prior close and same-day close on `NIFTYBEES`; `+0.69%` mean `open/close - 1` on `JUNIORBEES`) are an observed feature of the ETF price data. Filling market orders and `2×ATR14` gap-down stops at `t+1 open` around these prints is a possible cause of losses—including for random entries (`-2.39%` median CAGR in Holdout)—though causality is not proven.
- **US Calendar / Indian Holiday Limitation:** Because S&P 500 daily returns are calculated on the US trading calendar and reindexed onto the NSE trading calendar, **US sessions that occur on Indian market holidays are skipped** (their return is not carried forward to the next NSE open), while NSE sessions on US holidays receive a `0.0%` cue.
- **Excluded:** ARIMAX, ML factor weights, shorting/options/intraday data, news sentiment, and income tax. Full incident and fix log in [AI_LOG.md](AI_LOG.md).

---

## 5. Post-Hoc Data Correction (`data-fix` Branch — `v1` & `v2` Tags/Outputs Untouched)

**Audit Findings Across All Sources:**
- **`NIFTYBEES.NS` (`166` of `3,937` bars):** Yahoo Finance returned `volume = 0` and flat `open = high = low = close` on `2012-10-29..2013-06-21` (`161` bars: `42` in 2012, `119` in 2013), `2015-02-28`, `2024-11-01`, `2025-03-18`, `2025-12-19`, and `2026-01-15`. All **`166/166`** bars were verified and replaced from official NSE Equity Bhavcopy (`legacy`, `UDiFF`, `sec_full`), split-adjusted (`÷10` price, `×10` volume before `2019-12-19`).
- **`^INDIAVIX` (`3,919` bars):** All `3,919` bars have `volume = 0` (expected for an index) and `0` flat OHLC bars. **`^GSPC` (`4,019` bars):** `1` bar (`2023-05-24`) has `volume = 0` and `0` flat OHLC bars. **`JUNIORBEES.NS` (`3,937` bars):** `334` bars (`2012-02-22..2013-06-21` plus the same 5 single dates) have `volume = 0` and flat OHLC.
- **Large Opening Prints (`NIFTYBEES.NS`):** `120` bars (`2013-12-24` to `2022-12-08`; `2020: 39`, `2021: 57`, `2022: 13`, `2018: 5`, `2014/2017: 2` each, `2013/2016: 1` each) opened `>5%` away from **both** prior close and same-day close. All `120` are real NSE exchange prints and are kept intact.

**Original vs. Post-Hoc Data Correction (Thresholds Recomputed by Same 70th/50th Percentile Rule on `2012–2021`):**

| Model & Period | Original Final Equity (CAGR / Max DD) | Post-Hoc Data Correction Final Equity (CAGR / Max DD) | Sharpe (`rf=0%` / `rf=6%`) Orig → Corrected | Trades (Orig → Corrected) |
|---|---:|---:|---:|---:|
| **v1 Train (`2012–2021`)** | ₹11,65,181 (`+1.58%` / `-9.11%`) | ₹11,13,036 (`+1.10%` / `-8.34%`) | `+0.43/-1.11` → `+0.33/-1.32` | `133` → `134` |
| **v1 Validation (`2022–2023`)** | ₹9,18,479 (`-4.26%` / `-10.55%`) | ₹9,18,479 (`-4.26%` / `-10.55%`) | `-0.96/-2.28` → `-0.96/-2.28` | `29` → `29` |
| **v1 `2024–2026`** | ₹9,31,594 (`-2.41%` / `-10.03%`) | ₹9,31,135 (`-2.42%` / `-10.07%`) | `-0.78/-2.68` → `-0.78/-2.68` | `43` → `43` |
| **v1 Continuous (`2012–2026`)** | ₹10,45,365 (`+0.30%` / `-18.25%`) | ₹9,98,308 (`-0.01%` / `-17.58%`) | `+0.11/-1.66` → `+0.01/-1.86` | `209` → `210` |
| **v2 Train (`2012–2021`)** | ₹10,47,295 (`+0.47%` / `-7.83%`) | ₹9,58,835 (`-0.43%` / `-8.41%`) | `+0.17/-1.79` → `-0.22/-3.39` | `210` → `220` |
| **v2 Validation (`2022–2023`)** | ₹9,89,300 (`-0.55%` / `-3.50%`) | ₹9,89,300 (`-0.55%` / `-3.50%`) | `-0.19/-2.36` → `-0.19/-2.36` | `35` → `35` |
| **v2 `2024–2026` (Seen Data)** | ₹9,65,249 (`-1.21%` / `-6.48%`) | ₹9,64,764 (`-1.23%` / `-6.53%`) | `-0.47/-2.77` → `-0.47/-2.77` | `56` → `56` |
| **v2 Continuous (`2012–2026`, Seen)** | ₹9,95,198 (`-0.03%` / `-8.73%`) | ₹9,35,021 (`-0.46%` / `-8.41%`) | `+0.00/-2.07` → `-0.27/-3.74` | `301` → `313` |

*(Recomputed `2012–2021` thresholds: `v1` `+0.162006 / +0.026802` vs original `+0.161338 / +0.026487`; `v2` `+0.080218 / -0.021463` vs original `+0.082940 / -0.022297`.)*

