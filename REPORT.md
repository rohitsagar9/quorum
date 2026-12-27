# 5-Factor Trading Decision System — Design & Evaluation Report

## 1. Design Overview & Five Hypotheses
**Product & Timing:** `NIFTYBEES.NS` (Nifty 50 ETF on NSE), daily bars (`2011-01-03` to `2026-12-24`), long-only (`BUY`, `SELL`, `HOLD`, `STAY OUT`), starting capital `₹10,00,000`, no leverage. Signals are computed strictly after day $t$ closes using only data available before day $t+1$ open, and all orders fill at day $t+1$ open. Data splits: **Training** (`2012-01-01` to `2021-12-31`), **Validation** (`2022-01-01` to `2023-12-31`), and **Holdout** (`2024-01-01` to `2026-12-24`, locked under git tag `frozen` and run once).

Each factor maps to `[-1, +1]`; `composite` is their equal-weight mean.

| Factor | Formula | Hypothesis |
|---|---|---|
| **F1: Trend** | $\text{clip}((\text{close} - \text{SMA}_{100}) / (5 \times \text{ATR}_{14}))$ | Trends persist; ATR scaling adapts to volatility regimes. |
| **F2: Pullback** | $\text{clip}((50 - \text{RSI}_5) / 30)$; clamped to $0$ if positive and $\text{close} < \text{SMA}_{100}$ | Short-term dips recover in uptrends; avoid catching falling knives in downtrends. |
| **F3: Fear Regime** | $1 - 2 \times \text{percentile}_{252}(\text{India VIX})$ | Elevated implied volatility signals higher tail risk per trade. |
| **F4: Global Cue** | $\text{clip}(z_{252}(\text{S\&P 500 daily return}) / 2)$ | US closes before India opens next day and drives overnight risk appetite. |
| **F5: Tug-of-War (Own / Fallback)** | $\text{clip}(z_{252}(\sum_{10}\text{intraday} - \sum_{10}\text{overnight}) / 2)$ | Intraday vs. overnight return clientele divergence (Lou, Polk & Skouras, 2019). Chosen after Phase 1 full-history NSE participant OI downloads hit Akamai `403` rate-limits. |

**Decision Rules:** Entry threshold (`+0.1613`, 70th percentile of training composite) and exit threshold (`+0.0265`, 50th percentile) were calibrated solely on `2012–2021` composite scores (133 training round trips $\ge 60$ minimum) and frozen before running validation or holdout.

**Risk & Costs:** Stop = $\text{entry} - 2 \times \text{ATR}_{14}$ (gap-downs below stop fill at open); size = $\lfloor \min(1\% \times \text{equity} / (2 \times \text{ATR}_{14}), \text{equity}/\text{entry}) \rfloor$; 8% peak drawdown triggers exit + 20-trading-day pause + half-size trading until a new equity peak; 10% loss from starting capital stops permanently; +1.5% monthly return blocks new entries that month; 20-day time exit. Costs include STT (`0.001%` sell), stamp duty (`0.015%` buy), NSE/SEBI charges (`0.0032%`), 18% GST on exchange/SEBI fees, `₹16` DP fee per sell, and `0.05%` per-side slippage. Income tax is excluded.

---

## 2. Backtest Results (Risk-Free Rate = 6.0% p.a., Idle Cash Sensitivity = 6.0% p.a.)

| Period | Final Equity (0% cash) | CAGR (0% cash) | CAGR (6% cash) | Sharpe (0% cash) | Max DD (0% cash) | Exposure | Trades | Win Rate | Worst Trade | Target Months (+1.5%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train (2012–2021)** | ₹11,65,181 | +1.58% | +5.77% | -1.11 | -9.11% | 35.9% | 133 | 47.4% | -14.95% (-₹18,368) | 16 |
| **Validation (2022–2023)** | ₹9,18,479 | -4.26% | +1.00% | -2.28 | -10.55% | 39.4% | 29 | 34.5% | -12.41% (-₹53,459) | 0 |
| **Holdout (2024–2026)** | ₹9,31,594 | -2.41% | +2.55% | -2.68 | -10.03% | 33.4% | 43 | 48.8% | -3.38% (-₹14,981) | 1 |

**Holdout Annual Breakdown:** 2024: `+1.23%` (max DD `-3.38%`, target hit `2024-09`); 2025: `-5.42%` (max DD `-6.85%`); 2026 (through Dec 24): `-2.70%` (max DD `-2.98%`, 8% drawdown pause triggered on `2026-01-09` at `-8.09%` from `₹10,35,428` peak). Permanent 10% capital stop never triggered in any period.

**Holdout Benchmarks & Uncertainty:**
- **Buy & Hold (100% exposure):** `+6.36%` CAGR, Sharpe `0.09`, Max DD `-15.23%`.
- **Buy & Hold (33.4% exposure-scaled):** `+2.25%` CAGR, Sharpe `-0.85`, Max DD `-5.30%`.
- **200-Day SMA Rule (66.5% exposure):** `+2.88%` CAGR, Sharpe `-0.28`, Max DD `-17.93%`.
- **1,000 Random-Entry Runs:** Median CAGR `-0.15%` (90% band `-1.95%` to `+1.99%`); system ranked at the `2.4`th percentile on CAGR and `5.9`th percentile on Sharpe.
- **Block-Bootstrap 90% CI (Holdout):** CAGR `[-5.53%, +0.51%]`, Sharpe `[-3.73, -1.71]`.
- **Cost Stress Test (Holdout):** 1× slippage (`5 bps`): `-2.41%` CAGR (`₹20,087` costs); 2× (`10 bps`): `-2.93%` (`₹35,847`); 3× (`15 bps`): `-2.98%` (`₹49,495`).

**Training Factor Diagnostics & Holdout Ablation:**
- Highest pairwise training factor correlation was `0.443` (`F1` vs `F3`), well below the `0.70` redundancy cutoff.
- On 5-day forward returns (`close[t+5] / open[t+1] - 1`), `F5` (`+0.063` Spearman, `7/10` positive years) and `F4` (`+0.028`, `9/10` positive years) were consistent positive predictors, whereas `F3` had an inverse relationship (`-0.064`, `2/10` positive years) because high VIX spikes mean-revert over 5 days.
- In Holdout ablation, removing `F1` (`-0.96` $\Delta$Sharpe), `F4` (`-0.10`), or `F5` (`-0.06`) hurt performance, while removing `F2` (`+0.82`) or `F3` (`+0.50`) improved Sharpe. Per protocol, the frozen 5-factor design was kept untouched.

---

## 3. Limits, What Was Left Out, and AI Log Summary
**Key Empirical Limits:**
1. **`NIFTYBEES.NS` 09:15 AM Opening-Print Microstructure:** Across `3,937` trading days, `NIFTYBEES.NS` opens on average `+0.50%` above its close (with spikes up to `±19%`). In Validation on `2022-12-08`, `NIFTYBEES` printed an illiquid open of `176.50` (-13% below prior close `202.87`) while `^NSEI` opened flat (`+0.05%`), triggering a `-₹53,459` gap stop (`5.3×` planned risk) before closing at `203.62`. Filling market orders at `t+1` open on an ETF severely penalizes short-hold swing strategies.
2. **VIX Sign Inversion:** `F3` assumes high VIX predicts worse 5-day returns, whereas empirically Nifty VIX spikes mark short-term capitulation rebounds.

**What Was Left Out & Why:**
- **ARIMAX:** Daily index returns exhibit near-zero autocorrelation; lag selection adds overfitting risk.
- **ML / Fitted Factor Weights:** ~130 training trades are too few to fit weights without overfitting, and equal weights remain transparent during live walkthroughs.
- **Shorting / Options / Intraday Data:** Overnight cash-market shorting is impractical for retail ETF accounts; options/intraday bars add margin, expiry, and microstructure complexity outside a daily ETF scope.
- **News Sentiment & Income Tax:** Unstructured news introduces lookahead/point-in-time archive issues; tax depends on investor slab and holding-period rules.

**AI Log Highlights (full table in [AI_LOG.md](AI_LOG.md)):**
1. **Yahoo Dec 2019 Split Glitch & Over-Patching Bug:** Yahoo Finance double-divided `NIFTYBEES.NS` by 10 on `2019-12-19/20` (`~13.0` vs `~130.2`). Our first patcher accidentally overwrote split-adjusted `2019-12-18` with unadjusted NSE Bhavcopy (`1292.54`); caught by `validate_dataset()` and fixed to patch only bars matching neighboring prices closer than Yahoo.
2. **NSE OI Archive Rate-Limits:** Phase 0 probe succeeded on 7 dates, but Phase 1 bulk download of 3,691 files hit Akamai `403` blocks; switched to the **F5 Tug-of-War** fallback specified in our own build plan (the competition brief left factor choice open) for fresh-clone reliability.
3. **Drawdown Pause Re-Trigger Bug:** `test_drawdown_pause_and_half_size` caught a bug where resuming at half-size immediately triggered a second 20-day pause while still >8% below peak; fixed via `dd_reference_peak` reset on pause expiry.
