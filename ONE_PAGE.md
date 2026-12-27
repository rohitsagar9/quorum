# One-Page Summary — 5-Factor Trading Decision System

## Design
A long-only daily system on `NIFTYBEES.NS` (`2011-01-03` to `2026-12-24`; `end_date: "2026-12-25"` exclusive) with `₹10,00,000` capital, equal-weighting five causal `[-1, 1]` factors: **F1 Trend** (`SMA100`/`ATR14`), **F2 Pullback** (`RSI5`, zeroed in downtrends), **F3 Fear** (252d India VIX percentile), **F4 Global Cue** (252d z-scored S&P 500 return), and **F5 Tug-of-War** (10d intraday minus overnight return). Using same-date US closes (`~01:30–02:30 IST`), overnight decisions fill at next NSE `t+1` open. Frozen `v1` thresholds (`+0.1613` entry, `+0.0265` exit; `70th/50th` percentiles on `2012–2021`) emit `BUY`, `SELL`, `HOLD`, or `STAY OUT` with reasons. Risk rules enforce 1% trade risk (`2×ATR14` stop, gaps at open), 8% drawdown pause (20 days, half-size recovery), 10% starting-capital permanent stop (`<= ₹9,00,000`), +1.5% monthly cap, 20-day exit, NSE fees, `₹16` DP fee, and `0.05%` per-side slippage.

## v1 Headline Result (Frozen at `04e883a`)
- **Train (`2012–2021`):** `₹11,65,181` (`+1.58%` CAGR, `+5.77%` with 6% cash), `-9.11%` Max DD, Sharpe `+0.43` (`rf=0%`) / `-1.11` (`rf=6%`), 133 trades (`47.4%` win), 1 pause.
- **Validation (`2022–2023`):** `₹9,18,479` (`-4.26%` CAGR, `+1.00%` cash), `-10.55%` Max DD, 29 trades (`34.5%` win), worst trade `-₹53,459` (`2022-12-08`, `42.7%` equity).
- **Holdout (`2024–2026`):** `₹9,31,594` (`-2.41%` CAGR, `+2.55%` cash), `-10.03%` Max DD, Sharpe `-0.78` (`0%`) / `-2.68` (`6%`), 43 trades (`48.8%` win), 1 pause; below Buy & Hold (`+6.36%` CAGR; `+0.89%` at `13.0%` capital) and `49.6%`ile among 1,000 random runs (`-2.39%` median).
- **Continuous & Variants:** `v1` `2012–2026` gave `+0.30%` CAGR (`-18.25%` Max DD, no permanent stop). Post-hoc correction of 166 flat/zero-volume bars yielded `v1` Holdout `-2.42%` CAGR (`v1` remains headline). Pre-registered `v2` (flipped `F3`, `30%` cap) returned `-0.55%` validation CAGR and `-1.21%` on `2024–2026` (seen data).

## Limits & What Was Left Out
Wide opening prints (`NIFTYBEES` `+0.50%` mean `open/close - 1`, 120 bars `>5%` from prior and same-day close) are an observed feature and possible cause of losses (unproven). S&P 500 sessions on Indian holidays are skipped by reindexing (`0.0%` cue on US holidays). We left out NSE participant-OI (`3,691` files hit Akamai `403`, triggering F5 fallback), ARIMAX, ML weights, shorting, options, intraday data, news sentiment, and income tax to keep rules simple and causal.

## AI Log
AI wrote code, dashboard, tests, and docs. **Errors caught:** split patcher overwrote `2019-12-18`; pause re-triggered post-expiry; initial random benchmark omitted stops, sizing, pauses, and caps; Phase 1 missed 166 flat/zero-volume bars; `end="2026-12-24"` dropped the final bar; docs misstated `F4` timing and used days-in-market scaling. **Changed or rejected:** restricted split patch to `2019-12-19..20`; reset `dd_reference_peak`; aligned random benchmark rules; patched 166 Bhavcopy bars with validation; set `end_date: "2026-12-25"`; retained days-scaled alongside capital-scaled benchmarks; **rejected** post-validation/holdout `v1` tuning.
