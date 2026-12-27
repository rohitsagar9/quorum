# V2 Pre-Registered Plan

**Branch:** `v2` (v1 remains untouched at tag `frozen` / commit `04e883a`; `main` remains at `660ed46`; `config.yaml` stays untouched for v1 while `config_v2.yaml` holds v2's configuration).  
**Headline Status:** `v1` stays the official headline unbiased result. Because `2024–2026` has already been observed in `v1`, every `v2` result on `2024–2026` will be explicitly labelled **"seen data, not out-of-sample"**.

---

## Scope of Pre-Registered Changes (Exactly Two Strategy Changes Only)

No other factors, windows, stops, costs, or threshold percentiles are changed. Specifically, we **do not** add or drop factors based on validation (`2022–2023`) or holdout (`2024–2026`) ablation.

### Change A: Fear Factor (`F3`) Variant Selection (2012–2021 Training Data Only)
- **Motivation & Disclosure:** In `v1` training diagnostics (`2012–2021`), `F3` (`1 - 2 × 252d percentile of India VIX`) had negative non-overlapping 5-day Spearman correlation (`-0.0708`, positive in only `2/10` years). Comparing and potentially flipping/removing `F3` is explicitly disclosed as a **data-driven change** based on `2012–2021` training diagnostics.
- **Three Candidate Variants Evaluated on `2012–2021` Only:**
  1. `v1`: keep `F3 = 1 - 2 × pct252(VIX)` (5-factor equal-weight composite of `F1, F2, F3, F4, F5`).
  2. `removed`: remove `F3` (4-factor equal-weight composite of `F1, F2, F4, F5`).
  3. `flipped`: flip sign `F3_flipped = 2 × pct252(VIX) - 1` (5-factor equal-weight composite of `F1, F2, F3_flipped, F4, F5`).
- **Pre-Registered Selection Rule (Before Running Any Validation or Holdout Backtest):**
  - Rank all three variants by their **resulting COMPOSITE score** (not the standalone `F3` score) on `2012–2021` training data only, against **non-overlapping 5-day forward returns** from the `t+1` open (`close[t+5] / open[t+1] - 1.0`, sampled every 5th trading day `iloc[::5]`):
    1. **Primary criterion:** Number of training years (`2012–2021`, out of 10) with positive non-overlapping 5-day Spearman rank correlation ($\rho > 0$) between the resulting composite score and forward 5-day return.
    2. **Secondary criterion (if yearly positive count ties):** Higher full-training (`2012–2021`) non-overlapping 5-day Spearman rank correlation (`spearman_nonoverlap_5d`) of the resulting composite score.
    3. **Tie-breaker:** If both yearly positive count and full-training correlation tie (within `1e-6`), **keep `v1`**.

### Change B: 30% Position Size Cap (Tail-Risk Limit)
- **Rule:** Cap maximum single-position notional at **`30%` of equity** (and **`15%` of equity** during post-drawdown half-size mode):
  $$\text{qty} = \left\lfloor \min\left(\frac{\text{risk\_budget}}{2 \times \text{ATR}_{14}},\ \frac{0.30 \times \text{equity}}{\text{entry}},\ \frac{\text{cash}}{\text{entry} \times (1 + \text{buy\_fee\_rate})}\right) \right\rfloor$$
  (halved to `0.15 × equity` and `0.5%` risk budget when `half_size_mode` is active).
- **Rationale & Disclosure:** Under this cap, a `10%` overnight gap costs roughly `3%` of equity before costs (rather than up to `10%` on low-ATR entries). **Disclosure:** This 30% cap was proposed after observing the `2022-12-08` validation loss (`-₹53,459` / `-5.3%` equity on a `42.7%`-of-equity position), so it is **not independent of validation data**. It is a fixed risk-management choice, not a tuned parameter.

### Threshold Calibration
- Recompute `entry_threshold` and `exit_threshold` on `2012–2021` training composite scores using the exact same **70th / 50th percentile rule** (lowering entry to 60th percentile only if training produces fewer than 60 round trips).

---

## Evaluation & Reporting Standards (Amendments 2 & 3)
1. **Exposure Definition:** Clarify that `exposure` in `v1` means **fraction of trading days in the market** (`in_market.mean()`). Add **`avg_capital_invested_pct`** = daily mean of `(shares × close) / equity` across all trading days, and scale the Buy & Hold benchmark by **`avg_capital_invested_pct`** while retaining the days-in-market scaled Buy & Hold figure and logging the addition in `AI_LOG.md`.
2. **Random-Entry Comparability:** Report **average trade count** (`mean_random_trades`) and the **share of runs hitting the 10% permanent stop** (`permanent_stop_rate`) alongside CAGR, max drawdown, and Sharpe (`rf=0%` and `rf=6%`) percentiles to verify comparability with the system.

---

## Pre-Registered Evaluation Protocol (Step 3)
1. Run the `2012–2021` Fear variant composite comparison once, pick the winner strictly by the rule above, calibrate `70th / 50th` thresholds on `2012–2021`, and write `config_v2.yaml`.
2. Run `2022–2023` validation **once**, commit, and tag `v2-frozen`.
3. Run `2024–2026` **once**, explicitly labelled **"seen data, not out-of-sample"**.
4. **Appendix only:** Check `JUNIORBEES.NS` data quality (date range, duplicates, splits, `>15%` daily moves, missing values, open/close microstructure) and run frozen `v2` on `JUNIORBEES.NS` with zero tuning.
5. Report `v2` honestly side-by-side with `v1` even if `v2` performs worse than `v1`, with no further strategy changes afterwards.
