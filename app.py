"""Streamlit + Plotly dashboard reading saved backtest outputs (no trading logic)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

OUTPUTS_DIR = Path("outputs")
FACTOR_LABELS = {
    "f1_trend": "F1: Trend",
    "f2_pullback": "F2: Pullback",
    "f3_fear": "F3: Fear Regime",
    "f4_global": "F4: Global Cue",
    "f5_tug_of_war": "F5: Tug-of-War",
}


class MissingOutputsError(FileNotFoundError):
    """Raised when required backtest output files do not exist."""


def load_json_output(rel_path: str) -> dict[str, Any]:
    path = OUTPUTS_DIR / rel_path
    if not path.exists():
        raise MissingOutputsError(
            f"Missing output file '{path}'. Run `python run.py` first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_output(rel_path: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
    path = OUTPUTS_DIR / rel_path
    if not path.exists():
        raise MissingOutputsError(
            f"Missing output file '{path}'. Run `python run.py` first."
        )
    return pd.read_csv(path, parse_dates=parse_dates)


def render_today_page() -> None:
    st.header("Today's Decision")
    latest = load_json_output("latest_decision.json")

    action = latest["action"]
    color_map = {
        "BUY": "#16a34a",
        "SELL": "#dc2626",
        "HOLD": "#2563eb",
        "STAY OUT": "#64748b",
    }
    badge_color = color_map.get(action, "#475569")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f"<div style='padding:12px;border-radius:8px;background:{badge_color};color:white;text-align:center;'>"
        f"<div style='font-size:12px;opacity:0.85;'>ACTION ({latest['date']})</div>"
        f"<div style='font-size:28px;font-weight:700;'>{action}</div></div>",
        unsafe_allow_html=True,
    )
    c2.metric("Composite Score", f"{latest['composite']:+.3f}")
    c3.metric("Planned Stop (2×ATR14)", f"₹{latest['planned_stop']:.2f}")
    c4.metric("Planned Quantity", f"{int(latest['planned_qty']):,} sh")

    st.info(f"**Rule:** `{latest['rule']}` — {latest['reason']}")

    # Composite vs thresholds bar
    entry_thr = float(latest["entry_threshold"])
    exit_thr = float(latest["exit_threshold"])
    comp = float(latest["composite"])

    fig_gauge = go.Figure()
    fig_gauge.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=comp,
            number={"valueformat": "+.3f"},
            title={"text": f"Composite vs Thresholds (Exit {exit_thr:+.3f} | Entry {entry_thr:+.3f})"},
            gauge={
                "axis": {"range": [-1, 1]},
                "bar": {"color": badge_color},
                "steps": [
                    {"range": [-1, exit_thr], "color": "#fee2e2"},
                    {"range": [exit_thr, entry_thr], "color": "#f1f5f9"},
                    {"range": [entry_thr, 1], "color": "#dcfce7"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.8,
                    "value": entry_thr,
                },
            },
        )
    )
    fig_gauge.update_layout(height=280, margin=dict(t=50, b=10, l=30, r=30))
    st.plotly_chart(fig_gauge, width="stretch")

    # Five factor scores bar chart
    scores = [
        {"Factor": label, "Score": float(latest[col])}
        for col, label in FACTOR_LABELS.items()
    ]
    sdf = pd.DataFrame(scores)
    fig_bars = px.bar(
        sdf,
        x="Score",
        y="Factor",
        orientation="h",
        range_x=[-1, 1],
        color="Score",
        color_continuous_scale=["#dc2626", "#cbd5e1", "#16a34a"],
        color_continuous_midpoint=0.0,
        text=sdf["Score"].map(lambda v: f"{v:+.3f}"),
        title="Five Factor Scores on Latest Trading Day",
    )
    fig_bars.update_layout(height=320, coloraxis_showscale=False)
    st.plotly_chart(fig_bars, width="stretch")


def render_performance_page() -> None:
    st.header("Backtest Performance")
    period_map = {
        "Holdout (2024–2026)": "holdout",
        "Validation (2022–2023)": "validation",
        "Training (2012–2021)": "train",
        "Full History (2012–2026)": "full",
    }
    label = st.selectbox("Select Period", list(period_map.keys()), index=0)
    pkey = period_map[label]

    summary_payload = load_json_output(f"{pkey}/summary.json")
    s = summary_payload["summary"]
    b = summary_payload["benchmarks"]
    boot = summary_payload.get("bootstrap", {})

    eq_df = load_csv_output(f"{pkey}/equity_curve.csv", parse_dates=["date"]).set_index("date")
    annual_df = load_csv_output(f"{pkey}/annual_returns.csv")
    monthly_df = load_csv_output(f"{pkey}/monthly_returns.csv")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Final Equity (0% cash)", f"₹{s['final_equity']:,.0f}", f"{s['total_return']:.2%}")
    c2.metric("CAGR (0% cash)", f"{s['cagr']:.2%}")
    c3.metric("Sharpe (rf=6%)", f"{s['sharpe']:.2f}")
    c4.metric("Max Drawdown", f"{s['max_drawdown']:.2%}")
    c5.metric("Exposure", f"{s['exposure']:.1%}")

    c6, c7, c8, c9, c10 = st.columns(5)
    c6.metric("Final Equity (6% cash)", f"₹{s['final_equity_with_cash']:,.0f}", f"{s['cagr_with_cash']:.2%} CAGR")
    c7.metric("Trades", f"{s['trade_count']}")
    c8.metric("Win Rate", f"{s['win_rate']:.1%}")
    c9.metric("Target Months (+1.5%)", f"{s['months_hitting_target_count']}")
    c10.metric("Total Costs", f"₹{s['total_costs_inr']:,.0f}")

    # Equity curve vs benchmarks
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity"], name="5-Factor System (0% idle cash)", line=dict(width=2.5, color="#2563eb")))
    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity_with_cash"], name="5-Factor System (6% idle cash)", line=dict(width=2, dash="dot", color="#0ea5e9")))
    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_equity"], name="Buy & Hold (100% exposure)", line=dict(width=1.8, color="#64748b")))
    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_scaled_equity"], name=f"Buy & Hold ({s['exposure']:.1%} exposure)", line=dict(width=1.5, dash="dash", color="#94a3b8")))
    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["sma200_equity"], name="200-Day SMA Rule", line=dict(width=1.5, color="#f59e0b")))

    if pkey == "full":
        fig_eq.add_vrect(x0="2024-01-01", x1=eq_df.index.max().strftime("%Y-%m-%d"), fillcolor="rgba(37, 99, 235, 0.08)", layer="below", line_width=0, annotation_text="HOLDOUT (2024+)", annotation_position="top left")
        fig_eq.add_vrect(x0="2022-01-01", x1="2023-12-31", fillcolor="rgba(245, 158, 11, 0.07)", layer="below", line_width=0, annotation_text="VALIDATION", annotation_position="top left")

    fig_eq.update_layout(title=f"Equity Curve — {label}", yaxis_title="Equity (₹)", height=430)
    st.plotly_chart(fig_eq, width="stretch")

    # Drawdown chart
    dd = eq_df["equity"] / eq_df["equity"].cummax() - 1.0
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=dd.index, y=dd * 100.0, fill="tozeroy", name="Drawdown %", line=dict(color="#dc2626")))
    fig_dd.update_layout(title="Portfolio Drawdown (%)", yaxis_title="Drawdown (%)", height=260)
    st.plotly_chart(fig_dd, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Benchmark Comparison")
        bench_rows = [
            {"Strategy": "5-Factor (0% cash)", "CAGR": f"{s['cagr']:.2%}", "Sharpe": f"{s['sharpe']:.2f}", "Max DD": f"{s['max_drawdown']:.2%}", "Exposure": f"{s['exposure']:.1%}"},
            {"Strategy": "5-Factor (6% cash)", "CAGR": f"{s['cagr_with_cash']:.2%}", "Sharpe": f"{s['sharpe_with_cash']:.2f}", "Max DD": f"{s['max_drawdown_with_cash']:.2%}", "Exposure": f"{s['exposure']:.1%}"},
        ]
        for k in ("buy_and_hold", "buy_and_hold_scaled", "sma200"):
            if k in b:
                bk = b[k]
                bench_rows.append({"Strategy": bk["name"], "CAGR": f"{bk['cagr']:.2%}", "Sharpe": f"{bk['sharpe']:.2f}", "Max DD": f"{bk['max_drawdown']:.2%}", "Exposure": f"{bk['exposure']:.1%}"})
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

        if "random_entry" in b:
            re = b["random_entry"]
            st.caption(
                f"1,000 Full-Rule Random-Entry Runs (exp {re.get('mean_random_exposure', s['exposure']):.1%}): "
                f"CAGR median {re['median_cagr']:.2%} [{re['p05_cagr']:.2%}, {re['p95_cagr']:.2%}] (sys {re['system_cagr_percentile']:.1f}%ile); "
                f"Max DD median {re.get('median_max_drawdown', 0.0):.2%} [{re.get('p05_max_drawdown', 0.0):.2%}, {re.get('p95_max_drawdown', 0.0):.2%}] (sys {re.get('system_max_drawdown_percentile', 50.0):.1f}%ile); "
                f"Sharpe(0%) median {re.get('median_sharpe_rf0', 0.0):.2f} [{re.get('p05_sharpe_rf0', 0.0):.2f}, {re.get('p95_sharpe_rf0', 0.0):.2f}] (sys {re.get('system_sharpe_rf0_percentile', 50.0):.1f}%ile); "
                f"Sharpe(6%) median {re['median_sharpe']:.2f} [{re['p05_sharpe']:.2f}, {re['p95_sharpe']:.2f}] (sys {re['system_sharpe_percentile']:.1f}%ile)."
            )
        if boot:
            st.caption(
                f"Block-Bootstrap 90% CI: CAGR [{boot['cagr_p05']:.2%}, {boot['cagr_p95']:.2%}], "
                f"Sharpe [{boot['sharpe_p05']:.2f}, {boot['sharpe_p95']:.2f}]."
            )

    with col_b:
        st.subheader("Annual Returns")
        ann_disp = annual_df.copy()
        ann_disp["return_pct"] = ann_disp["return_pct"].map(lambda v: f"{v:.2%}")
        ann_disp["max_drawdown"] = ann_disp["max_drawdown"].map(lambda v: f"{v:.2%}")
        st.dataframe(ann_disp, width="stretch", hide_index=True)

    # Monthly heatmap
    if not monthly_df.empty:
        piv = monthly_df.pivot(index="year", columns="month", values="return_pct") * 100.0
        fig_hm = px.imshow(
            piv,
            color_continuous_scale=["#dc2626", "#f8fafc", "#16a34a"],
            color_continuous_midpoint=0.0,
            text_auto=".2f",
            labels={"x": "Month", "y": "Year", "color": "Return (%)"},
            title="Monthly Returns Heatmap (%)",
        )
        fig_hm.update_layout(height=max(260, 45 * len(piv)))
        st.plotly_chart(fig_hm, width="stretch")


def render_trades_page() -> None:
    st.header("Trade Log")
    period_map = {
        "Holdout (2024–2026)": "holdout",
        "Validation (2022–2023)": "validation",
        "Training (2012–2021)": "train",
        "Full History (2012–2026)": "full",
    }
    label = st.selectbox("Period", list(period_map.keys()), index=0, key="trades_period")
    pkey = period_map[label]
    trades = load_csv_output(f"{pkey}/trades.csv")

    if trades.empty:
        st.warning("No trades recorded in this period.")
        return

    c1, c2 = st.columns(2)
    rules = ["All"] + sorted(trades["exit_rule"].dropna().unique().tolist())
    sel_rule = c1.selectbox("Filter by Exit Rule", rules)
    outcome = c2.selectbox("Filter by Outcome", ["All", "Winners", "Losers"])

    filtered = trades.copy()
    if sel_rule != "All":
        filtered = filtered[filtered["exit_rule"] == sel_rule]
    if outcome == "Winners":
        filtered = filtered[filtered["net_pnl"] > 0]
    elif outcome == "Losers":
        filtered = filtered[filtered["net_pnl"] <= 0]

    st.metric("Filtered Trades", f"{len(filtered)}", f"Net PnL ₹{filtered['net_pnl'].sum():,.2f}")
    st.dataframe(filtered, width="stretch", hide_index=True)
    st.download_button(
        "Download Filtered Trades CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name=f"trades_{pkey}.csv",
        mime="text/csv",
    )


def render_factors_page() -> None:
    st.header("Factor Diagnostics & Ablation")
    ft_summary = load_csv_output("factor_tests/summary.csv")
    ft_corr = load_csv_output("factor_tests/correlation.csv").set_index("Unnamed: 0")
    ft_corr.index.name = "factor"

    st.subheader("Training Factor Tests (2012–2021, 5-Day Forward Return from t+1 Open)")
    st.dataframe(ft_summary, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_corr = px.imshow(
            ft_corr,
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            text_auto=".2f",
            title="Factor Correlation Matrix (Training)",
        )
        st.plotly_chart(fig_corr, width="stretch")

    with c2:
        ab_period = st.selectbox("Ablation Period", ["holdout", "validation", "train"], index=0)
        ab_df = load_csv_output(f"{ab_period}/ablation.csv")
        fig_ab = px.bar(
            ab_df[ab_df["dropped_factor"].notna()],
            x="dropped_factor",
            y="delta_sharpe",
            color="delta_sharpe",
            color_continuous_scale=["#16a34a", "#cbd5e1", "#dc2626"],
            color_continuous_midpoint=0.0,
            title=f"Leave-One-Factor-Out ΔSharpe ({ab_period.title()})",
        )
        st.plotly_chart(fig_ab, width="stretch")

    st.subheader(f"Ablation Table ({ab_period.title()})")
    st.caption(
        "Thresholds are held fixed (not recalibrated) when dropping each factor. "
        "ΔSharpe = Sharpe(without factor) - Sharpe(baseline): negative means removing the factor hurt (factor helped); positive means removing it improved Sharpe (factor hurt)."
    )
    st.dataframe(ab_df, width="stretch", hide_index=True)


def render_risk_page() -> None:
    st.header("Risk Limits & Cost Stress Tests")
    period_map = {
        "Holdout (2024–2026)": "holdout",
        "Validation (2022–2023)": "validation",
        "Training (2012–2021)": "train",
        "Full History (2012–2026)": "full",
    }
    label = st.selectbox("Period", list(period_map.keys()), index=0, key="risk_period")
    pkey = period_map[label]

    payload = load_json_output(f"{pkey}/summary.json")
    r = payload["risk"]
    stress_df = load_csv_output(f"{pkey}/stress_tests.csv")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Drawdown Pauses (≥8%)", f"{r['pause_count']}")
    c2.metric("Permanent Stop (≥10% loss)", "TRIGGERED" if r["permanent_stop_triggered"] else "No")
    c3.metric("Worst Trade (%)", f"{r['worst_trade_pct']:.2%}")
    c4.metric("Worst Trade (₹)", f"₹{r['worst_trade_inr']:,.0f}")

    st.markdown(
        "**Hard Risk Rules Enforced in Code:** "
        "1% max planned equity risk per trade (`2 × ATR14` stop, gap-down fills at open); "
        "8% peak-to-trough drawdown triggers exit + 20-trading-day pause + half-size trading until new peak; "
        "10% loss from ₹10,00,000 starting capital stops trading permanently; "
        "+1.5% monthly return stops new entries for the rest of the month; "
        "20-trading-day time exit."
    )

    if r["pause_events"]:
        st.subheader("Drawdown Pause Events")
        st.dataframe(pd.DataFrame(r["pause_events"]), width="stretch", hide_index=True)

    st.subheader("Slippage Stress Test (1×, 2×, 3× Base Slippage; Income Tax Excluded)")
    st.dataframe(stress_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="5-Factor Trading Decision System",
        layout="wide",
    )
    st.title("5-Factor Trading Decision System — NIFTYBEES")

    pages = {
        "Today": render_today_page,
        "Performance": render_performance_page,
        "Trades": render_trades_page,
        "Factors": render_factors_page,
        "Risk": render_risk_page,
    }
    choice = st.sidebar.radio("Navigation", list(pages.keys()))

    try:
        pages[choice]()
    except MissingOutputsError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
