"""Risk management, position sizing, transaction costs, and circuit breakers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TradeCosts:
    stt: float
    stamp_duty: float
    exchange_charge: float
    sebi_fee: float
    gst: float
    dp_charge: float
    explicit_fees: float
    slippage_cost: float
    total_cost: float


def compute_buy_costs(
    qty: int, raw_price: float, costs_cfg: dict[str, Any], slippage_mult: float = 1.0
) -> tuple[float, TradeCosts]:
    """Return (fill_price, TradeCosts) for a buy order."""
    slip_pct = float(costs_cfg["slippage_pct"]) * slippage_mult
    fill_price = raw_price * (1.0 + slip_pct)
    notional = qty * fill_price
    stamp = notional * float(costs_cfg["stamp_duty_buy_pct"])
    exch = notional * float(costs_cfg["exchange_charge_pct"])
    sebi = notional * float(costs_cfg["sebi_fee_pct"])
    gst = (exch + sebi) * float(costs_cfg["gst_pct"])
    explicit = stamp + exch + sebi + gst
    slippage_inr = qty * raw_price * slip_pct
    return fill_price, TradeCosts(
        stt=0.0,
        stamp_duty=stamp,
        exchange_charge=exch,
        sebi_fee=sebi,
        gst=gst,
        dp_charge=0.0,
        explicit_fees=explicit,
        slippage_cost=slippage_inr,
        total_cost=explicit + slippage_inr,
    )


def compute_sell_costs(
    qty: int, raw_price: float, costs_cfg: dict[str, Any], slippage_mult: float = 1.0
) -> tuple[float, TradeCosts]:
    """Return (fill_price, TradeCosts) for a sell order."""
    slip_pct = float(costs_cfg["slippage_pct"]) * slippage_mult
    fill_price = raw_price * (1.0 - slip_pct)
    notional = qty * fill_price
    stt = notional * float(costs_cfg["stt_sell_pct"])
    exch = notional * float(costs_cfg["exchange_charge_pct"])
    sebi = notional * float(costs_cfg["sebi_fee_pct"])
    gst = (exch + sebi) * float(costs_cfg["gst_pct"])
    dp = float(costs_cfg["dp_charge_sell_inr"]) if qty > 0 else 0.0
    explicit = stt + exch + sebi + gst + dp
    slippage_inr = qty * raw_price * slip_pct
    return fill_price, TradeCosts(
        stt=stt,
        stamp_duty=0.0,
        exchange_charge=exch,
        sebi_fee=sebi,
        gst=gst,
        dp_charge=dp,
        explicit_fees=explicit,
        slippage_cost=slippage_inr,
        total_cost=explicit + slippage_inr,
    )


def max_buy_fee_rate(costs_cfg: dict[str, Any]) -> float:
    """Proportional explicit fee rate on buy notional."""
    exch = float(costs_cfg["exchange_charge_pct"])
    sebi = float(costs_cfg["sebi_fee_pct"])
    gst = (exch + sebi) * float(costs_cfg["gst_pct"])
    return float(costs_cfg["stamp_duty_buy_pct"]) + exch + sebi + gst


def calculate_position_size(
    equity: float,
    cash: float,
    entry_price: float,
    atr14: float,
    risk_cfg: dict[str, Any],
    costs_cfg: dict[str, Any],
    half_size: bool = False,
    slippage_mult: float = 1.0,
) -> tuple[int, float]:
    """Compute share quantity and stop price using ATR stop and 1% equity risk.

    Quantity = floor(min(risk_pct * equity / (entry - stop), equity / entry)),
    capped so cash covers fill_price * (1 + buy_fee_rate) without leverage.
    """
    if entry_price <= 0 or atr14 <= 0 or math.isnan(atr14) or equity <= 0 or cash <= 0:
        return 0, 0.0

    stop_dist = float(risk_cfg["stop_atr_mult"]) * atr14
    stop_price = entry_price - stop_dist
    if stop_dist <= 0 or stop_price <= 0:
        return 0, 0.0

    risk_budget = float(risk_cfg["risk_per_trade_pct"]) * equity
    if half_size:
        risk_budget *= 0.5

    max_pos_pct = float(risk_cfg.get("max_position_pct", 1.0))
    qty_by_risk = risk_budget / stop_dist
    qty_by_equity = (equity * max_pos_pct * (0.5 if half_size else 1.0)) / entry_price
    fee_rate = max_buy_fee_rate(costs_cfg)
    qty_by_cash = cash / (entry_price * (1.0 + fee_rate))

    qty = int(math.floor(min(qty_by_risk, qty_by_equity, qty_by_cash)))
    return max(qty, 0), stop_price


class RiskManager:
    """Tracks equity peak, drawdown pause, permanent stop, and monthly target."""

    def __init__(self, risk_cfg: dict[str, Any]):
        self.initial_capital = float(risk_cfg["initial_capital"])
        self.drawdown_pause_pct = float(risk_cfg["drawdown_pause_pct"])
        self.drawdown_pause_days = int(risk_cfg["drawdown_pause_days"])
        self.overall_max_loss_pct = float(risk_cfg["overall_max_loss_pct"])
        self.monthly_target_pct = float(risk_cfg["monthly_target_pct"])
        self.max_hold_days = int(risk_cfg["max_hold_days"])

        self.peak_equity = self.initial_capital
        self.dd_reference_peak = self.initial_capital
        self.pause_remaining = 0
        self.half_size_mode = False
        self.pause_peak_reference: float | None = None
        self.permanently_stopped = False

        self.current_month: str | None = None
        self.month_start_equity = self.initial_capital
        self.monthly_target_hit = False

        # Counters for risk reporting
        self.pause_events: list[dict[str, Any]] = []
        self.permanent_stop_date: str | None = None
        self.months_hitting_target: set[str] = set()

    def start_of_day(self, date_str: str, prev_close_equity: float) -> None:
        """Roll month tracking at the start of a new calendar month."""
        ym = date_str[:7]
        if self.current_month is None:
            self.current_month = ym
            self.month_start_equity = prev_close_equity
            self.monthly_target_hit = False
        elif ym != self.current_month:
            self.current_month = ym
            self.month_start_equity = prev_close_equity
            self.monthly_target_hit = False

    def update_end_of_day(
        self, date_str: str, equity: float, has_position: bool
    ) -> str | None:
        """Update risk state after day t close. Returns forced-exit reason if triggered."""
        # Tick down existing pause at end of trading day
        if self.pause_remaining > 0:
            self.pause_remaining -= 1
            if self.pause_remaining == 0:
                # Reset drawdown reference when resuming at half size so we don't re-pause on the same drawdown
                self.dd_reference_peak = equity

        # Update peak equity and drawdown reference peak
        if equity > self.dd_reference_peak:
            self.dd_reference_peak = equity
        if equity > self.peak_equity:
            self.peak_equity = equity
            if self.half_size_mode and (
                self.pause_peak_reference is None or equity > self.pause_peak_reference
            ):
                self.half_size_mode = False
                self.pause_peak_reference = None

        # Monthly profit target check
        if self.month_start_equity > 0:
            month_ret = equity / self.month_start_equity - 1.0
            if month_ret >= self.monthly_target_pct:
                self.monthly_target_hit = True
                if self.current_month is not None:
                    self.months_hitting_target.add(self.current_month)

        # 1. Overall max loss check (10% below starting capital -> stop permanently)
        overall_floor = self.initial_capital * (1.0 - self.overall_max_loss_pct)
        if not self.permanently_stopped and equity <= overall_floor:
            self.permanently_stopped = True
            self.permanent_stop_date = date_str
            if has_position:
                return "OVERALL_MAX_LOSS"
            return None

        # 2. Drawdown pause check (8% below reference peak equity)
        dd = (
            (self.dd_reference_peak - equity) / self.dd_reference_peak
            if self.dd_reference_peak > 0
            else 0.0
        )
        can_trigger_pause = (
            not self.permanently_stopped
            and self.pause_remaining == 0
            and dd >= self.drawdown_pause_pct
        )
        if can_trigger_pause:
            self.pause_remaining = self.drawdown_pause_days
            self.half_size_mode = True
            self.pause_peak_reference = self.peak_equity
            self.pause_events.append(
                {
                    "date": date_str,
                    "equity": equity,
                    "peak_equity": self.peak_equity,
                    "drawdown_pct": (self.peak_equity - equity) / self.peak_equity,
                }
            )
            if has_position:
                return "DRAWDOWN_PAUSE"

        return None

    def entry_block_reason(self) -> str | None:
        """Return blocking rule name if new entries are currently disallowed."""
        if self.permanently_stopped:
            return "PERMANENT_STOP_BLOCK"
        if self.pause_remaining > 0:
            return "DRAWDOWN_PAUSE_BLOCK"
        if self.monthly_target_hit:
            return "MONTHLY_TARGET_BLOCK"
        return None
