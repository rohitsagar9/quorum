"""Decision engine: composite score, threshold calibration, action, and plain-English reason."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.factors import FACTOR_COLUMNS


FACTOR_LABELS = {
    "f1_trend": "Trend",
    "f2_pullback": "Pullback",
    "f3_fear": "Fear regime",
    "f4_global": "Global cue",
    "f5_tug_of_war": "Tug-of-war",
}


@dataclass(frozen=True)
class Decision:
    action: str  # "BUY", "SELL", "HOLD", "STAY OUT"
    rule: str
    reason: str
    composite: float


def compute_composite(
    factors_df: pd.DataFrame, active_cols: list[str] | None = None
) -> pd.Series:
    """Equal-weight mean of active factor scores; NaN if any active factor is NaN."""
    cols = active_cols if active_cols is not None else FACTOR_COLUMNS
    vals = factors_df[cols]
    valid = vals.notna().all(axis=1)
    comp = vals.mean(axis=1)
    return comp.where(valid, np.nan).rename("composite")


def calibrate_thresholds(
    composite_series: pd.Series,
    entry_percentile: float = 70.0,
    exit_percentile: float = 50.0,
) -> tuple[float, float]:
    """Compute entry and exit thresholds from training composite scores only."""
    valid = composite_series.dropna().to_numpy(dtype=float)
    if len(valid) == 0:
        raise ValueError("Cannot calibrate thresholds on empty composite series.")
    entry_thr = float(np.percentile(valid, entry_percentile))
    exit_thr = float(np.percentile(valid, exit_percentile))
    return entry_thr, exit_thr


def _format_factor_drivers(scores: dict[str, float], top_n: int = 2, ascending: bool = False) -> str:
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=not ascending)
    parts = [f"{FACTOR_LABELS[k]} ({v:+.2f})" for k, v in ordered[:top_n]]
    return ", ".join(parts)


def decide_action(
    scores: dict[str, float],
    composite: float,
    is_long: bool,
    entry_threshold: float,
    exit_threshold: float,
    entry_block_reason: str | None = None,
    active_cols: list[str] | None = None,
) -> Decision:
    """Decide BUY, SELL, HOLD, or STAY OUT with explicit rule and plain-English reason."""
    cols = active_cols if active_cols is not None else FACTOR_COLUMNS
    active_scores = {k: scores[k] for k in cols}
    if np.isnan(composite) or any(np.isnan(active_scores[k]) for k in cols):
        return Decision(
            action="HOLD" if is_long else "STAY OUT",
            rule="WARMUP",
            reason="Warm-up period: insufficient history for all active factors.",
            composite=float("nan"),
        )

    if is_long:
        if composite <= exit_threshold:
            weak = _format_factor_drivers(active_scores, top_n=2, ascending=True)
            return Decision(
                action="SELL",
                rule="COMPOSITE_EXIT",
                reason=(
                    f"Composite {composite:+.3f} <= exit threshold {exit_threshold:+.3f}; "
                    f"dragged down by {weak}."
                ),
                composite=float(composite),
            )
        strong = _format_factor_drivers(active_scores, top_n=2, ascending=False)
        return Decision(
            action="HOLD",
            rule="HOLD_POSITION",
            reason=(
                f"Composite {composite:+.3f} > exit threshold {exit_threshold:+.3f}; "
                f"staying long led by {strong}."
            ),
            composite=float(composite),
        )

    # Flat
    if composite >= entry_threshold:
        strong = _format_factor_drivers(active_scores, top_n=2, ascending=False)
        if entry_block_reason is not None:
            return Decision(
                action="STAY OUT",
                rule=entry_block_reason,
                reason=(
                    f"Composite {composite:+.3f} >= entry threshold {entry_threshold:+.3f} "
                    f"(led by {strong}), but new entry blocked by {entry_block_reason}."
                ),
                composite=float(composite),
            )
        return Decision(
            action="BUY",
            rule="COMPOSITE_ENTRY",
            reason=(
                f"Composite {composite:+.3f} >= entry threshold {entry_threshold:+.3f}; "
                f"driven by {strong}."
            ),
            composite=float(composite),
        )

    weak = _format_factor_drivers(active_scores, top_n=2, ascending=True)
    return Decision(
        action="STAY OUT",
        rule="BELOW_ENTRY",
        reason=(
            f"Composite {composite:+.3f} < entry threshold {entry_threshold:+.3f}; "
            f"held back by {weak}."
        ),
        composite=float(composite),
    )


def get_thresholds_from_config(
    cfg: dict[str, Any], train_composite: pd.Series | None = None
) -> tuple[float, float]:
    """Return frozen thresholds from config, or calibrate from training composite."""
    ecfg = cfg["engine"]
    if ecfg.get("entry_threshold") is not None and ecfg.get("exit_threshold") is not None:
        return float(ecfg["entry_threshold"]), float(ecfg["exit_threshold"])
    if train_composite is None:
        raise ValueError("Thresholds not set in config and no training composite supplied.")
    return calibrate_thresholds(
        train_composite,
        entry_percentile=float(ecfg["entry_percentile"]),
        exit_percentile=float(ecfg["exit_percentile"]),
    )
