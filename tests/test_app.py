"""Phase 7 smoke tests verifying saved outputs consistency and dashboard error handling."""

from pathlib import Path

import pandas as pd
import pytest

import app


def test_outputs_exist_and_match_summary():
    for period in ("train", "validation", "holdout", "full"):
        summary = app.load_json_output(f"{period}/summary.json")
        trades = app.load_csv_output(f"{period}/trades.csv")
        eq = app.load_csv_output(f"{period}/equity_curve.csv")
        assert summary["summary"]["trade_count"] == len(trades)
        assert summary["summary"]["final_equity"] == pytest.approx(
            float(eq["equity"].iloc[-1]), rel=1e-9
        )

    latest = app.load_json_output("latest_decision.json")
    assert latest["action"] in {"BUY", "SELL", "HOLD", "STAY OUT"}
    assert "reason" in latest and len(latest["reason"]) > 0


def test_missing_output_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)
    with pytest.raises(app.MissingOutputsError, match="python run.py"):
        app.load_json_output("latest_decision.json")
