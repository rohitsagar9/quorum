"""Smoke tests verifying all saved outputs consistency and dashboard error handling."""

import pytest

import app


@pytest.mark.parametrize("model_sub", ["", "v2", "posthoc_v1", "posthoc_v2", "appendix_juniorbees"])
def test_outputs_exist_and_match_summary(model_sub):
    for period in ("train", "validation", "holdout", "full"):
        summary = app.load_json_output(f"{period}/summary.json", model_sub=model_sub)
        trades = app.load_csv_output(f"{period}/trades.csv", model_sub=model_sub)
        eq = app.load_csv_output(f"{period}/equity_curve.csv", model_sub=model_sub)
        assert summary["summary"]["trade_count"] == len(trades)
        assert summary["summary"]["final_equity"] == pytest.approx(
            float(eq["equity"].iloc[-1]), rel=1e-9
        )

    latest = app.load_json_output("latest_decision.json", model_sub=model_sub)
    assert latest["action"] in {"BUY", "SELL", "HOLD", "STAY OUT"}
    assert "reason" in latest and len(latest["reason"]) > 0


def test_missing_output_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)
    with pytest.raises(app.MissingOutputsError, match="python run.py"):
        app.load_json_output("latest_decision.json")


def test_dashboard_headline_and_experiments_layout():
    assert list(app.HEADLINE_MODELS.keys())[0] == "v1 (Original — Headline)"
    assert "" in app.HEADLINE_MODELS.values()
    assert "posthoc_v1" in app.HEADLINE_MODELS.values()
    assert set(["v2", "posthoc_v2", "appendix_juniorbees"]).issubset(
        set(app.EXPERIMENT_MODELS.values())
    )
