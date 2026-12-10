from scripts.repair_audit_ledger import _metric_rows, _reconcile_outcome, _repair_rows


def test_reconcile_outcome_corrects_direction_invalidation_target_and_error():
    payload = {
        "origin": 100.0,
        "directional_regime": "bullish",
        "exact_target_price": 110.0,
        "projected_close": {"price": 108.0},
        "projected_high": {"price": 111.0},
        "projected_low": {"price": 95.0},
        "invalidation": {"below": 98.0},
    }
    original = {
        "actual_high": 111.0, "actual_low": 97.0, "actual_close": 99.0,
        "direction_hit": True, "invalidation_held": True,
        "target_hit": False, "verdict": "MET",
    }

    fixed = _reconcile_outcome(payload, original)

    assert fixed["direction_hit"] is False
    assert fixed["invalidation_held"] is False
    assert fixed["target_hit"] is True
    assert fixed["avg_price_error_usd"] == -11.0
    assert fixed["avg_price_error_pct"] == round(-11 / 108 * 100, 4)
    assert fixed["verdict"] == "INVALIDATED"


def test_repair_is_idempotent_and_persists_horizon_selfaudit():
    from core.store import Store

    store = Store(":memory:")
    payload = {
        "origin": 100.0, "directional_regime": "bullish",
        "exact_target_price": 110.0, "projected_close": {"price": 108.0},
        "projected_high": {"price": 111.0}, "projected_low": {"price": 95.0},
        "invalidation": {"below": 98.0},
    }
    opened, closed = 1_700_000_000_000, 1_700_000_100_000
    plan_id = store.put_qf_horizon_plan(
        "4h", opened, closed, opened, 0, payload, status="SUPERSEDED")
    store.update_qf_horizon_plan(plan_id, "SUPERSEDED", closed, {
        "actual_high": 111.0, "actual_low": 97.0, "actual_close": 99.0,
        "direction_hit": True, "invalidation_held": True,
        "target_hit": False, "verdict": "MET",
    }, score=True)
    rows = store.qf_horizon_plans("4h", 10)

    first = _repair_rows(
        store, [], {"4h": rows, "1h": [], "1d": [], "1w": [], "1M": []},
        None, True, closed + 1)
    repaired = store.qf_horizon_plan("4h", opened)
    second = _repair_rows(
        store, [], {"4h": [repaired], "1h": [], "1d": [], "1w": [], "1M": []},
        None, True, closed + 2)

    assert first["horizon_plans"] == 1
    assert repaired["status"] == "SUPERSEDED"
    assert repaired["outcome"]["target_hit"] is True
    assert repaired["outcome"]["invalidation_held"] is False
    assert second["horizon_plans"] == 0
    assert second["selfaudits"] == 0
    store.close()


def test_metric_report_covers_three_periods_and_unscored_rows():
    rows = [{
        "day_ms": 1_700_000_000_000, "created_ms": 1_700_000_000_000,
        "status": "GRADED", "scored_ms": 1_700_000_100_000,
        "outcome": {"verdict": "MET", "avg_price_error_usd": 12.0,
                    "avg_price_error_pct": 0.1},
    }]
    metrics = _metric_rows(rows, {}, 1_700_000_200_000)

    assert list(metrics["day_plans"]) == ["10d", "30d", "all-time"]
    assert metrics["day_plans"]["all-time"]["wins"] == 1
    assert metrics["day_plans"]["all-time"]["avg_error_usd"] == 12.0
    assert metrics["day_plans"]["10d"]["total"] == 1
