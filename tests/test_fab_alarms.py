import json
from pathlib import Path

import pytest

from materials_agent.cli import execute, parser
from materials_agent.fab_alarms import query_alarm


DATASET = Path(__file__).resolve().parents[1] / "evals" / "fab_alarms.json"


def run_alarm(*options):
    args = parser().parse_args(["fab-alarm", str(DATASET), "ALM-017", "--shift", "DAY", *options])
    return execute(args, None)


def test_alarm_timeline_counts_only_the_selected_device_and_shift():
    result = run_alarm("--device", "DEMO-01")
    assert result["status"] == "answered"
    assert result["event_count"] == 2
    assert [event["id"] for event in result["timeline"]] == ["EV-02", "EV-03"]


def test_shared_alarm_code_requires_equipment_clarification():
    result = run_alarm()
    assert result["status"] == "clarify_device"
    assert result["candidates"] == {"DEMO-01": "SIM-A", "DEMO-02": "SIM-B"}
    assert "procedure" not in result


def test_missing_handover_does_not_borrow_another_devices_order():
    result = run_alarm("--device", "DEMO-02")
    assert result["status"] == "manual_review"
    assert result["procedure"]["id"] == "SOP-B-V1"
    assert result["work_orders"] == []


def test_previous_shift_order_remains_distinct_from_current_procedure():
    result = run_alarm("--device", "DEMO-01")
    assert result["previous_shift"] == "NIGHT"
    assert result["procedure"]["id"] == "SOP-A-V2"
    assert result["procedure"]["source_version"] == "2"
    assert "台账 B" in result["procedure"]["text"]
    assert result["work_orders"][0]["id"] == "WO-101"
    assert "台账 A" in result["work_orders"][0]["text"]


@pytest.mark.parametrize("active_versions", [0, 2])
def test_procedure_requires_exactly_one_applicable_version(active_versions):
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    current = dataset["procedures"][1]
    dataset["procedures"] = [
        dict(current, id=f"SOP-{number}") for number in range(active_versions)
    ]
    result = query_alarm(dataset, "ALM-017", "DAY", "DEMO-01")
    assert result["status"] == "manual_review"
    assert result["procedure"] is None
