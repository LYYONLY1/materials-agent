"""Offline alarm and handover queries for the simulated Fab example."""

from datetime import datetime

from .retrieval import Chunk, KnowledgeIndex


def retrieve(records, query, kind):
    chunks = [
        Chunk(
            id=record["id"], material=None, title=record["title"],
            text=record["text"], url=None, phrases=(),
            source_kind=kind, source_version=record.get("version"),
        )
        for record in records
    ]
    hits = KnowledgeIndex(chunks).search(query, limit=3)
    return [
        {key: hit[key] for key in ("id", "title", "text", "source_kind", "source_version") if key in hit}
        for hit in hits
    ]


def query_alarm(dataset, alarm, shift_id, device_id=None):
    alarm = alarm.strip().upper()
    shift_id = shift_id.strip().upper()
    device_id = device_id.strip().upper() if device_id else None
    devices = dataset["devices"]
    shifts = dataset["shifts"]
    shift = shifts.get(shift_id)
    if shift is None:
        raise ValueError(f"Unknown shift {shift_id}. Available shifts: {', '.join(shifts)}")
    if device_id and device_id not in devices:
        raise ValueError(f"Unknown equipment ID: {device_id}")

    candidates = {
        key: device["model"] for key, device in devices.items()
        if alarm in device["alarms"] and (device_id is None or key == device_id)
    }
    if not candidates:
        return {"status": "manual_review", "alarm": alarm, "message": "该范围无此告警配置，请核对设备和告警码后转人工。"}
    if len(candidates) > 1:
        return {
            "status": "clarify_device", "alarm": alarm, "candidates": candidates,
            "message": "该告警码适用于多台设备，请提供设备编号以确认适用型号。",
        }

    device_id, model = next(iter(candidates.items()))
    start, end = map(datetime.fromisoformat, (shift["start"], shift["end"]))
    previous = next(
        (key for key, item in shifts.items() if datetime.fromisoformat(item["end"]) == start), None
    )
    timeline = sorted(
        (event for event in dataset["events"]
         if event["device"] == device_id and event["alarm"] == alarm
         and start <= datetime.fromisoformat(event["time"]) < end),
        key=lambda event: datetime.fromisoformat(event["time"]),
    )
    procedures = [
        item for item in dataset["procedures"]
        if item["model"] == model and item["alarm"] == alarm
        and datetime.fromisoformat(item["effective_from"]) <= start
        and (not item.get("effective_to") or start < datetime.fromisoformat(item["effective_to"]))
    ]
    orders = [
        item for item in dataset["work_orders"]
        if item["device"] == device_id and item["alarm"] == alarm and item["shift"] == previous
    ] if previous else []

    # Applicability is checked before retrieval. Conflicting active versions require human review.
    procedure = retrieve(procedures, f"{model} {alarm} 规程", "procedure") if len(procedures) == 1 else []
    history = retrieve(orders, f"{alarm} 交接班 工单", "work_order")
    notes = []
    if not procedure:
        notes.append("无法确认唯一适用的规程版本，请转人工核对。")
    if not history:
        notes.append("未找到上一班适用工单，请人工确认交接记录。")
    if procedure and history:
        notes.append("历史工单仅供回顾。当前处置依据为适用规程。")

    return {
        "status": "answered" if procedure and history else "manual_review",
        "device": device_id, "model": model, "alarm": alarm, "shift": shift_id,
        "timeline": timeline, "event_count": len(timeline), "previous_shift": previous,
        "procedure": procedure[0] if procedure else None, "work_orders": history, "notes": notes,
    }
