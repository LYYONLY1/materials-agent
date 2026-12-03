"""Screen a one-dimensional strain series with two calculation methods."""

import csv
import json
from contextlib import nullcontext
from hashlib import sha256
from html import escape
from io import StringIO
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean
from uuid import uuid4

import httpx
import numpy as np

from .calculator import structure_xyz
from .data_lock import data_lock
from .structures import parse_structure, require_periodic_cubic
from .transforms import Strain, transformed


MAX_CANDIDATES = 24


def candidates(xyz: str, strains: list[float]) -> list[dict]:
    if not 1 <= len(strains) <= MAX_CANDIDATES:
        raise ValueError(f"Provide 1–{MAX_CANDIDATES} strain percentages")
    atoms = parse_structure(xyz, None)
    require_periodic_cubic(atoms)
    unique = {}
    for percent in sorted(strains):
        strain = Strain(kind="strain", percent=(percent,) * 3)
        structure = structure_xyz(transformed(atoms.copy(), [strain]))
        digest = sha256(structure.encode()).hexdigest()
        unique.setdefault(digest, {"percent": percent, "structure_sha256": digest})
    return list(unique.values())


def choose(rows: list[dict], checked: dict[float, float], attempted: set[float]) -> tuple[dict, dict]:
    remaining = [row for row in rows if row["percent"] not in attempted]
    if not checked:
        selected = min(remaining, key=lambda row: (row["low_energy_ev"], row["percent"]))
        return selected, {"selection_rule": "lowest_prescreen", "uncertainty_ev": 0.0}
    coordinates = sorted(checked)
    low = {row["percent"]: row["low_energy_ev"] for row in rows}
    residuals = [checked[x] - low[x] for x in coordinates]
    span = max(low) - min(low)
    scale = max(float(np.ptp(list(low.values()))), float(np.ptp(residuals)))

    def acquisition(row):
        x = row["percent"]
        uncertainty = scale * min(abs(x - point) for point in coordinates) / span if span else 0.0
        expected = row["low_energy_ev"] + float(np.interp(x, coordinates, residuals))
        return expected - uncertainty, x, expected, uncertainty

    selected = min(remaining, key=acquisition)
    score, _, expected, uncertainty = acquisition(selected)
    return selected, {"selection_rule": "adjusted_energy", "estimated_energy_ev": expected,
                      "uncertainty_ev": uncertainty, "selection_score_ev": score}


def check_budget(budget: int, count: int) -> None:
    if not 1 <= budget <= count:
        raise ValueError("The review budget must fit the number of distinct candidates")


def screen(client, source: str, strains: list[float], budget: int, high_method: str,
           *, approved: bool, batch_dir: Path | None = None) -> dict:
    xyz = client.structure(source)
    rows = candidates(xyz, strains)
    check_budget(budget, len(rows))
    report = {
        "source_task_id": source, "candidate_count": len(rows), "review_budget": budget,
        "prescreen_method": "emt", "review_method": high_method, "candidates": rows,
        "status": "draft", "reviews": [],
    }
    if not approved:
        return report
    if batch_dir is not None:
        batch_dir.mkdir(parents=True, exist_ok=True)
    with data_lock(batch_dir) if batch_dir is not None else nullcontext():
        return run_screen(client, xyz, report, batch_dir / "screening.json" if batch_dir is not None else None)


def run_screen(client, xyz, report, checkpoint):
    identity = {
        "source_task_id": report["source_task_id"], "review_budget": report["review_budget"],
        "review_method": report["review_method"],
        "candidates": [{**row} for row in report["candidates"]],
    }
    if checkpoint is not None:
        identity["server"] = str(client.http.base_url)
    if checkpoint is not None and checkpoint.is_file():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["inputs"] != identity:
            raise ValueError("This screening directory belongs to a different source, server, or screening configuration")
        report = saved
        if report["status"] == "completed":
            return report
        if "potential_identities" not in report and (
            report["reviews"] or any(row.get("prescreen") for row in report["candidates"])
        ):
            raise ValueError("历史批次未记录势函数版本。可导出已有结果，请使用新批次目录重新筛选。")
    else:
        report.update(batch_id=uuid4().hex, inputs=identity)

    active_identities = {
        method: client.request("GET", f"/api/potentials/{method}/identity").json()
        for method in dict.fromkeys(("emt", report["review_method"]))
    }
    identities = report.setdefault("potential_identities", active_identities)
    for method, current in active_identities.items():
        previous = identities[method]
        if previous["signature"] != current["signature"]:
            details = [
                f"{key}: {previous['settings'].get(key)} → {current['settings'].get(key)}"
                for key in ("model_sha256", "package_version")
                if previous["settings"].get(key) != current["settings"].get(key)
            ]
            raise ValueError(f"筛选已暂停，{method} 势函数版本已变化" + (" · " + " · ".join(details) if details else ""))

    def save():
        if checkpoint is not None:
            pending = checkpoint.with_suffix(".tmp")
            pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            pending.replace(checkpoint)

    def calculate(row, method, entry):
        if entry.get("finished"):
            return True
        entry.pop("error", None)
        task_key = sha256(json.dumps([report["batch_id"], row["structure_sha256"], method]).encode()).hexdigest()
        try:
            if "task_id" not in entry:
                task = client.request("POST", "/api/experiments", json={
                    "xyz": xyz, "format": "extxyz", "calculation": "energy", "potential": method,
                    "transformations": [{"kind": "strain", "percent": [row["percent"]] * 3}],
                    "approved": True, "reuse_cached": True,
                    "expected_potential_signature": identities[method]["signature"],
                }, headers={"Idempotency-Key": task_key}).json()
                entry.update(task)
                save()
            result = client.wait(entry["task_id"])
        except (httpx.HTTPError, TimeoutError) as error:
            entry["error"] = str(error)
            return False
        entry["finished"] = True
        if result["status"] != "succeeded":
            entry["error"] = result.get("error") or result["status"]
        else:
            entry["energy_ev"] = result["result"]["energy_ev"]
        return True

    rows = report["candidates"]
    budget = report["review_budget"]
    report["status"] = "partial"
    save()
    for row in rows:
        entry = row.setdefault("prescreen", {})
        finished = calculate(row, "emt", entry)
        if "energy_ev" in entry:
            row["low_energy_ev"] = entry["energy_ev"]
        save()
        if not finished and checkpoint is not None:
            return report
    eligible = [row for row in rows if "low_energy_ev" in row]
    by_percent = {row["percent"]: row for row in eligible}
    checked, attempted, reviews = {}, set(), report["reviews"]
    for index in range(min(budget, len(eligible))):
        if index == len(reviews):
            row, selection = choose(eligible, checked, attempted)
            reviews.append({"percent": row["percent"], **selection})
            save()
        review = reviews[index]
        percent = review["percent"]
        attempted.add(percent)
        finished = calculate(by_percent[percent], report["review_method"], review)
        save()
        if not finished and checkpoint is not None:
            break
        if "energy_ev" in review:
            checked[percent] = review["energy_ev"]
    report["status"] = "completed" if len(checked) == budget and len(eligible) == len(rows) else "partial"
    report["best_review"] = min(checked, key=checked.get) if checked else None
    save()
    return report


def screening_report(report: dict, *, format: str) -> str:
    if not isinstance(report, dict) or not isinstance(report.get("candidates"), list):
        raise ValueError("Expected a screening.json report with candidates")
    reviews = {review["percent"]: (index, review) for index, review in enumerate(report["reviews"], 1)}
    header = (
        "source_task_id", "strain_percent", "structure_sha256", "prescreen_method",
        "prescreen_energy_ev", "prescreen_task_id", "review_method", "review_order",
        "review_energy_ev", "review_task_id", "is_best_review", "selection_rule",
        "estimated_energy_ev", "uncertainty_ev", "selection_score_ev",
    )
    rows = []
    for candidate in report["candidates"]:
        percent = candidate["percent"]
        order, review = reviews.get(percent, (None, {}))
        rows.append((
            report["source_task_id"], percent, candidate["structure_sha256"], report["prescreen_method"],
            candidate.get("low_energy_ev"), candidate.get("prescreen", {}).get("task_id"),
            report["review_method"], order, review.get("energy_ev"), review.get("task_id"),
            percent == report.get("best_review"), review.get("selection_rule"),
            review.get("estimated_energy_ev"), review.get("uncertainty_ev"), review.get("selection_score_ev"),
        ))
    if format == "csv":
        stream = StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
        return stream.getvalue()

    def progress(entries, total):
        done = sum("energy_ev" in entry for entry in entries)
        failed = sum(bool(entry.get("finished") and entry.get("error")) for entry in entries)
        return f"{done}/{total} 项完成，{failed} 项失败"

    prescreens = [candidate.get("prescreen", {}) for candidate in report["candidates"]]
    attention = []
    for stage, entries in (
        ("初筛", [(candidate["percent"], entry) for candidate, entry in zip(report["candidates"], prescreens)]),
        ("复核", [(percent, review) for percent, (_, review) in reviews.items()]),
    ):
        for percent, entry in entries:
            if not entry or "energy_ev" in entry:
                continue
            task = entry.get("task_id")
            if entry.get("finished"):
                state = f"任务 {task} 失败 · {entry['error']}"
            else:
                state = f"已提交任务 {task}，可查询原任务或恢复批次" if task else "尚无任务编号，可恢复原批次"
            attention.append(f"<li>{stage} · {escape(str(percent))}% · {escape(state)}</li>")
    progress_details = f"<ul>{''.join(attention)}</ul>" if attention else ""

    def cells(values, tag):
        return "".join(f"<{tag}>{escape(str(value)) if value is not None else ''}</{tag}>" for value in values)

    explanations = []
    for percent, (_, review) in reviews.items():
        rule = review.get("selection_rule")
        if rule == "lowest_prescreen":
            reason = "在尚未尝试的候选中优先选初筛能量最低的一项。同能量时，应变较小者优先。"
        elif rule == "adjusted_energy":
            reason = (
                f'预估能量 {review["estimated_energy_ev"]:.8g} eV，覆盖奖励 {review["uncertainty_ev"]:.8g} eV，'
                f'两者相减得到 {review["selection_score_ev"]:.8g} eV。'
                "优先选分数最低的一项，同分时应变较小者优先。"
            )
        else:
            reason = "这个批次的记录仅提供已保存的选样顺序和能量。"
        explanations.append(f"<li>应变 {escape(str(percent))}%　{reason}</li>")
    body = "".join(f"<tr>{cells(row, 'td')}</tr>" for row in rows)
    rounds = f"<ol>{''.join(explanations)}</ol>" if explanations else "<p>等待复核选样。</p>"
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>材料筛选结果</title>
<style>
body {{ font: 16px/1.6 system-ui, sans-serif; margin: 2rem; color: #172b3a; }}
li {{ margin-block: .5rem; }} .table {{ overflow-x: auto; }}
table {{ border-collapse: collapse; font-size: .875rem; }}
th, td {{ padding: .5rem; text-align: left; border-bottom: 1px solid #ccc; }}
th {{ background: #edf3f6; }} td {{ overflow-wrap: anywhere; min-width: 5rem; }}
</style>
<main><h1>材料筛选结果</h1>
<p>批次状态 <strong>{escape(str(report["status"]))}</strong></p>
<p>初筛 {progress(prescreens, len(rows))}。复核 {progress(report["reviews"], report["review_budget"])}。</p>
{progress_details}
<h2>为什么选中这些候选</h2>
<p>已有复核结果时，预估能量等于初筛能量加上根据已复核点插值得到的能量偏差。
离已复核应变越远，覆盖奖励越大。这个奖励来自启发式估计。</p>
{rounds}
<h2>候选与原始任务</h2>
<div class="table" tabindex="0"><table><thead><tr>{cells(header, 'th')}</tr></thead><tbody>{body}</tbody></table></div>
</main></html>
"""


def benchmark_selection(rows: list[dict], budget: int, trials: int = 100, *, atom_count: int | None = None) -> dict:
    check_budget(budget, len(rows))
    if atom_count is not None and (type(atom_count) is not int or atom_count < 1):
        raise ValueError("Atom count must be a positive integer")
    if len(rows) > MAX_CANDIDATES or not 1 <= trials <= 1000:
        raise ValueError("Benchmark limits are 24 candidates and 1000 trials")
    keys = ("percent", "low_energy_ev", "high_energy_ev")
    if any(not isinstance(row.get(key), (float, int)) or not isfinite(row[key]) for row in rows for key in keys):
        raise ValueError("Each benchmark candidate requires finite percent, low_energy_ev and high_energy_ev")
    energies = {row["percent"]: row["high_energy_ev"] for row in rows}
    if len(energies) != len(rows):
        raise ValueError("Benchmark candidate strain percentages must be unique")
    minimum = min(energies.values())
    best = {percent for percent, energy in energies.items() if abs(energy - minimum) < 1e-9}
    checked = {}
    for _ in range(budget):
        row, _ = choose(rows, checked, set(checked))
        checked[row["percent"]] = energies[row["percent"]]
    missed = []
    random_gaps = []
    members = sorted(energies)
    for seed in range(trials):
        selected = Random(seed).sample(members, budget)
        random_gaps.append(min(energies[percent] for percent in selected) - minimum)
        if best.isdisjoint(selected):
            missed.append({"seed": seed, "selected": selected})
    active_gap, random_gap = min(checked.values()) - minimum, mean(random_gaps)
    emt_selected = sorted(rows, key=lambda row: (row["low_energy_ev"], row["percent"]))[:budget]
    emt_order = [row["percent"] for row in emt_selected]
    emt_gap = min(energies[percent] for percent in emt_order) - minimum
    report = {"budget": budget, "best_candidates": sorted(best), "active_selected": list(checked),
              "active_hit": not best.isdisjoint(checked), "random_hit_rate": (trials - len(missed)) / trials,
              "active_gap_ev": active_gap, "random_mean_gap_ev": random_gap, "random_misses": missed,
              "emt_selected": emt_order, "emt_hit": not best.isdisjoint(emt_order), "emt_gap_ev": emt_gap}
    if atom_count is not None:
        report.update(atom_count=atom_count, active_gap_mev_per_atom=1000 * active_gap / atom_count,
                      random_mean_gap_mev_per_atom=1000 * random_gap / atom_count,
                      emt_gap_mev_per_atom=1000 * emt_gap / atom_count)
    return report
