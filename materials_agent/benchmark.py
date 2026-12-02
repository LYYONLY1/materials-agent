"""Closed-loop baseline for the local knowledge and calculation endpoints."""

import argparse
import asyncio
import json
import math
from importlib.metadata import version
from pathlib import Path
import platform
from time import monotonic, perf_counter
from uuid import uuid4

import httpx

QUERIES = ("硅的晶体结构", "工具超时之后怎么办", "Fe element", "火星天气")


async def measure(port: int, requests: int, concurrency: int, slo_ms: float) -> dict:
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",
                                 timeout=5, trust_env=False) as client:
        warmup = await client.get("/api/knowledge/search", params={"q": QUERIES[0]})
        warmup.raise_for_status()
        if "hits" not in warmup.json():
            raise ValueError("Expected the local Materials Agent knowledge API")

        async def runner(offset):
            samples = []
            for index in range(offset, requests, concurrency):
                started = perf_counter()
                try:
                    result = await client.get("/api/knowledge/search",
                                              params={"q": QUERIES[index % len(QUERIES)]})
                    success = result.is_success
                except httpx.RequestError:
                    success = False
                samples.append((1000 * (perf_counter() - started), success))
            return samples

        started = perf_counter()
        batches = await asyncio.gather(*(runner(i) for i in range(concurrency)))
        duration = perf_counter() - started
    samples = sorted(sample for batch in batches for sample in batch)
    successful = sum(ok for _, ok in samples)
    return {
        "requests": requests, "concurrency": concurrency, "successes": successful,
        "slo_ms": slo_ms,
        "p50_ms": round(samples[math.ceil(0.5 * requests) - 1][0], 2),
        "p95_ms": round(samples[math.ceil(0.95 * requests) - 1][0], 2),
        "completion_rps": round(successful / duration, 2),
        "slo_goodput_rps": round(sum(ok and ms <= slo_ms for ms, ok in samples) / duration, 2),
    }


async def measure_workflow(port: int, repetitions: int) -> dict:
    records = []
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
        async def request(method, path, **kwargs):
            response = await client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()

        for _ in range(repetitions):
            started = perf_counter()
            pending = await request("POST", "/api/runs", json={
                "message": "先查铝的资料，再提交几何优化", "backend": "ase",
                "profile": "verified", "conversation_id": uuid4().hex,
            })
            run = f"/api/runs/{pending['run_id']}"
            approved = await request("POST", run + "/resume", json={"approved": True})
            task_id = approved["result"]["task_id"]
            deadline = monotonic() + 45
            while True:
                trace = await request("GET", run + "/trace")
                if trace["task"]["status"] in {"succeeded", "failed", "cancelled"}:
                    break
                if monotonic() >= deadline:
                    raise TimeoutError(f"Benchmark task {task_id} did not finish")
                await asyncio.sleep(0.05)
            records.append({
                "end_to_end_ms": round((perf_counter() - started) * 1000, 2),
                "status": trace["task"]["status"], "trace": trace,
            })

    def distribution(values):
        present = sorted(value for value in values if value is not None)
        if not present:
            return {"samples": 0, "p50": None, "p95": None}
        return {"samples": len(present), **{
            label: present[math.ceil(fraction * len(present)) - 1]
            for label, fraction in (("p50", 0.5), ("p95", 0.95))
        }}

    timing = {"end_to_end_ms": distribution([record["end_to_end_ms"] for record in records])}
    for field in ("retrieval_ms", "model_ms", "queue_wait_ms", "calculator_ms", "worker_slot_ms"):
        timing[field] = distribution([record["trace"]["metered"][field] for record in records])
    return {
        "scenario": "verified_aluminum_relaxation",
        "repetitions": repetitions, "successes": sum(record["status"] == "succeeded" for record in records),
        "environment": {"os": platform.system(), "architecture": platform.machine(),
                        "python": platform.python_version(), "ase": version("ase"), "numpy": version("numpy")},
        "timing": timing, "runs": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--slo-ms", type=float, default=100)
    parser.add_argument("--workflow-runs", type=int, default=0, help="Run 0–20 sequential aluminum workflows")
    parser.add_argument("--output", type=Path, help="Write benchmark JSON to this path")
    args = parser.parse_args()
    if not (1 <= args.port <= 65535 and 1 <= args.concurrency <= min(16, args.requests)
            and args.requests <= 300 and 0 < args.slo_ms < math.inf and 0 <= args.workflow_runs <= 20):
        parser.error("Use 1–300 requests, concurrency 1–16, 0–20 workflow runs, and a positive SLO")
    report = asyncio.run(measure(args.port, args.requests, args.concurrency, args.slo_ms))
    if args.workflow_runs:
        report = {"knowledge": report, "workflow": asyncio.run(measure_workflow(args.port, args.workflow_runs))}
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
