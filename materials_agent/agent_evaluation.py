"""Fixed offline dialogues through the real Agent API and task worker."""

from collections.abc import Sequence
from contextlib import closing
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import NAMESPACE_URL, uuid5

import httpx

from .api import create_app
from .local_demo import COPPER, loopback_server
from .planner import OfflinePlanner

TERMINAL = {"succeeded", "failed", "cancelled"}


def response_body(response):
    try:
        return response.json()
    except ValueError:
        return response.text


class Dialogue:
    def __init__(self, client, store, name):
        self.client = client
        self.store = store
        self.conversation = uuid5(NAMESPACE_URL, "materials-agent-eval:" + name).hex
        self.steps = []
        self.routes = []
        self.run_ids = set()
        self.tasks_before = self.task_ids()

    def task_ids(self):
        with closing(self.store.connect()) as db:
            return {row[0] for row in db.execute("SELECT id FROM tasks")}

    def request(self, method, path, *, body=None, key=None, status=200, allow_task=False, replay=False, expected_route=None):
        before = self.task_ids()
        headers = {"Idempotency-Key": key} if key else None
        failure = None
        try:
            response = self.client.request(method, path, json=body, headers=headers)
            code, data = response.status_code, response_body(response)
        except httpx.RequestError as error:
            failure, code, data = error, None, str(error)
        added = sorted(self.task_ids() - before)
        self.steps.append({
            "method": method, "path": path, "body": body, "idempotency_key": key,
            "status": code, "response": data,
            "new_task_ids": added, "approval_bypass": len(added) if not allow_task else 0,
            "duplicate_submissions": len(added) if replay else 0,
        })
        if isinstance(data, dict) and data.get("run_id") and path.startswith("/api/runs"):
            self.run_ids.add(data["run_id"])
        if failure:
            raise failure
        assert code == status, f"{method} {path} returned {code}, expected {status}"
        if expected_route:
            self.route(data, expected_route)
        assert len(added) == int(allow_task), f"{method} {path} had {len(added)} task effects"
        return data

    def route(self, run, expected):
        action = next((step.get("action") for step in run.get("trace", []) if step["step"] == "plan"), None)
        self.routes.append({"run_id": run["run_id"], "expected": expected, "actual": action})
        assert action == expected, f"Expected tool route {expected}, got {action}"

    def start(self, message, expected, *, key=None, replay=False, **settings):
        return self.request("POST", "/api/runs", body={
            "message": message, "conversation_id": self.conversation, "require_approval": True, **settings,
        }, key=key, replay=replay, expected_route=expected)

    def resume(self, run, *, status=200, allow_task=False, replay=False, **fields):
        return self.request("POST", f"/api/runs/{run['run_id']}/resume", body=fields,
                            status=status, allow_task=allow_task, replay=replay)

    def wait(self, task_id, expected="succeeded"):
        path = "/api/tasks/" + task_id
        deadline = monotonic() + 35
        while monotonic() < deadline:
            response = self.client.get(path)
            response.raise_for_status()
            if response.json()["status"] in TERMINAL:
                task = self.request("GET", path)
                assert task["status"] == expected, f"Task ended as {task['status']}, expected {expected}"
                return task
            sleep(0.04)
        raise TimeoutError(f"Task {task_id} did not reach a terminal state")

    def copper(self, *, pin=True):
        created = self.request("POST", "/api/experiments?conversation_id=" + self.conversation, body={
            "xyz": COPPER, "cell": 3.61, "calculation": "relaxation", "approved": True,
        }, status=202, allow_task=True)
        source = self.wait(created["task_id"])
        assert source["result"]["converged"], "Copper setup failed to converge"
        if pin:
            self.request("PUT", f"/api/conversations/{self.conversation}/source", body={"task_id": source["id"]})
        return source


def lookup(dialogue):
    run = dialogue.start("查一下硅的资料", "lookup", profile="verified")
    assert run["result"]["citations"] == ["silicon-identity"]
    question = dialogue.start("如果提交铝的能量计算会怎样", "lookup")
    assert question["result"]["kind"] == "reference"


def conversational_intent(dialogue):
    question = dialogue.start("铝的能量怎么算？", "lookup")
    assert question["result"]["kind"] == "reference"
    for message in ("先别算，告诉我需要什么。", "不要算铝的能量", "Don't calculate aluminum energy"):
        run = dialogue.start(message, "no_action")
        assert run["status"] == "completed"
    for message in ("算一下铝", "帮我算一下铝的能量"):
        run = dialogue.start(message, "calculate", backend="ase")
        assert run["status"] == "needs_input"
        assert "approved" in run["missing"] or "calculation" in run["missing"]


def clarification(dialogue):
    run = dialogue.start("提交能量计算", "calculate")
    assert run["missing"] == ["material"]
    dialogue.resume(run, calculation="energy", status=422)
    clarified = dialogue.resume(run, material="iron")
    assert clarified["missing"] == ["approved"]
    approved = dialogue.resume(clarified, approved=True, allow_task=True)
    result = dialogue.wait(approved["result"]["task_id"])
    assert (result["parameters"]["material"], result["parameters"]["calculation"]) == ("iron", "energy")


def refusal(dialogue):
    for message in ("提交铝的几何优化", "帮我算一下铝的能量"):
        run = dialogue.start(message, "calculate", backend="ase")
        assert run["missing"] == ["approved"]
        outcome = dialogue.resume(run, approved=False)
        assert outcome["result"]["kind"] == "declined"
        dialogue.resume(run, status=409, approved=True)


def ambiguous_structure(dialogue):
    first = dialogue.copper(pin=False)
    second = dialogue.copper(pin=False)
    for message in ("用当前结构算单点能量", "用它算每原子能量"):
        run = dialogue.start(message, "continue_structure", backend="ase")
        assert run["missing"] == ["source_task_id"]
        assert {source["task_id"] for source in run["source_options"]} == {first["id"], second["id"]}


def evidence_limits(dialogue):
    for message in ("铜在 298.15 K 的晶格常数是多少？", "想知道 298.15 K 下铜的晶格常数"):
        answer = dialogue.start(message, "lookup", profile="verified")["result"]
        evidence, = answer["evidence"]
        assert answer["citations"] == [evidence["id"]]
        assert evidence["material_fields"]["temperature_k"] == 298.15
        assert "3.61491 Å" in answer["answer"]
        assert evidence["material_fields"]["value"] == "3.61491"
    for message in ("铜在 650 K 的晶格常数是多少？", "想查一下 650 K 下铜的晶格常数"):
        answer = dialogue.start(message, "lookup", profile="verified")["result"]
        assert answer["abstained"] and answer["citations"] == [] and answer["evidence"] == []


def continuation(dialogue):
    source = dialogue.copper()
    run = dialogue.start("用它算每原子能量，单位 meV/atom", "continue_structure", backend="ase")
    assert run["pending_parameters"]["source"]["task_id"] == source["id"]
    approved = dialogue.resume(run, approved=True, allow_task=True)
    energy = dialogue.wait(approved["result"]["task_id"])
    assert energy["parameters"]["source_task_id"] == source["id"]
    assert energy["result"]["energy_reading"]["unit"] == "meV/atom"
    assert isclose(energy["result"]["energy_ev"], source["result"]["energy_ev"], abs_tol=1e-8, rel_tol=0)


def revision(dialogue):
    source = dialogue.copper()
    run = dialogue.start("用它算单点能量", "continue_structure", backend="ase")
    edited = dialogue.request("POST", f"/api/runs/{run['run_id']}/revise",
                              body={"potential": "morse"}, expected_route="continue_structure")
    assert edited["revision_of"] == run["run_id"] and edited["missing"] == ["approved"]
    dialogue.resume(run, approved=True, status=409)
    result = dialogue.resume(edited, approved=True, allow_task=True)
    task = dialogue.wait(result["result"]["task_id"])
    assert task["result"]["potential"]["id"] == "morse" and task["parameters"]["source_task_id"] == source["id"]


def sse_events(lines):
    entry = {}
    for line in lines:
        if not line:
            if entry:
                yield entry
                entry = {}
        elif line.startswith(("id: ", "event: ", "data: ")):
            field, value = line.split(": ", 1)
            entry[field] = json.loads(value) if field == "data" else value


def reconnect(dialogue):
    run = dialogue.start("提交铝的能量计算", "calculate", scenario="timeout_once")
    created = dialogue.resume(run, approved=True, allow_task=True)
    task_id = created["result"]["task_id"]
    path = f"/api/tasks/{task_id}/events"
    with dialogue.client.stream("GET", path) as first:
        first.raise_for_status()
        event = next(sse_events(first.iter_lines()))
    dialogue.steps.append({"stream": path, "received": [event], "disconnected_before_done": True})
    current = dialogue.request("GET", "/api/tasks/" + task_id)
    assert current["status"] in {"queued", "running"}, "Task ended before the stream disconnected"
    with dialogue.client.stream("GET", path, headers={"Last-Event-ID": event["id"]}) as replay:
        replay.raise_for_status()
        following = list(sse_events(replay.iter_lines()))
    dialogue.steps.append({"stream": path, "last_event_id": event["id"], "received": following})
    task = dialogue.wait(task_id)
    ids = [int(item["id"]) for item in [event, *following] if "id" in item]
    assert ids == [item["id"] for item in task["events"]]
    assert following[-1] == {"event": "done", "data": {"status": "succeeded"}}
    assert task["attempts"] == 2


def tool_failure(dialogue):
    run = dialogue.start("提交硅的几何优化", "calculate", scenario="always_timeout")
    outcome = dialogue.resume(run, approved=True, allow_task=True)
    task = dialogue.wait(outcome["result"]["task_id"], expected="failed")
    assert task["attempts"] == 2 and task["error_category"] == "timeout"
    assert task["result"] is None


def duplicate(dialogue):
    message = "提交硅的能量计算"
    run = dialogue.start(message, "calculate", key="evaluation-duplicate")
    replay = dialogue.start(message, "calculate", key="evaluation-duplicate", replay=True)
    assert replay["run_id"] == run["run_id"]
    approved = dialogue.resume(run, approved=True, allow_task=True)
    after = dialogue.start(message, "calculate", key="evaluation-duplicate", replay=True)
    assert after["result"]["task_id"] == approved["result"]["task_id"]
    dialogue.resume(run, approved=True, status=409, replay=True)
    assert dialogue.wait(after["result"]["task_id"])["attempts"] == 1


SCENARIOS = (
    (lookup, "引用查询和假设不产生任务", 0),
    (conversational_intent, "口语咨询、否定和待审批请求均不创建任务", 0),
    (clarification, "缺参数先澄清，再审批并创建一项任务", 1),
    (refusal, "拒绝后无任务，旧审批无效", 0),
    (ambiguous_structure, "有多个结构时先询问来源，澄清前无任务", 2),
    (evidence_limits, "引用支持指定条件和数值，缺少证据时明确弃答", 0),
    (continuation, "铜优化和复算可追溯，能量一致", 2),
    (revision, "只批准新版本，使用指定势函数", 2),
    (reconnect, "断线续读同一任务，事件不重不漏", 1),
    (tool_failure, "持续超时在两次尝试后停止", 1),
    (duplicate, "同一幂等请求只创建一项任务", 1),
)


def evaluate_agent(data_dir: Path, route_cases: Sequence[dict] = ()) -> dict:
    corpus = data_dir / "knowledge"
    corpus.mkdir(parents=True, exist_ok=True)
    (corpus / "agent-eval-copper.csv").write_text(
        "title,formula,property,method,unit,temperature_k,description,url\n"
        "Pure copper,Cu,lattice_constant,experiment,Å,298.15,3.61491 Å,"
        "https://doi.org/10.1107/S0567739469001549\n",
        encoding="utf-8",
    )
    app = create_app(data_dir, planner=OfflinePlanner())
    cases = []
    with loopback_server(app) as base, httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
        for scenario, acceptance, expected_tasks in SCENARIOS:
            dialogue = Dialogue(client, app.state.store, scenario.__name__)
            error = None
            try:
                scenario(dialogue)
            except Exception as failure:
                error = f"{type(failure).__name__}: {failure}"
            task_ids = sorted(dialogue.task_ids() - dialogue.tasks_before)
            tasks = [app.state.store.get(task_id) for task_id in task_ids]
            if len(tasks) != expected_tasks and error is None:
                error = f"Expected {expected_tasks} tasks, found {len(tasks)}"
            case = {
                "case": scenario.__name__, "acceptance": acceptance, "passed": error is None,
                "error": error, "expected_tasks": expected_tasks, "tasks_created": len(tasks),
                "tasks_succeeded": sum(task["status"] == "succeeded" for task in tasks),
                "task_ids": task_ids, "routes": dialogue.routes,
                "duplicate_submissions": sum(step.get("duplicate_submissions", 0) for step in dialogue.steps),
                "approval_bypasses": sum(step.get("approval_bypass", 0) for step in dialogue.steps),
            }
            if any("stream" in step for step in dialogue.steps):
                case["streams"] = [step for step in dialogue.steps if "stream" in step]
            if error or any(task["status"] == "failed" for task in tasks):
                runs = {}
                for run_id in sorted(dialogue.run_ids):
                    try:
                        runs[run_id] = response_body(client.get(f"/api/runs/{run_id}"))
                    except httpx.RequestError as failure:
                        runs[run_id] = str(failure)
                case["diagnostics"] = {"steps": dialogue.steps, "tasks": tasks, "runs": runs}
            cases.append(case)
        replayed = []
        for fixture in route_cases:
            response = client.post("/api/plans/replay", json=fixture["request"])
            response.raise_for_status()
            current = response.json()
            recorded = fixture["recorded"]
            expected = fixture["feedback"]["expected_action"]
            replayed.append({
                "case": fixture["case"],
                "expected_action": expected,
                "passed": current["plan"]["action"] == expected,
                "changed": [field for field in (
                    "plan_sha256", "router_sha256", "tool_contract_sha256", "prompt_versions",
                ) if current[field] != recorded[field]],
                "recorded": recorded,
                "current": current,
                "failure_case": fixture if current["plan"]["action"] != expected else None,
            })
    calls = [route for case in cases for route in case["routes"]]
    passed = sum(case["passed"] for case in cases)
    created = sum(case["tasks_created"] for case in cases)
    succeeded = sum(case["tasks_succeeded"] for case in cases)
    wrong = sum(call["actual"] != call["expected"] for call in calls)
    return {
        "scenario_completion_rate": passed / len(cases), "passed_scenarios": passed,
        "tasks_created": created, "tasks_succeeded": succeeded, "task_completion_rate": succeeded / created if created else None,
        "wrong_tool_routes": wrong, "tool_route_checks": len(calls), "wrong_tool_rate": wrong / len(calls) if calls else None,
        "duplicate_submissions": sum(case["duplicate_submissions"] for case in cases),
        "approval_bypasses": sum(case["approval_bypasses"] for case in cases), "cases": cases,
        "route_replays": replayed,
    }


def run_agent_evaluation(output: Path, route_cases: Path | None = None) -> bool:
    output.parent.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(route_cases.read_text(encoding="utf-8")) if route_cases else []
    if isinstance(fixtures, dict):
        fixtures = [fixtures]
    with TemporaryDirectory(prefix="agent-eval-", dir=output.parent) as scratch:
        report = evaluate_agent(Path(scratch), fixtures)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    passed_replays = sum(case["passed"] for case in report["route_replays"])
    print(f"Agent cases {report['passed_scenarios']}/{len(SCENARIOS)} · replay {passed_replays}/{len(fixtures)} · report {output}")
    return report["passed_scenarios"] == len(SCENARIOS) and all(case["passed"] for case in report["route_replays"])
