import asyncio
import json
import os
import sys
from contextlib import closing
from pathlib import Path

from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from materials_agent import agent_evaluation
from materials_agent.api import create_app
from materials_agent.evaluation import evaluate
from materials_agent.planner import GroundedAnswer, OfflinePlanner
from materials_agent.retrieval import INDEX, markdown_chunks
from materials_agent.tasks import TaskStore


def test_retrieval_ranks_bilingual_phrases_and_limits_scope():
    hits = INDEX.search("crystal structure of aluminum", "aluminum")
    assert hits[0]["id"] == "aluminum-structure"
    assert all(item["material"] in {"aluminum", None} for item in hits)
    assert INDEX.search("铝是什么元素", "aluminum")[0]["id"] == "aluminum-identity"
    assert INDEX.search("火星天气") == []
    assert INDEX.search("annual rainfall in Tokyo") == []


def test_information_request_does_not_enqueue_calculation(tmp_path):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        run = client.post("/api/runs", json={"message": "模拟评分会有能量单位吗？"}).json()
        assert run["result"]["citations"] == ["guide-energy"]
        assert "没有能量单位" in run["result"]["answer"]
        unknown = client.post("/api/runs", json={"message": "火星天气"}).json()
        assert unknown["result"]["abstained"] is True
        assert unknown["trace"][-1]["metrics"]["mode"] == "skipped"
        assert client.get("/api/knowledge/search", params={"q": "工具超时"}).json()["hits"][0]["id"] == "guide-retry"


def test_markdown_import_preserves_heading_and_returns_citation(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "Lab.md").write_text(
        "# 样品编号\n\n硼污染检查样品编号为 B076。\n\n## 原始记录\n\n" + "应力记录。" * 200,
        encoding="utf-8",
    )
    monkeypatch.setenv("MATERIALS_KNOWLEDGE_DIR", str(corpus))
    with TestClient(create_app(tmp_path / "state", start_worker=False)) as client:
        result = client.post("/api/runs", json={"message": "硼污染检查样品编号是什么？"}).json()["result"]
        assert result["citations"] == ["md:Lab.md:1"]
        assert "B076" in result["answer"]
        assert result["evidence"][0]["title"] == "Lab · 样品编号"


def test_markdown_index_skips_empty_sections(tmp_path):
    source = tmp_path / "Lab.md"
    source.write_text("# 空标题\n\n## 测量记录\n\n样品编号 B076。\n\n## 结束\n", encoding="utf-8")
    chunks = markdown_chunks(source)
    assert [(chunk.title, chunk.text) for chunk in chunks] == [("Lab · 测量记录", "样品编号 B076。")]


def test_unknown_citation_is_rejected(tmp_path):
    class InvalidCitationPlanner(OfflinePlanner):
        def answer(self, message, evidence):
            return GroundedAnswer(answer="Unsupported claim", citations=["fake"]), {"mode": "test"}

    with TestClient(create_app(tmp_path, planner=InvalidCitationPlanner())) as client:
        run = client.post("/api/runs", json={"message": "硅是什么"}).json()
        assert run["result"]["abstained"] is True
        assert run["result"]["citations"] == []
        assert "Unsupported claim" not in run["result"]["answer"]


def test_approval_decline_and_restart(tmp_path):
    request = {"message": "提交铝的能量计算", "require_approval": True}
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        paused = client.post("/api/runs", json=request).json()
        assert paused["missing"] == ["approved"]
        assert paused["pending_parameters"]["material"] == "aluminum"
        url = f"/api/runs/{paused['run_id']}"
        assert client.post(f"{url}/resume", json={"approved": "true"}).status_code == 422
    store = TaskStore(tmp_path / "tasks.sqlite")
    with closing(store.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0

    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        assert client.get(url).json()["missing"] == ["approved"]
        declined = client.post(f"{url}/resume", json={"approved": False}).json()
        assert declined["result"] == {"kind": "declined"}
        assert declined["trace"][-1]["approved"] is False
        second = client.post("/api/runs", json=request).json()
        accepted = client.post(f"/api/runs/{second['run_id']}/resume", json={"approved": True}).json()
        assert accepted["result"]["kind"] == "task"
    with closing(store.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1


def test_sse_cursor_replays_only_remaining_events(tmp_path):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        store = TaskStore(tmp_path / "tasks.sqlite")
        task = store.submit("sse-test", "silicon", "energy", "normal")
        claim = store.claim()
        store.finish(claim, result={"simulation": True})
        cursor = store.get(task)["events"][0]["id"]
        result = client.get(f"/api/tasks/{task}/events", headers={"Last-Event-ID": str(cursor)})
        assert result.headers["content-type"].startswith("text/event-stream")
        assert result.text.count("event: task_event") == 2
        events = [json.loads(line.removeprefix("data: ")) for line in result.text.splitlines()
                  if line.startswith("data: ")]
        assert [item.get("event") for item in events] == ["started", "succeeded", None]
        assert events[-1] == {"status": "succeeded"}


def test_event_stream_replays_multiple_pages_before_terminal_event(tmp_path):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        store = TaskStore(tmp_path / "tasks.sqlite")
        task_id = store.submit("sse-pages", "iron", "energy", "normal")
        claim = store.claim()
        first_events = store.get(task_id)["events"]
        with store.write() as db:
            for number in range(54):
                store.event(db, task_id, "progress", 1, number)
        store.finish(claim, result={"simulation": True})
        response = client.get(f"/api/tasks/{task_id}/events?after={first_events[0]['id']}",
                              headers={"Last-Event-ID": str(first_events[1]["id"])})
        assert response.status_code == 200
        assert response.text.count("event: task_event") == 55
        assert response.text.index('"event": "succeeded"') < response.text.index("event: done")


def test_research_calculation_persists_evidence_and_requires_approval(tmp_path):
    message = "先查硅的资料，再提交能量计算"
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        paused = client.post("/api/runs", json={"message": message}).json()
        assert paused["missing"] == ["approved"]
        assert [step["step"] for step in paused["trace"]] == ["plan", "retrieve"]
        assert {item["id"] for item in paused["pending_evidence"]} >= {"silicon-identity"}
        url = f"/api/runs/{paused['run_id']}"
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        resumed = client.post(f"{url}/resume", json={"approved": True}).json()
        assert resumed["result"]["kind"] == "task"
        assert resumed["result"]["evidence"] == paused["pending_evidence"]
        assert [step["step"] for step in resumed["trace"]] == ["plan", "retrieve", "approve", "queue"]


def test_retrieval_metrics_distinguish_misses_and_abstention():
    cases = [
        {"query": "diamond cubic", "material": "silicon", "expected": ["silicon-structure"]},
        {"query": "火星天气", "material": None, "expected": []},
    ]
    report = evaluate(cases, "hybrid")
    assert (report["recall_at_3"], report["mrr"], report["abstention_rate"]) == (1, 1, 1)
    assert report["cases"][1]["recall_at_3"] is None


def test_agent_evaluation_failure_report_retains_observed_route(tmp_path, monkeypatch):
    def wrong_route(dialogue):
        dialogue.start("查一下硅的资料", "calculate")

    monkeypatch.setattr(agent_evaluation, "SCENARIOS", ((wrong_route, "错误路由回放", 0),))
    output = tmp_path / "benchmark.json"
    assert agent_evaluation.run_agent_evaluation(output) is False
    report = json.loads(output.read_text(encoding="utf-8"))
    case = report["cases"][0]
    assert report["wrong_tool_rate"] == 1 and report["approval_bypasses"] == 0
    assert case["routes"][0]["actual"] == "lookup"
    trace = next(iter(case["diagnostics"]["runs"].values()))["trace"]
    assert [node["step"] for node in trace] == ["plan", "retrieve", "lookup"]
    assert case["diagnostics"]["steps"][0]["new_task_ids"] == []


def test_route_feedback_compares_old_and_current_routing_without_submitting(tmp_path):
    fixture = json.loads(Path("evals/route_regressions.json").read_text(encoding="utf-8"))[0]
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        request = {**fixture["request"], "require_approval": False, "conversation_id": None}
        replay = client.post("/api/plans/replay", json=request).json()
        assert replay["plan"]["action"] == fixture["feedback"]["expected_action"] == "no_action"
        assert fixture["recorded"]["plan"]["action"] == "calculate"
        assert replay["plan_sha256"] != fixture["recorded"]["plan_sha256"]
        assert replay["router_sha256"] != fixture["recorded"]["router_sha256"]
        run = client.post("/api/runs", json=request).json()
        assert run["result"]["kind"] == "no_action"
        saved = client.post(f"/api/runs/{run['run_id']}/feedback", json=fixture["feedback"]).json()
        assert saved["request"] == request
        assert saved["recorded"] == replay
        assert client.get("/api/experiments").json()["experiments"] == []


def test_project_knowledge_import_preserves_pdf_page_doi_and_source_versions(tmp_path, monkeypatch):
    folder = tmp_path / "library"
    folder.mkdir()
    pdf = folder / "copper.pdf"
    writer = PdfWriter()
    writer.add_metadata({"/Title": "Copper measurements"})
    for excerpt in ("Copper sample preparation", "Cryofcc measurement 3.61 Angstrom"):
        page = writer.add_blank_page(width=300, height=100)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }),
            }),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 15 50 Td ({excerpt}) Tj ET".encode())
        page.replace_contents(stream)
    writer.write(pdf)
    (folder / "duplicate.pdf").write_bytes(pdf.read_bytes())
    entries = [{"title": "Copperhighpressure", "abstract": "Study of compressed copper",
                "DOI": "10.1234/copper", "issued": {"date-parts": [[2022, 10, 2]]}}]
    (folder / "zotero.json").write_text(json.dumps(entries), encoding="utf-8")
    (folder / "other-export.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    (folder / "structures.csv").write_text("title,formula,description,version\nCuprototype,Cu4,Copper FCC cell,1\n", encoding="utf-8")
    (folder / "note.txt").write_text("Cuperror signals an alignment error in the instrument.", encoding="utf-8")
    monkeypatch.setenv("MATERIALS_KNOWLEDGE_DIR", str(folder))

    with TestClient(create_app(tmp_path / "app", start_worker=False)) as client:
        def hits(query):
            return client.get("/api/knowledge/search", params={"q": query}).json()["hits"]

        result, = (item for item in hits("Cryofcc") if item.get("source_kind") == "pdf")
        assert result["page"] == 2 and "#page=2" in result["url"]
        pdf_asset = client.get(result["url"].split("#")[0])
        assert pdf_asset.headers["content-type"] == "application/pdf"
        assert pdf_asset.content == pdf.read_bytes()
        assert result["source_date"] and result["source_version"] in result["url"]
        assert "Cryofcc" in result["text"]
        run = client.post("/api/runs", json={"message": "Cryofcc"}).json()
        assert result["url"] in {item["url"] for item in run["result"]["evidence"]}
        entry, = (item for item in hits("Copperhighpressure") if item.get("doi"))
        assert (entry["url"], entry["source_date"]) == ("https://doi.org/10.1234/copper", "2022-10-02")
        assert hits("Cuprototype")[0]["source_kind"] == "dataset"
        assert hits("Cuperror")[0]["source_kind"] == "note"
        pdf.write_bytes(b"unrelated")
        assert client.get(result["url"].split("#")[0]).status_code == 404


def test_project_knowledge_rebuild_is_incremental_and_removal_survives_restart(tmp_path, monkeypatch):
    monkeypatch.delenv("MATERIALS_KNOWLEDGE_DIR", raising=False)
    first, second = tmp_path / "research-a", tmp_path / "research-b"
    for project, term in ((first, "cuprobe"), (second, "tungstenprobe")):
        sources = project / "knowledge"
        sources.mkdir(parents=True)
        (sources / "notes.txt").write_text(term + " reference data", encoding="utf-8")
    unchanged = first / "knowledge" / "methods.txt"
    unchanged.write_text("diffractioncalibration report", encoding="utf-8")
    with TestClient(create_app(first, start_worker=False)) as one, TestClient(create_app(second, start_worker=False)) as two:
        def imported(client, query):
            hits = client.get("/api/knowledge/search", params={"q": query}).json()["hits"]
            return [item for item in hits if item.get("source_kind") == "note" and query in item["text"].split()]

        initial = one.get("/api/knowledge/documents").json()
        assert initial["progress"]["parsed"] == 2
        initial_chunks = imported(one, "diffractioncalibration")
        assert imported(one, "cuprobe") and not imported(two, "cuprobe")
        assert imported(two, "tungstenprobe") and not imported(one, "tungstenprobe")
        (first / "knowledge" / "notes.txt").write_text("newcuprobe updated data", encoding="utf-8")
        rebuilt = one.post("/api/knowledge/rebuild").json()
        assert (rebuilt["progress"]["parsed"], rebuilt["progress"]["reused"]) == (1, 1)
        assert imported(one, "diffractioncalibration") == initial_chunks
        note = next(record for record in rebuilt["documents"] if record["name"] == "notes.txt")
        (first / "knowledge" / "broken.json").write_text("{}", encoding="utf-8")
        assert one.post("/api/knowledge/rebuild").status_code == 422
        assert one.get("/api/knowledge/documents").json()["progress"]["state"] == "failed"
        assert imported(one, "newcuprobe")
        (first / "knowledge" / "broken.json").unlink()
        assert one.delete("/api/knowledge/documents/" + note["id"]).status_code == 200
        assert (first / "knowledge" / note["name"]).is_file()
        assert not imported(one, "newcuprobe")
        run = one.post("/api/runs", json={"message": "newcuprobe"}).json()
        assert all("newcuprobe" not in item["text"] for item in run["result"]["evidence"])
    with TestClient(create_app(first, start_worker=False)) as one:
        restarted = one.get("/api/knowledge/documents").json()
        assert (restarted["progress"]["parsed"], restarted["progress"]["reused"]) == (0, 1)
        assert not imported(one, "newcuprobe")


def test_material_search_filters_reported_copper_properties_by_method_and_temperature(tmp_path, monkeypatch):
    monkeypatch.delenv("MATERIALS_KNOWLEDGE_DIR", raising=False)
    corpus = tmp_path / "knowledge"
    corpus.mkdir()
    (corpus / "lattice.csv").write_text(
        "title,formula,space_group,property,method,unit,temperature_k,condition,description,url\n"
        "Pure copper I,Cu,225,lattice_constant,experiment,Å,293,reported at 293 K,3.6147 Å,"
        "https://nvlpubs.nist.gov/nistpubs/Legacy/MONO/nistmonograph177.pdf#page=13\n"
        "Pure copper II,Cu,225,lattice_constant,experiment,Å,298.15,spectroscopically pure,3.61491 Å,"
        "https://doi.org/10.1107/S0567739469001549\n"
        "Relaxed copper,Cu,225,lattice_constant,emt,Å,,static cell optimization,3.5898 Å,\n",
        encoding="utf-8",
    )
    (corpus / "excerpt.txt").write_text(
        "化学式：Cu。铜的衍射实验给出晶格常数 3.6147 Å，温度 293 K，空间群 225。", encoding="utf-8",
    )
    (corpus / "formation.json").write_text(json.dumps([{
        "title": "Copper oxide formation energy", "type": "dataset", "formula": "Cu2O",
        "property": "formation_energy", "method": "dft", "value": "-1.260",
        "unit": "eV/atom", "reference_state": "Cu(s) and O2(g)",
    }]), encoding="utf-8")
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        base = {"q": "晶格常数", "element": "cu", "formula": "Cu", "space_group": 225,
                "property": "lattice_constant", "method": "experiment", "unit": "angstrom"}

        def search(**params):
            return client.get("/api/knowledge/search", params={**base, **params}).json()["hits"]

        experimental, = search(temperature_k=298.15, condition="SPECTROSCOPICALLY PURE")
        assert experimental["url"] == "https://doi.org/10.1107/S0567739469001549"
        assert "3.61491 Å" in experimental["text"]
        assert experimental["material_fields"]["elements"] == ["Cu"]
        assert experimental["material_fields"]["value"] == "3.61491"
        colder = search(temperature_k=293)
        assert {item["source_kind"] for item in colder} == {"dataset", "note"}
        modeled, = search(method="emt")
        assert "3.5898 Å" in modeled["text"] and modeled["material_fields"].get("temperature_k") is None
        assert search(method="emt", temperature_k=293) == []
        assert client.get("/api/knowledge/search", params={**base, "formula": "Foo22"}).status_code == 422
        cases = client.get("/api/knowledge/search", params=base).json()["comparisons"]
        assert any(case["status"] == "conditions_differ" and
                   {source["material_fields"]["temperature_k"] for source in case["sources"]} == {293, 298.15}
                   for case in cases)
        numeric = {"evidence_id": experimental["id"], "value": "0.361491", "unit": "nm"}
        for changes, expected in (
            ({}, "verified"), ({"value": "0.36149100"}, "unsupported_precision"),
            ({"unit": "eV"}, "unit_mismatch"), ({"value": "3.61491"}, "value_mismatch"),
            ({"reference_state": "unreported"}, "reference_required"),
        ):
            checked = client.post("/api/knowledge/verify", json={**numeric, **changes})
            assert checked.json()["status"] == expected
        run = client.post("/api/runs", json={"message": "铜的衍射实验给出晶格常数", "profile": "verified"}).json()
        sentences = run["result"]["cited_sentences"]
        assert sentences and all(sentence["citations"] for sentence in sentences)
        assert any("3.6147" in sentence["text"] for sentence in sentences)
        answer = client.post("/api/runs", json={
            "message": "铜在 298.15 K 的晶格常数是多少？", "profile": "verified",
        }).json()["result"]
        assert answer["citations"] == [experimental["id"]]
        assert "3.61491 Å" in answer["answer"] and "298.15 K" in answer["answer"]
        assert answer["evidence"][0]["url"] == experimental["url"]
        missing = client.post("/api/runs", json={
            "message": "铜在 650 K 的晶格常数是多少？", "profile": "verified",
        }).json()["result"]
        assert missing["abstained"] and missing["citations"] == [] and missing["evidence"] == []
        for temperatures, expected in (
            ("293 K 和 298.15 K", ("3.6147 Å", "3.61491 Å")),
            ("293 K 和 650 K", ("3.6147 Å", "650 K · 未找到对应资料")),
        ):
            comparison = client.post("/api/runs", json={
                "message": f"比较铜在 {temperatures} 的实验晶格常数", "profile": "verified",
            }).json()["result"]
            assert all(item in comparison["answer"] for item in expected)
            assert comparison["cited_sentences"][0]["citations"]
            if "650 K" not in temperatures:
                assert {hit["material_fields"]["temperature_k"] for hit in comparison["evidence"]} == {293, 298.15}
            else:
                assert comparison["cited_sentences"][-1]["citations"] == []
        formation = client.get("/api/knowledge/search", params={
            "q": "formation energy", "formula": "Cu2O", "property": "formation_energy",
        }).json()["hits"][0]
        claim = {"evidence_id": formation["id"], "value": "-1260", "unit": "meV/atom"}
        assert client.post("/api/knowledge/verify", json=claim).json()["status"] == "reference_required"
        for reference, expected in (("Cu(s) and O2(g)", "verified"), ("isolated atoms", "reference_mismatch")):
            assert client.post("/api/knowledge/verify", json={**claim, "reference_state": reference}).json()["status"] == expected


def test_read_only_mcp_tools_over_stdio(tmp_path):
    store = TaskStore(tmp_path / "tasks.sqlite")
    experiment_id = store.submit(
        "experiment", "Cu", "energy", "normal", "ase",
        structure={"cell": 4, "xyz": "1\nCu\nCu 0 0 0"},
    )
    store.finish(store.claim(), result={"structure_xyz": "final xyz", "initial_structure_xyz": "initial xyz"})
    task_id = store.submit("mcp", "iron", "energy", "normal")

    async def run():
        parameters = StdioServerParameters(
            command=sys.executable, args=["-m", "materials_agent.mcp_server"],
            env={**{key: value for key, value in os.environ.items() if key != "MATERIALS_API_URL"},
                 "MATERIALS_DATA_DIR": str(tmp_path)},
        )
        async with stdio_client(parameters) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == {"search_knowledge", "get_task_status", "list_experiments", "get_task_structure"}
            assert all(tool.annotations.readOnlyHint for tool in tools)
            knowledge = await client.call_tool("search_knowledge", {"query": "工具超时"})
            task = await client.call_tool("get_task_status", {"task_id": task_id})
            assert not knowledge.isError, knowledge.content
            assert not task.isError, task.content
            assert knowledge.structuredContent["hits"][0]["id"] == "guide-retry"
            assert task.structuredContent["task"]["status"] == "queued"
            experiments = await client.call_tool("list_experiments", {"limit": 1})
            assert experiments.structuredContent["experiments"][0]["id"] == experiment_id
            structure = await client.call_tool("get_task_structure", {"task_id": experiment_id, "stage": "initial"})
            assert structure.structuredContent["xyz"] == "initial xyz"

    asyncio.run(run())
