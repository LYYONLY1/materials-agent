"""Run the reproducible copper experiment through the real browser UI."""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .api import create_app
from .client import MaterialsClient
from .local_demo import COPPER, loopback_server
from .planner import OfflinePlanner


def run_browser(base, output: Path, channel: str | None):
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=channel, args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(accept_downloads=True)
        errors = []
        external = []
        failed_requests = []
        try:
            page.set_default_timeout(15_000)
            page.set_default_navigation_timeout(30_000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("requestfailed", lambda request: failed_requests.append({
                "method": request.method, "url": request.url, "failure": request.failure,
            }))

            def offline(route):
                if route.request.url.startswith(base + "/"):
                    route.continue_()
                else:
                    external.append(route.request.url)
                    route.abort()

            page.route("**/*", offline)

            def submit(calculation):
                page.locator("#calculation").select_option(calculation)
                page.locator("#approved").check()
                with page.expect_response(lambda response: (
                    urlsplit(response.url).path == "/api/experiments" and response.request.method == "POST"
                )) as issued:
                    page.locator("#submit").click()
                assert issued.value.ok, issued.value.text()
                task_id = issued.value.json()["task_id"]
                expect(page.locator("#status")).to_have_text("计算完成", timeout=25_000)
                assert parse_qs(urlsplit(page.url).query)["experiment"][0] == task_id
                response = page.request.get(base + "/api/tasks/" + task_id)
                assert response.ok, response.text()
                return response.json()

            def download(locator, filename):
                with page.expect_download() as event:
                    locator.click()
                event.value.save_as(output / filename)

            def import_structure(file, format):
                def matches(response):
                    return (response.url == base + "/api/structures/preview"
                            and response.request.post_data_json.get("format") == format)

                with page.expect_response(matches) as event:
                    page.locator("#file").set_input_files(file)
                assert event.value.ok, event.value.text()
                expect(page.locator("#structure-format")).to_have_value(format)
                expect(page.locator("#structure-info")).to_contain_text("Cu4")

            page.goto(base + "/", wait_until="domcontentloaded")
            expect(page.locator("#structure-info")).to_contain_text("Cu4")
            import_structure({
                "name": "copper.xyz", "mimeType": "text/plain", "buffer": COPPER.encode(),
            }, "xyz")
            optimize = submit("relaxation")
            assert optimize["result"]["converged"]
            download(page.locator("#download-out"), "optimized-copper.extxyz")
            page.locator("#report-downloads summary").click()
            download(page.locator("#reproduction-download"), "copper-reproduction.zip")
            page.locator("#report-downloads summary").click()
            page.get_by_text("导入复现包", exact=True).click()
            page.locator("#reproduction-file").set_input_files(output / "copper-reproduction.zip")
            expect(page.locator("#reproduction-status")).to_contain_text("摘要通过校验")
            rebuilt = json.loads(page.locator("#reproduction-input").input_value())
            assert rebuilt["structure"] == optimize["parameters"]["structure"]
            import_structure(output / "optimized-copper.extxyz", "extxyz")
            repeated = submit("energy")
            difference = abs(optimize["result"]["energy_ev"] - repeated["result"]["energy_ev"])
            assert difference < 1e-8, f"Energy difference: {difference} eV"
            page.locator("#reuse-cached").check()
            reused = submit("energy")
            assert reused["reproduction"]["cached_from"] == repeated["id"]
            expect(page.get_by_role("link", name="查看缓存来源")).to_be_visible()
            expect(page.locator("#task-trace")).to_have_attribute("href", "/api/tasks/" + reused["id"] + "/trace")
            trace = page.request.get(base + "/api/tasks/" + reused["id"] + "/trace").json()
            assert trace["metered"]["cache_hits"] == 1 and trace["metered"]["calculator_ms"] == 0
            assert trace["task"]["artifacts"] and trace["task"]["cached_from"] == repeated["id"]
            page.locator("#reuse-cached").uncheck()
            page.locator("#report-downloads summary").click()
            download(page.locator('[data-report-format="html"]'), "experiment.html")
            download(page.locator('[data-report-format="csv"]'), "experiment.csv")
            assert "summary.energy_ev" in (output / "experiment.html").read_text(encoding="utf-8")
            assert reused["id"] in (output / "experiment.csv").read_text(encoding="utf-8")

            page.goto(base + "/?experiment=" + optimize["id"])
            expect(page.locator("#overlay")).to_be_enabled()
            page.locator("#potential").select_option("morse")
            page.locator("#optimization-settings summary").click()
            page.locator("#fmax").fill("0.04")
            comparison = submit("relaxation")
            page.goto(base + "/?experiment=" + optimize["id"])
            expect(page.locator("#overlay")).to_be_enabled()
            page.locator("#overlay").click()
            expect(page.locator("#overlay")).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#overlay-legend")).to_be_visible()
            expect(page.locator("#viewer canvas").first).to_be_visible()
            page.evaluate("""() => {
                window.recordedForceArrows = [];
                const gl = window.$3Dmol.GLViewer.prototype;
                const add = gl.addArrow;
                gl.addArrow = function (arrow) {
                    window.recordedForceArrows.push(structuredClone(arrow));
                    return add.call(this, arrow);
                };
            }""")
            page.locator("#before").click()
            page.locator("#force-arrows").check()
            vectors = page.evaluate("window.recordedForceArrows")
            assert len(vectors) > 0
            initial_force = optimize["result"]["frames"][0]["forces_ev_per_angstrom"][0]
            assert all(abs(vectors[0]["end"][axis] - vectors[0]["start"][axis] - force * 5) < 1e-8
                       for axis, force in zip("xyz", initial_force))
            page.locator("#after").click()
            plot = page.locator("#plot")
            box = plot.bounding_box()
            assert box
            plot.click(position={"x": box["width"] * 73 / 680, "y": box["height"] * 0.13})
            expect(page.locator("#frame")).to_have_value("0")
            expect(page.locator("#download-frame")).to_have_attribute("href", "/api/tasks/" + optimize["id"] + "/structure?step=0")
            page.locator("#analysis-controls summary").click()
            page.locator("#analysis-task").fill(comparison["id"])
            page.locator("#analysis-compare button").click()
            expect(page.locator("#analysis-sources")).to_contain_text("ASE Morse")
            expect(page.locator("#analysis-sources")).to_contain_text("fmax 0.04 eV/Å")
            page.locator("#analysis-unit").select_option("nN")
            expect(page.locator("#plot-title")).to_contain_text("nN")
            page.locator("#analysis-quantity").select_option("energy")
            page.locator("#analysis-unit").select_option("meV/atom")
            expect(page.locator("#plot-title")).to_contain_text("meV/atom")
            download(page.locator("#analysis-download"), "experiment-comparison.csv")
            with (output / "experiment-comparison.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            assert {row["task_id"] for row in rows} == {optimize["id"], comparison["id"]}
            raw_force = next(row for row in rows if row["task_id"] == optimize["id"] and row["dataset"] == "atom_force")
            assert [float(raw_force[axis + "_ev_per_angstrom"]) for axis in ("fx", "fy", "fz")] == initial_force
            displayed = [[point["energy_ev"] / task["result"]["atom_count"] * 1000
                          for point in task["result"]["trajectory"]] for task in (optimize, comparison)]
            low, high = min(map(min, displayed)), max(map(max, displayed))
            y = 169 - (displayed[1][0] - low) / (high - low) * (169 - 16)
            box = plot.bounding_box()
            plot.click(position={"x": box["width"] * 73 / 680, "y": box["height"] * y / 200})
            expect(page.locator("#download-frame")).to_have_attribute(
                "href", "/api/tasks/" + comparison["id"] + "/structure?step=0",
            )

            page.goto(base + "/?experiment=" + reused["id"])
            page.locator("#continue-energy").click()
            draft = page.locator("#draft-source-card")
            expect(draft).to_contain_text("Cu")
            expect(draft).to_contain_text("个原子")
            expect(draft.locator("a")).to_have_attribute("href", "/?experiment=" + reused["id"])
            page.reload()
            expect(draft.locator("a")).to_have_attribute("href", "/?experiment=" + reused["id"])
            page.locator("#profile").select_option("standard")
            message = "用最终结构计算每原子能量"
            page.locator("#message").fill(message)
            page.locator("#submit").click()
            expect(page.locator("#field-approved")).to_be_visible()
            old_run = parse_qs(urlsplit(page.url).query)["run"][0]
            expect(page.locator("#run-trace")).to_have_attribute("href", "/api/runs/" + old_run + "/trace")
            page.reload()
            expect(page.locator("#fields .structure-card a")).to_have_attribute("href", "/?experiment=" + reused["id"])
            page.locator("#conversation-history summary").click()
            favorite = page.get_by_role("button", name="收藏 " + message, exact=True)
            favorite.click()
            expect(favorite).to_have_attribute("aria-pressed", "true")
            page.reload()
            page.locator("#conversation-history summary").click()
            page.locator("#history-favorites").check()
            expect(favorite).to_have_attribute("aria-pressed", "true")
            page.locator("#history-query").fill("每原子")
            page.get_by_role("button", name="搜索", exact=True).click()
            expect(page.locator("#conversation-runs li")).to_have_count(1)
            page.locator("#history-query").fill("不匹配")
            page.get_by_role("button", name="搜索", exact=True).click()
            expect(page.locator("#conversation-status")).to_have_text("没有符合条件的会话记录")
            page.locator("#conversation-history summary").click()
            page.locator("#revision-details summary").click()
            page.locator("#revision-potential").select_option("morse")
            with page.expect_response(lambda response: response.url.endswith("/" + old_run + "/revise")) as edited:
                page.locator("#revision-form button").click()
            assert edited.value.ok, edited.value.text()
            revision = edited.value.json()
            expect(page.locator("#field-approved")).to_be_visible()
            assert revision["revision_of"] == old_run and revision["pending_parameters"]["potential"]["id"] == "morse"
            obsolete = page.request.post(base + "/api/runs/" + old_run + "/resume", data={"approved": True})
            assert obsolete.status == 409
            page.locator("#field-approved").select_option("true")
            page.locator("#resume button").click()
            expect(page.locator("#status")).to_have_text("任务成功", timeout=25_000)
            expect(page.locator("#result")).to_contain_text("ASE Morse")
            page.locator("#route-feedback summary").click()
            page.locator("#feedback-action").select_option("continue_structure")
            page.locator("#feedback-correction").fill("保留原实验的铜结构")
            download(page.get_by_role("button", name="导出回放用例"), "routing-feedback.json")
            feedback = json.loads((output / "routing-feedback.json").read_text(encoding="utf-8"))
            assert feedback["recorded"]["revision_of"] == old_run
            assert feedback["recorded"]["plan"]["action"] == "continue_structure"
            assert feedback["request"]["source_task_id"] == reused["id"]
            assert feedback["recorded"]["router_sha256"] and feedback["recorded"]["tool_contract_sha256"]

            page.locator("#message").fill(f"用任务 {repeated['id']} 的结构做体积扫描")
            page.locator("#submit").click()
            expect(page.locator("#field-approved")).to_be_visible()
            page.locator("#field-approved").select_option("true")
            page.locator("#resume button").click()
            expect(page.locator("#status")).to_have_text("任务成功", timeout=25_000)
            scan_run = parse_qs(urlsplit(page.url).query)["run"][0]
            scan_task = page.request.get(base + "/api/runs/" + scan_run).json()["result"]["task_id"]

            page.locator("#message").fill("用上一批第二个算每原子能量，单位 meV/atom")
            page.locator("#submit").click()
            expect(page.locator("#fields")).to_contain_text("体积扫描第 2 个测点")
            expect(page.locator("#fields")).to_contain_text("meV/atom")
            page.locator("#field-approved").select_option("true")
            page.locator("#resume button").click()
            expect(page.locator("#status")).to_have_text("任务成功", timeout=25_000)
            expect(page.locator("#result")).to_contain_text("meV/atom")
            expect(page.locator("#result").get_by_role("link", name="来源实验", exact=False)).to_have_attribute(
                "href", "/?experiment=" + scan_task,
            )

            page.locator("#message").fill(f"先查几何优化资料，读取任务 {optimize['id']} 的初始结构，优化、复算能量、比较并导出报告")
            page.locator("#preview-research-plan").click()
            expect(page.locator("#research-plan-form")).to_be_visible()
            editor = page.locator("#research-plan-steps")
            steps = json.loads(editor.input_value())
            next(step for step in steps if step["id"] == "relax")["optimization"] = {"fmax": 0.02, "max_steps": 1}
            steps.append({"id": "optional-report", "kind": "report", "experiment": "energy"})
            editor.fill(json.dumps(steps))
            page.locator("#research-parallelism").fill("2")
            expect(page.locator("#research-plan-budget")).to_contain_text("计算 2 项")
            page.locator("#research-plan-form button").click()
            expect(page.locator("#research-plan-status")).to_have_text("等待处理", timeout=25_000)
            expect(page.locator("#research-plan-progress")).to_contain_text("残余力")
            plan_id = parse_qs(urlsplit(page.url).query)["plan"][0]
            plan_url = base + "/api/research-plans/" + plan_id
            observation = page.request.get(plan_url).json()["steps"]["relax"]["observation"]
            page.get_by_role("button", name="暂停计划", exact=True).click()
            expect(page.locator("#research-plan-status")).to_have_text("已暂停")
            page.get_by_role("button", name="跳过 optional-report", exact=True).click()
            expect(page.locator("#research-plan-progress")).to_contain_text("optional-report · 已跳过")
            page.get_by_role("button", name="恢复计划", exact=True).click()
            expect(page.locator("#research-plan-status")).to_have_text("等待处理")
            page.get_by_role("button", name="批准再优化", exact=False).click()
            expect(page.locator("#research-plan-status")).to_have_text("已完成", timeout=25_000)
            expect(page.get_by_role("link", name="查看原实验")).to_be_visible()
            relaxation = page.request.get(plan_url).json()["steps"]["relax"]
            continued = page.request.get(base + "/api/tasks/" + relaxation["task_id"]).json()
            final_force = continued["result"]["max_force_ev_per_angstrom"]
            assert final_force < observation["threshold_ev_per_angstrom"] < observation["residual_ev_per_angstrom"]
            download(page.get_by_role("link", name="下载研究报告"), "research-plan.md")
            assert "能量对照" in (output / "research-plan.md").read_text(encoding="utf-8")
            page.reload()
            expect(page.get_by_role("link", name="下载研究报告")).to_be_visible()
            page.locator("#research-additions summary").click()
            page.locator("#research-additions-steps").fill(json.dumps([
                {"id": "extra-scan", "kind": "calculate", "calculation": "eos", "source": "relax", "priority": 5},
                {"id": "initial-scan", "kind": "calculate", "calculation": "eos", "source": "source"},
            ]))
            expect(page.locator("#research-additions-approve")).to_be_disabled()
            page.locator("#research-additions-preview").click()
            expect(page.locator("#research-additions-budget")).to_contain_text("计算 5 项")
            expect(page.locator("#research-additions-budget")).to_contain_text("扫描 18 点")
            expect(page.locator("#research-additions-budget")).to_contain_text("2 个本地 CPU 槽")
            page.locator("#research-additions-approve").click()
            expect(page.locator("#research-plan-budget")).to_contain_text("计算 5/5 项", timeout=25_000)
            expect(page.locator("#research-plan-status")).to_have_text("已完成", timeout=25_000)
            finished_plan = page.request.get(plan_url).json()
            assert finished_plan["steps"]["relax"]["task_id"] == continued["id"]
            assert finished_plan["steps"]["extra-scan"]["status"] == "completed"
            assert finished_plan["steps"]["initial-scan"]["status"] == "completed"
            extra_scan_task = finished_plan["steps"]["extra-scan"]["task_id"]
            energy_task = finished_plan["steps"]["energy"]["task_id"]
            energy_value = page.request.get(base + "/api/tasks/" + energy_task).json()["result"]["energy_ev"]
            claim = {"experiment": "energy", "dataset": "summary", "field": "energy_ev",
                     "value": energy_value, "unit": "eV"}
            page.locator("#research-additions summary").click()
            page.locator("#research-additions-steps").fill(json.dumps([
                {"id": "checked-report", "kind": "report", "experiment": "energy", "claims": [claim]},
                {"id": "mismatch-report", "kind": "report", "experiment": "energy",
                 "claims": [{**claim, "value": energy_value + 1}]},
            ]))
            page.locator("#research-additions-preview").click()
            expect(page.locator("#research-additions-budget")).to_contain_text("计算 5 项")
            page.locator("#research-additions-approve").click()
            expect(page.locator("#research-plan-status")).to_have_text("失败", timeout=15_000)
            checked = page.locator("#research-plan-progress > li").filter(has_text="checked-report")
            expect(checked).to_contain_text("已核验 1 条结论与引用")
            download(checked.get_by_role("link", name="下载研究报告"), "verified-conclusions.md")
            rejected = page.locator("#research-plan-progress > li").filter(has_text="mismatch-report")
            expect(rejected).to_contain_text("summary[0].energy_ev")
            expect(rejected).to_contain_text(energy_task[:8])
            assert rejected.get_by_role("link", name="下载研究报告").count() == 0
            check_result = page.request.get(plan_url).json()["steps"]["mismatch-report"]["verification"]
            page.goto(base + "/?experiment=" + scan_task)
            expect(page.locator("#analysis-controls")).to_be_visible()
            page.locator("#analysis-controls summary").click()
            page.locator("#analysis-task").fill(extra_scan_task)
            page.locator("#analysis-compare button").click()
            expect(page.locator("#analysis-sources li")).to_have_count(2)
            page.locator("#analysis-unit").select_option("eV/atom")
            expect(page.locator("#plot-title")).to_contain_text("eV/atom")
            download(page.locator("#analysis-download"), "volume-comparison.csv")
            with (output / "volume-comparison.csv").open(encoding="utf-8", newline="") as file:
                volume_rows = list(csv.DictReader(file))
            assert {row["task_id"] for row in volume_rows} == {scan_task, extra_scan_task}
            assert len(volume_rows) == 18 and all(float(row["volume_angstrom3"]) > 0 for row in volume_rows)
            report = page.request.get(base + "/api/tasks/" + repeated["id"] + "/report.html")
            assert report.ok
            for field in ("energy_ev", "energy_ev_per_atom", "max_force_ev_per_angstrom"):
                assert f'{repeated["id"]} / summary[0].{field}' in report.text()
            assert f'/api/tasks/{repeated["id"]}/report.csv' in report.text()
            expanded = page.request.post(base + "/api/experiments", data={
                "xyz": COPPER, "cell": 3.61, "calculation": "eos", "approved": True, "potential": "morse",
                "transformations": [{"kind": "supercell", "repeats": [2, 2, 2]}],
            })
            assert expanded.ok, expanded.text()
            expanded_id = expanded.json()["task_id"]
            with MaterialsClient(base) as client:
                assert client.wait(expanded_id)["status"] == "succeeded"
            page.locator("#analysis-unit").select_option("eV")
            page.locator("#analysis-task").fill(expanded_id)
            page.locator("#analysis-compare button").click()
            expect(page.locator("#analysis-unit")).to_have_value("eV/atom")
            expect(page.locator("#plot-title")).to_contain_text("Å³/atom")
            expect(page.locator("#analysis-compatibility")).to_contain_text("原子数不同")
            expect(page.locator("#analysis-compatibility")).to_contain_text("绝对能量可能使用不同的零点")
            page.goto(base + "/agent")
            page.locator("#backend").select_option("ase")
            page.locator("#message").fill("铝的能量怎么算？")
            page.locator("#submit").click()
            expect(page.locator("#trace")).to_contain_text("资料查询")
            expect(page.locator("#field-approved")).to_have_count(0)
            page.locator("#message").fill("帮我算铝的能量")
            page.locator("#submit").click()
            expect(page.locator("#trace")).to_contain_text("确认参数后才会入队")
            page.locator("#field-approved").select_option("true")
            page.locator("#resume button").click()
            expect(page.locator("#trace a[href^='/api/tasks/']")).to_be_visible()
            assert not errors, errors
            assert not external, external
            return {"optimization_task": optimize["id"], "repeat_task": repeated["id"],
                    "energy_ev": repeated["result"]["energy_ev"], "difference_ev": difference,
                    "revision_verified": True, "volume_scan_task": scan_task, "research_plan": plan_id,
                    "reproduction": {"source_task": optimize["id"], "cache_source": repeated["id"], "cached_task": reused["id"]},
                    "comparison": {"tasks": [optimize["id"], comparison["id"]], "raw_points": len(rows),
                                   "volume_points": len(volume_rows)},
                    "research_budget": finished_plan["budget"],
                    "report_verification": check_result,
                    "relaxation_recovery": {
                        "original_task": continued["parameters"]["source_task_id"],
                        "continued_task": continued["id"],
                        "initial_residual_ev_per_angstrom": observation["residual_ev_per_angstrom"],
                        "final_residual_ev_per_angstrom": final_force,
                        "threshold_ev_per_angstrom": observation["threshold_ev_per_angstrom"],
                    }}
        except Exception:
            diagnostics = {
                "page_url": page.url,
                "failed_requests": failed_requests,
                "page_errors": errors,
                "external_requests": external,
            }
            try:
                page.screenshot(path=output / "failure.png", timeout=3_000)
            except PlaywrightError as error:
                diagnostics["screenshot_error"] = str(error)
            (output / "failure.json").write_text(
                json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
            raise
        finally:
            browser.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--browser-channel", choices=("chrome", "msedge"))
    args = cli.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        cli.error("Use an empty output directory")

    with loopback_server(create_app(output / "data", planner=OfflinePlanner())) as base:
        result = {"base_url": base, **run_browser(base, output, args.browser_channel)}
    summary = json.dumps(result, indent=2)
    (output / "verification.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
