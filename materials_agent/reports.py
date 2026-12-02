import csv
import json
import re
from html import escape
from io import StringIO
from math import isclose, isfinite
from urllib.parse import quote, urlsplit

UNITS = {
    "energy_ev": "eV", "initial_energy_ev": "eV", "energy_ev_per_atom": "eV/atom",
    "total_energy_ev": "eV", "kinetic_energy_ev": "eV", "fermi_ev": "eV",
    "max_force_ev_per_angstrom": "eV/Å", "optimizer_max_force_ev_per_angstrom": "eV/Å",
    "force_threshold_ev_per_angstrom": "eV/Å", "cell_angstrom": "Å",
    "lattice_angstrom": "Å", "volume_angstrom3": "Å³", "bulk_modulus_gpa": "GPa",
    "rmse_ev": "eV", "pressure_gpa": "GPa", "time_fs": "fs", "temperature_k": "K",
    "msd_angstrom2": "Å²", "distance_inverse_angstrom": "Å⁻¹", "radius_angstrom": "Å",
    "max_total_energy_drift_ev_per_atom": "eV/atom",
}
SUMMARY_CSV_FIELDS = {"energy_ev", "energy_ev_per_atom", "max_force_ev_per_angstrom"}


def points_for(result):
    for dataset, points in (
        ("summary", [result]), ("trajectory", result.get("trajectory", [])),
        ("volume_scan", (result.get("eos") or {}).get("points", [])),
        ("eos_fit", [(result.get("eos") or {}).get("fit") or {}]),
        ("lag_msd", result.get("lag_msd") or []), ("k_points", result.get("k_points", [])),
    ):
        for index, point in enumerate(points):
            yield dataset, point.get("step", index), point
    rdf = result.get("rdf") or {}
    for index, (radius, density) in enumerate(zip(rdf.get("radius_angstrom", []), rdf.get("g", []))):
        yield "rdf", index, {"radius_angstrom": radius, "g": density}


def numeric_rows(result):
    for dataset, index, point in points_for(result):
        for field, value in point.items():
            if field in UNITS or field in {"volume_scale", "g", "atom_count", "step", "steps", "resumed_from_step", "error", "simulated_score"}:
                if value is not None:
                    yield dataset, index, field, value, UNITS.get(field, "")
    properties = result.get("property") or {}
    if result.get("energy_reading"):
        reading = result["energy_reading"]
        yield "summary", 0, "requested_energy", reading["value"], reading["unit"]
    if properties:
        yield "property", 0, "max_difference", properties["max_difference"], properties["unit"]
    for name in ("coarse", "fine"):
        for index, value in enumerate(properties.get(name, [])):
            if isinstance(value, list):
                for column, component in enumerate(value):
                    yield name, index, f"voigt_{column}", component, properties["unit"]
            else:
                yield name, index, "mode_energy", value, properties["unit"]
    for band_set in result.get("bands", []):
        for index, levels in enumerate(band_set["energies_ev"]):
            for band, energy in enumerate(levels, 1):
                yield f"bands_spin_{band_set['spin'] + 1}", index, f"band_{band}", energy, "eV"


def report_csv(task):
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow(("task_id", "dataset", "point", "field", "value", "unit"))
    writer.writerows((task["id"], *row) for row in numeric_rows(task["result"] or {}))
    return stream.getvalue()


def verify_conclusions(claims, quotations, tasks, evidence):
    """Check report claims against the same coordinates and units used in CSV."""
    rows_by_experiment = {}
    for name, task in tasks.items():
        if task and task["status"] == "succeeded" and task.get("result"):
            rows_by_experiment[name] = {
                (dataset, point, field): (value, unit)
                for dataset, point, field, value, unit in numeric_rows(task["result"])
                if type(value) in (int, float) and isfinite(value)
            }
    issues, verified, excerpts = [], [], []
    for claim in claims:
        name = claim.experiment
        record = {"experiment": name, "task_id": (tasks.get(name) or {}).get("id"), "dataset": claim.dataset,
                  "point": claim.point, "field": claim.field, "claimed_value": claim.value, "claimed_unit": claim.unit}
        found = rows_by_experiment.get(name, {}).get((claim.dataset, claim.point, claim.field))
        if found is None:
            issues.append({**record, "code": "missing_result"})
            continue
        value, unit = found
        result = {**record, "expected_value": value, "expected_unit": unit}
        if claim.unit != unit:
            issues.append({**result, "code": "unit_mismatch"})
        elif not isclose(claim.value, value, abs_tol=1e-9, rel_tol=1e-8):
            issues.append({**result, "code": "value_mismatch"})
        else:
            verified.append(result)

    excerpts_by_id = {item["id"]: item["text"] for item in evidence}
    for quotation in quotations:
        excerpt = excerpts_by_id.get(quotation.evidence_id)
        if excerpt is None:
            issues.append({"code": "unknown_evidence", "evidence_id": quotation.evidence_id})
        elif quotation.excerpt not in excerpt:
            issues.append({"code": "excerpt_mismatch", "evidence_id": quotation.evidence_id})
        else:
            excerpts.append(quotation.model_dump())
    for name, task in tasks.items():
        if not rows_by_experiment.get(name) and not any(issue.get("experiment") == name for issue in issues):
            issues.append({"code": "missing_result", "experiment": name, "task_id": (task or {}).get("id")})
    return {"status": "failed" if issues else "verified", "issues": issues,
            "numeric_claims": verified, "quotations": excerpts}


def verified_conclusions_markdown(verification, base):
    claims, quotations = verification["numeric_claims"], verification["quotations"]
    if not claims and not quotations:
        return ""
    lines = ["", "## 已核验的结论", ""]
    for claim in claims:
        csv_link = f"{base.rstrip('/')}/api/tasks/{claim['task_id']}/report.csv"
        locator = f"{claim['dataset']}[{claim['point']}].{claim['field']}"
        lines.append(f"- [{locator}](<{csv_link}>) · {claim['expected_value']:.10g} {claim['expected_unit']}".rstrip())
    for quotation in quotations:
        source = markdown_text(quotation["evidence_id"])
        excerpt = markdown_text(quotation["excerpt"])
        lines.append(f"- 证据 {source}")
        lines.extend("> " + segment for segment in excerpt.splitlines())
    return "\n".join(lines) + "\n"


def markdown_text(value):
    return escape(str(value), quote=False).replace("[", "\\[").replace("]", "\\]").replace("`", "\\`")


def citations(evidence):
    for row in evidence:
        title = str(row["title"]).replace("\n", " ")
        url = row.get("url")
        try:
            public = url and urlsplit(url).scheme in {"http", "https"} and urlsplit(url).netloc
        except ValueError:
            public = False
        local_pdf = url and re.fullmatch(r"/api/knowledge/pdfs/[a-f0-9]{64}#page=[1-9][0-9]*", url)
        location = str(row["page"]) if row.get("page") is not None else None
        yield title, quote(url, safe=":/?&=+%#@;,$!~*'-._") if public or local_pdf else None, location


def report_bibtex(evidence):
    def bib(text):
        return re.sub(r'[\\{}%&#_~^"]', "", text)

    entries = []
    for number, (title, url, page) in enumerate(citations(evidence), 1):
        fields = [f"  title = {{{bib(title)}}}"]
        if url:
            fields.append(f"  url = {{{url.replace('{', '%7B').replace('}', '%7D')}}}")
        if page:
            fields.append(f"  note = {{Page {bib(page)}}}")
        entries.append(f"@misc{{source{number},\n" + ",\n".join(fields) + "\n}")
    return "\n\n".join(entries) + "\n"


def report_parts(task, evidence, base):
    result = task["result"] or {}
    parameters = task["parameters"]
    structure = parameters.get("structure") or {}
    settings = {key: value for key, value in structure.items() if key not in {"xyz", "derived_xyz", "input"}}
    if "settings" in settings:
        settings["settings"] = {key: value for key, value in settings["settings"].items() if key != "xyz"}
    settings = {**{k: v for k, v in parameters.items() if k != "structure"}, **settings}
    for name in ("initial_geometry", "geometry", "optimization", "dynamics", "potential", "energy_reading"):
        if result.get(name):
            settings[name] = result[name]
    base = base.rstrip("/")
    job = f"{base}/api/tasks/{task['id']}"
    links = [("原始任务 JSON", job), ("数值 CSV", job + "/report.csv"), ("实验页面", f"{base}/?experiment={task['id']}")]
    for stage, field in (("initial", "initial_structure_xyz"), ("final", "structure_xyz")):
        if result.get(field):
            links.append((f"{stage} 结构", f"{job}/structure?stage={stage}"))
    if re.fullmatch(r"[a-f0-9]{32}", parameters.get("source_task_id", "")):
        links.append(("来源实验", f"{base}/?experiment={parameters['source_task_id']}"))
    notebook = task.get("notebook") or {}
    for reference in notebook.get("links", []):
        relations = [label for kind, label in (("child", "派生实验"), ("comparison", "对照实验"))
                     if kind in reference["relations"]]
        if relations:
            links.append((" / ".join(relations) + " " + reference["material"],
                          f"{base}/?experiment={reference['task_id']}"))
    method = result.get("method") or parameters.get("backend", "unknown")
    version = result.get("ase_version") or result.get("qe_version")
    method = f"{method} · 版本 {version}" if version else method
    summary = {key: value for key, value in result.items()
               if key in UNITS or key in {"atom_count", "steps", "resumed_from_step", "simulated_score"}}
    summary["eos"] = {"fit": (result.get("eos") or {}).get("fit")}
    summary["energy_reading"] = result.get("energy_reading")
    if result.get("property"):
        summary["property"] = {key: result["property"][key] for key in ("max_difference", "unit")}
    claims = [(dataset, point, field, f"{value:.10g} {unit}".strip())
              for dataset, point, field, value, unit in numeric_rows(summary)]
    limits = []
    if parameters.get("backend") == "mock":
        limits.append("模拟评分用于验证调度，分数无物理单位。")
    elif parameters.get("backend") == "ase" and result.get("potential", {}).get("id", "emt") == "emt":
        limits.append("ASE/EMT 是经验势，结果依赖输入结构和参数。")
    elif result.get("potential", {}).get("id") == "morse":
        limits.append("Morse 使用纯铜配对势及 ASE 平滑截断参数。")
    if result.get("converged") is False or result.get("electronic_converged") is False:
        limits.append("本次迭代未收敛。")
    if task.get("error"):
        limits.append(task["error"])
    return method, settings, links, claims, limits, list(citations(evidence))


def notebook_text(task):
    notebook = task.get("notebook") or {}
    return [(label, value) for label, value in (("标签", "、".join(notebook.get("tags", []))),
            ("实验备注", notebook.get("notes")), ("研究结论", notebook.get("conclusion"))) if value]


def report_markdown(task, evidence, base):
    method, parameters, links, claims, limits, sources = report_parts(task, evidence, base)
    plain = markdown_text

    lines = [f"# {plain(task['parameters']['material'])} 实验报告", "", f"方法 · {plain(method)}",
             f"状态 · {plain(task['status'])}", "", "## 数据来源", ""]
    lines += [f"- [{plain(label)}](<{url}>)" for label, url in links]
    if claims:
        csv_url = f"{base.rstrip('/')}/api/tasks/{task['id']}/report.csv"
        lines += ["", "## 结果", ""]
        for dataset, point, field, value in claims:
            row = f"- `{dataset}.{field}` · {value}"
            if dataset == "summary" and field in SUMMARY_CSV_FIELDS:
                row += f" · [{task['id']} / {dataset}[{point}].{field}](<{csv_url}>)"
            lines.append(row)
    lines += ["", "## 参数", "", "````json", json.dumps(parameters, ensure_ascii=False, indent=2), "````"]
    if limits:
        lines += ["", "## 适用范围", ""] + [f"- {plain(text)}" for text in limits]
    for label, value in notebook_text(task):
        lines += ["", f"## {label}", "", *("> " + plain(line) for line in value.splitlines())]
    if sources:
        lines += ["", "## 参考资料", ""]
        lines += [f"- " + (f"[{plain(title)}](<{url}>)" if url else plain(title)) + (f" · 第 {plain(page)} 页" if page else "")
                  for title, url, page in sources]
    return "\n".join(lines) + "\n"


def report_html(task, evidence, base):
    method, parameters, links, claims, limits, sources = report_parts(task, evidence, base)
    def list_html(items):
        return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"

    title = escape(str(task["parameters"]["material"])) + " 实验报告"
    sections = [
        f"<h1>{title}</h1><p>{escape(method)} · {escape(task['status'])}</p>",
        "<h2>数据来源</h2>" + list_html(f'<a href="{escape(url)}">{escape(label)}</a>' for label, url in links),
        "<h2>参数</h2><pre>" + escape(json.dumps(parameters, ensure_ascii=False, indent=2)) + "</pre>",
    ]
    if claims:
        csv_url = escape(f"{base.rstrip('/')}/api/tasks/{task['id']}/report.csv")
        rows = []
        for dataset, point, field, value in claims:
            row = f"<code>{escape(dataset)}.{escape(field)}</code> · {escape(value)}"
            if dataset == "summary" and field in SUMMARY_CSV_FIELDS:
                locator = escape(f"{task['id']} / {dataset}[{point}].{field}")
                row += f' · <a href="{csv_url}">{locator}</a>'
            rows.append(row)
        sections.insert(2, "<h2>结果</h2>" + list_html(rows))
    chart = report_energy_chart(task, base)
    if chart:
        sections.insert(3, chart)
    if limits:
        sections.append("<h2>适用范围</h2>" + list_html(escape(text) for text in limits))
    for label, value in notebook_text(task):
        sections.append(f"<h2>{label}</h2><p>{escape(value).replace(chr(10), '<br>')}</p>")
    if sources:
        sections.append("<h2>参考资料</h2>" + list_html(
            (f'<a href="{escape(url)}">{escape(name)}</a>' if url else escape(name))
            + (f" · 第 {escape(page)} 页" if page else "") for name, url, page in sources
        ))
    return ("<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            f"<title>{title}</title><style>body{{font:16px/1.65 system-ui;max-width:860px;margin:32px auto;padding:0 18px}}"
            "pre{background:#f3f5f6;padding:16px;overflow:auto}h2{margin-top:26px}</style><main>"
            + "".join(sections) + "</main></html>")


def report_energy_chart(task, base):
    result = task["result"] or {}
    scan = result.get("eos")
    if scan:
        dataset, x_key, y_key = "volume_scan", "volume_angstrom3", "energy_ev"
        x_label = "晶胞体积（Å³）"
        rows = scan["points"]
    else:
        dataset = "trajectory"
        x_key, y_key = ("time_fs", "total_energy_ev") if result.get("dynamics") else ("step", "energy_ev")
        x_label = "时间（fs）" if x_key == "time_fs" else "步数"
        rows = result.get("trajectory", [])
    values = [(row[x_key], row.get(y_key)) for row in rows]
    valid = [(x, y) for x, y in values if y is not None]
    if len(valid) < 2:
        return ""
    xmin, xmax = min(x for x, _ in valid), max(x for x, _ in valid)
    ymin, ymax = min(y for _, y in valid), max(y for _, y in valid)
    if xmin == xmax:
        return ""
    points = []
    markers = []
    previous = False
    for x, y in values:
        if y is not None:
            cx = 100 + 460 * (x - xmin) / (xmax - xmin)
            cy = 176 - 150 * (y - ymin) / (ymax - ymin or 1)
            points.append(f"{'L' if previous else 'M'}{cx:.2f} {cy:.2f}")
            if scan:
                markers.append(f"<circle cx='{cx:.2f}' cy='{cy:.2f}' r='3' fill='#235a99'/>")
        previous = y is not None
    csv_url = escape(f"{base.rstrip('/')}/api/tasks/{task['id']}/report.csv")
    title = "总能量（eV）" if y_key == "total_energy_ev" else "势能（eV）"
    axis = (f"<text x='100' y='212'>{xmin:.5g}</text><text x='560' y='212' text-anchor='end'>{xmax:.5g}</text>"
            f"<text x='95' y='176' text-anchor='end'>{ymin:.5g}</text>"
            f"<text x='95' y='29' text-anchor='end'>{ymax:.5g}</text>")
    caption = f'<a href="{csv_url}">原始 CSV</a> · <code>{dataset}</code> · <code>{x_key}</code>、<code>{y_key}</code>'
    return (f"<figure><svg viewBox='0 0 590 245' role='img' aria-label='{title} · {x_label}'>"
            f"<text x='100' y='18'>{title}</text><path d='M100 25 V176 H560' fill='none' stroke='#72808c'/>"
            f"{axis}<text x='330' y='236' text-anchor='middle'>{x_label}</text>"
            f"<path d='{' '.join(points)}' fill='none' stroke='#235a99' stroke-width='2'/>{''.join(markers)}</svg>"
            f"<figcaption>{caption}</figcaption></figure>")
