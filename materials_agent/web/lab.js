const $ = id => document.getElementById(id);
const conversationId = sessionStorage.getItem("materials-conversation") || crypto.randomUUID().replaceAll("-", "");
sessionStorage.setItem("materials-conversation", conversationId);
const samples = {
  cu: ["Cu", 3.61],
  al: ["Al", 4.05],
  ni: ["Ni", 3.52],
};
const states = { queued: "等待计算", running: "计算中", succeeded: "计算完成", failed: "计算失败", cancelled: "已取消" };
const names = { energy: "单点能量", relaxation: "几何优化", eos: "体积扫描", md: "分子动力学",
  elastic: "弹性张量", vibrations: "谐振模式", "qe-scf": "QE 自洽场" };
const events = { queued: "进入队列", started: "工作进程开始计算", retry_scheduled: "已安排重试", succeeded: "结果已保存", failed: "任务失败", cancelled: "计算已取消" };
const failures = {invalid_input: "参数或运行配置无效", temporary: "暂时故障", timeout: "计算超时",
  non_convergence: "计算未收敛", backend_unavailable: "计算后端不可用", execution: "执行失败"};
const date = new Intl.DateTimeFormat("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
let viewer;
let previewVersion = 0;
let previewTimer;
let taskVersion = 0;
let taskId;
let analysisTask;
const analysisComparisons = new Map();
const analysisColors = ["#d68041", "#3f9b74", "#b776cd"];
let result;
let initial;
let cell;
let initialGeometry;
let inputGeometry;
let transformations = [];
const transformFields = {
  supercell: [["repeats", "沿 a、b、c 的倍数", "2, 2, 2"]],
  strain: [["percent", "沿 a、b、c 的应变（%）", "0, 0, 0"]],
  substitute: [["index", "原子索引（从 0 开始）", "0"], ["element", "替换元素", "Ni"]],
  vacancy: [["index", "原子索引（从 0 开始）", "0"]],
  surface: [["miller", "Miller 指数", "1, 1, 1"], ["layers", "层数", "3"], ["vacuum", "单侧真空厚度（Å）", "8"]],
  adsorbate: [["element", "吸附原子元素", "Cu"], ["fraction", "a、b 方向分数坐标", "0.25, 0.25"], ["height", "距最上层高度（Å）", "2"]],
};

function renderTransformFields() {
  $("transform-fields").replaceChildren(...transformFields[$("transform-kind").value].map(([name, label, value]) => {
    const field = document.createElement("div");
    const caption = document.createElement("label");
    const input = document.createElement("input");
    input.id = "transform-" + name;
    caption.htmlFor = input.id;
    caption.textContent = label;
    input.value = value;
    field.append(caption, input);
    return field;
  }));
}

function renderTransformChain() {
  const names = new Map(Array.from($("transform-kind").options, option => [option.value, option.text]));
  $("transform-chain").replaceChildren(...transformations.map(operation => {
    const item = document.createElement("li");
    const fields = transformFields[operation.kind];
    item.textContent = names.get(operation.kind) + " · " +
      fields.map(([name, label]) => label + " " + operation[name]).join(" · ");
    return item;
  }));
  $("undo-transform").hidden = !transformations.length;
  $("add-transform").disabled = transformations.length >= 8;
}
let stage = "initial";
let selectedFrame = null;
let stream;
let submission;

async function api(path, body, key, method = body ? "POST" : "GET") {
  const headers = body ? { "Content-Type": "application/json" } : {};
  if (key) headers["Idempotency-Key"] = key;
  const response = await fetch(path, { method, headers, body: body && JSON.stringify(body) });
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "请检查结构与计算参数");
  return data;
}

function fillSample() {
  const sample = samples[$("preset").value];
  if (!sample) {
    $("xyz").focus();
    return;
  }
  const [symbol, length] = sample;
  inputGeometry = undefined;
  transformations = [];
  $("occupancy").value = "reject";
  renderTransformChain();
  $("structure-format").value = "xyz";
  const half = length / 2;
  $("cell").value = length;
  $("xyz").value = [
    "4", symbol + " FCC",
    symbol + " 0.12 0.04 0.06",
    [symbol, 0, half, half].join(" "),
    [symbol, half, 0, half].join(" "),
    [symbol, half, half, 0].join(" "),
  ].join("\n");
  schedulePreview();
}

function describeGeometry(material, count, geometry, length) {
  const lengths = geometry?.lattice.map(vector => Math.hypot(...vector)) ?? [length, length, length];
  const axes = geometry?.pbc.map((enabled, index) => enabled ? ["a", "b", "c"][index] : null).filter(Boolean);
  return material + " · " + count + " 个原子 · " + lengths.map(value => Number(value.toFixed(5))).join(" × ") +
    " Å" + (axes && axes.length !== 3 ? " · " + (axes.join("/") || "无") + " 周期" : "");
}

function drawingUnavailable() {
  $("viewer").textContent = "当前浏览器无法启用 WebGL。计算和结构下载仍可用。";
  $("viewer-note").textContent = "可查看原子坐标并切换计算步。";
  $("reset").disabled = true;
}

function drawStructure(reset = false) {
  $("before").setAttribute("aria-pressed", String(stage === "initial"));
  $("after").setAttribute("aria-pressed", String(stage === "final"));
  $("overlay").setAttribute("aria-pressed", String(stage === "overlay"));
  $("overlay-legend").hidden = stage !== "overlay";
  $("after").disabled = !result?.structure_xyz;
  $("overlay").disabled = !result?.structure_xyz || !initial;
  const finished = stage === "final" || stage === "overlay";
  const length = stage === "frame" ? (result?.frames?.[selectedFrame]?.cell_angstrom ?? cell)
    : finished ? (result?.cell_angstrom ?? cell) : cell;
  const geometry = stage === "frame" ? (result?.frames?.[selectedFrame]?.geometry ?? initialGeometry)
    : finished ? (result?.geometry ?? initialGeometry) : initialGeometry;
  if (result) {
    $("structure-info").textContent = describeGeometry(result.material, result.atom_count, geometry, length);
  }
  const xyz = stage === "frame" ? result?.frames?.[selectedFrame]?.xyz : finished ? result?.structure_xyz : initial;
  $("structure-coordinates").hidden = !xyz;
  $("coordinates").textContent = xyz ? xyz.trimEnd().split(/\r?\n/).slice(2).join("\n") : "";
  if (!viewer) return;
  viewer.removeAllModels();
  viewer.removeAllShapes();
  if (xyz) {
    if (stage === "overlay") {
      const original = viewer.addModel(initial, "xyz");
      original.setStyle({}, {sphere: {scale: .46, color: "#7caddc", opacity: .45}});
      if (JSON.stringify(initialGeometry?.lattice) !== JSON.stringify(geometry?.lattice)) {
        drawLattice(initialGeometry?.lattice, cell, "#7caddc");
      }
    }
    const model = viewer.addModel(xyz, "xyz");
    const sphere = stage === "overlay" ? {scale: .24, color: "#f7ba6b"} : {scale: .39};
    model.setStyle({}, {sphere, stick: {radius: .13}});
    drawLattice(geometry?.lattice, length, stage === "overlay" ? "#f7ba6b" : "#7caddc");
    if ($("force-arrows").checked) {
      const index = selectedFrame ?? (finished ? (result?.frames?.length ?? 1) - 1 : 0);
      const forces = result?.frames?.[index]?.forces_ev_per_angstrom;
      if (forces) drawForceArrows(model.selectedAtoms({}), forces);
    }
    if (reset) viewer.zoomTo();
  }
  viewer.render();
  $("reset").disabled = !xyz;
}

function drawLattice(lattice, length, color) {
  const vectors = lattice ?? [[length, 0, 0], [0, length, 0], [0, 0, length]];
  const corner = mask => {
    const [x, y, z] = [0, 1, 2].map(coord => vectors.reduce(
      (sum, vector, axis) => sum + (mask & (1 << axis) ? vector[coord] : 0), 0,
    ));
    return {x, y, z};
  };
  for (let mask = 0; mask < 8; mask++) {
    for (const axis of [1, 2, 4]) {
      if (!(mask & axis)) viewer.addLine({start: corner(mask), end: corner(mask | axis), color, dashed: true});
    }
  }
}

function drawForceArrows(atoms, forces) {
  const scale = Number($("force-scale").value);
  for (const [index, atom] of atoms.entries()) {
    const force = forces[index];
    if (!force || Math.hypot(...force) < 1e-7) continue;
    const {x, y, z} = atom;
    viewer.addArrow({start: {x, y, z}, end: {x: x + force[0] * scale, y: y + force[1] * scale,
      z: z + force[2] * scale}, color: "#e9fa8e", radius: .035});
  }
}

function values() {
  const format = $("structure-format").value;
  return {xyz: $("xyz").value, cell: format === "xyz" && $("cell").value ? Number($("cell").value) : null,
    format, occupancy: format === "cif" ? $("occupancy").value : "reject", ...inputGeometry, transformations};
}

function showDiagnostics(diagnostics) {
  const notes = [];
  if (diagnostics?.min_distance_angstrom != null) {
    notes.push("最短原子间距 " + diagnostics.min_distance_angstrom.toFixed(3) + " Å");
  }
  if (diagnostics?.occupancy_approximation_sites) {
    notes.push(diagnostics.occupancy_approximation_sites + " 个 CIF 位点按最高占位元素填满");
  }
  $("structure-diagnostics").textContent = notes.join(" · ");
}

function showStructureInputFields() {
  const format = $("structure-format").value;
  $("cell-field").hidden = format !== "xyz" || Boolean(inputGeometry?.lattice);
  $("cell").disabled = $("cell-field").hidden;
  $("occupancy-field").hidden = format !== "cif";
}

function schedulePreview() {
  showStructureInputFields();
  showDiagnostics(null);
  clearTimeout(previewTimer);
  const version = ++previewVersion;
  if (taskId) {
    ++taskVersion;
    stream?.close();
    taskId = undefined;
    replaceTaskInUrl();
    showTask();
    loadHistory();
  }
  $("approved").checked = false;
  $("form-error").textContent = "";
  previewTimer = setTimeout(async () => {
    try {
      const data = values();
      const prepared = await api("/api/structures/preview", data);
      if (version !== previewVersion) return;
      initial = prepared.xyz;
      cell = prepared.cell;
      initialGeometry = {lattice: prepared.lattice, pbc: prepared.pbc};
      if (!transformations.length) $("cell").value = cell;
      $("structure-info").textContent = describeGeometry(prepared.formula, prepared.atom_count, initialGeometry, cell);
      showDiagnostics(prepared.diagnostics);
      drawStructure(true);
    } catch (error) {
      if (version !== previewVersion) return;
      initial = undefined;
      $("structure-info").textContent = error.message;
      drawStructure();
    }
  }, 180);
}

function replaceTaskInUrl() {
  const url = new URL(location.href);
  if (taskId) url.searchParams.set("experiment", taskId);
  else url.searchParams.delete("experiment");
  history.replaceState(null, "", url);
}

async function loadHistory() {
  try {
    const data = await api("/api/experiments");
    $("energy-tasks").replaceChildren(...data.experiments
      .filter(item => item.status === "succeeded" && ["energy", "relaxation"].includes(item.calculation))
      .map(item => new Option(item.material + " · " + names[item.calculation], item.id)));
    $("analysis-tasks").replaceChildren(...data.experiments
      .filter(item => item.status === "succeeded" && ["relaxation", "eos"].includes(item.calculation))
      .map(item => new Option(item.material + " · " + names[item.calculation], item.id)));
    $("history-empty").hidden = data.experiments.length > 0;
    $("history-empty").textContent = "已提交的结构实验会保存在这里。";
    $("history").replaceChildren(...data.experiments.map(item => {
      const row = document.createElement("li");
      const link = document.createElement("a");
      link.href = "/?experiment=" + item.id;
      if (item.id === taskId) link.setAttribute("aria-current", "true");
      const label = document.createElement("span");
      label.textContent = item.material + " · " + names[item.calculation] + " · " + states[item.status];
      const time = document.createElement("time");
      const timestamp = new Date(item.created_at * 1000);
      time.dateTime = timestamp.toISOString();
      time.textContent = date.format(timestamp);
      link.append(label, time);
      row.append(link);
      link.addEventListener("click", event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        openTask(item.id);
      });
      return row;
    }));
  } catch {
    $("history-empty").hidden = false;
    $("history-empty").textContent = "读取历史失败，请重试。";
  }
}

const energyRoles = {
  combined: "吸附后结构", slab: "洁净表面", adsorbate: "孤立吸附物",
  defect: "单空位结构", pristine: "完整超胞", reference: "移除元素的体相",
  references: "各元素的体相参考（每行 元素=任务 ID）", equivalent_faces: "确认两侧为等价表面",
};
const energyFields = {
  adsorption: ["combined", "slab", "adsorbate"],
  vacancy: ["defect", "pristine", "reference"],
  surface: ["slab", "references", "equivalent_faces"],
};

function renderEnergyFields() {
  $("relative-result").replaceChildren();
  $("relative-fields").replaceChildren(...energyFields[$("relative-kind").value].map(name => {
    const field = document.createElement("div");
    const label = document.createElement("label");
    const input = document.createElement(name === "references" ? "textarea" : "input");
    input.id = "energy-" + name;
    input.name = name;
    input.required = true;
    label.htmlFor = input.id;
    label.textContent = energyRoles[name];
    if (name === "equivalent_faces") input.type = "checkbox";
    else if (name === "references") {
      input.rows = 3;
      input.maxLength = 1600;
    } else {
      input.type = "text";
      input.setAttribute("list", "energy-tasks");
    }
    field.append(label, input);
    return field;
  }));
}

function energyTaskId(value) {
  const input = value.trim();
  const id = /^[a-f0-9]{32}$/.test(input) ? input : new URL(input, location.href).searchParams.get("experiment");
  if (!/^[a-f0-9]{32}$/.test(id ?? "")) throw new Error("请输入有效任务 ID 或实验链接。");
  return id;
}

$("relative-kind").onchange = renderEnergyFields;
$("relative-form").onsubmit = async event => {
  event.preventDefault();
  const panel = $("relative-result");
  const kind = $("relative-kind").value;
  const fields = new FormData(event.currentTarget);
  const request = {kind};
  const submit = event.currentTarget.querySelector('button[type="submit"]');
  submit.disabled = true;
  try {
    for (const [name, value] of fields) {
      if (name === "references") {
        const pairs = value.trim().split(/\r?\n/).map(row => {
          const [element, reference] = row.trim().split(/=(.*)/s);
          if (!reference) throw new Error("体相参考使用“元素=任务 ID”，每行一个。");
          return [element.trim(), energyTaskId(reference)];
        });
        if (new Set(pairs.map(([element]) => element)).size !== pairs.length) throw new Error("每种元素只填一个参考。");
        request.references = Object.fromEntries(pairs);
      } else {
        request[name] = name === "equivalent_faces" ? true : energyTaskId(value);
      }
    }
    const reading = await api("/api/analysis/relative-energy", request);
    if ($("relative-kind").value !== kind) return;
    const summary = document.createElement("p");
    summary.textContent = reading.value.toPrecision(8) + " " + reading.unit + " · " + reading.formula;
    const list = document.createElement("ul");
    for (const reference of reading.references) {
      const item = document.createElement("li");
      const link = document.createElement("a");
      const element = reference.role.startsWith("reference_") ? reference.role.slice(10) : null;
      link.href = "/?experiment=" + reference.task_id;
      link.textContent = (element ? element + " 体相参考" : energyRoles[reference.role]) +
        " · " + reference.energy_ev.toPrecision(9) + " eV" + (reference.converged === false ? " · 优化未收敛" : "");
      item.append(link);
      list.append(item);
    }
    const context = document.createElement("p");
    const potentials = Object.entries(reading.chemical_potentials_ev_per_atom ?? {})
      .map(([element, value]) => element + " 化学势 " + value.toPrecision(8) + " eV/原子");
    context.textContent = [reading.potential + " · ASE " + reading.ase_version,
      ...potentials, reading.face_area_angstrom2 ? "单侧面积 " + reading.face_area_angstrom2.toPrecision(8) + " Å²" : null]
      .filter(Boolean).join(" · ");
    panel.replaceChildren(summary, context, list);
  } catch (error) {
    if ($("relative-kind").value === kind) panel.textContent = error.message;
  } finally {
    submit.disabled = false;
  }
};
renderEnergyFields();

function metric(label, value) {
  const block = document.createElement("div");
  const term = document.createElement("dt");
  const reading = document.createElement("dd");
  term.textContent = label;
  reading.textContent = value;
  block.append(term, reading);
  return block;
}

function drawVolumePlot(scan) {
  if (analysisTask) drawAnalysisPlot();
  else drawXYPlot(scan.points.map(point => [point.volume_angstrom3, point.energy_ev]),
    "能量–体积扫描 · 晶胞总能量（eV）", "Å³", true);
}

function drawXYPlot(samples, title, unit, markers = false, options = {}) {
  const chart = $("plot");
  const series = [{samples, id: options.id, threshold: options.threshold}, ...(options.others ?? [])];
  const valid = ([position, value]) => Number.isFinite(position) && Number.isFinite(value);
  const points = series.flatMap(line => line.samples.filter(valid));
  $("plot-box").hidden = !points.length || (!options.pick && points.length < 2);
  chart.onclick = null;
  chart.style.cursor = options.pick ? "crosshair" : "";
  if ($("plot-box").hidden) return;
  $("plot-title").textContent = title;
  const {width, height} = chart;
  const context = chart.getContext("2d");
  const style = getComputedStyle(chart);
  const left = 73, right = width - 20, top = 16, bottom = height - 31;
  const positions = series.flatMap(line => line.samples.map(point => point[0]));
  const start = Math.min(...positions), end = Math.max(...positions);
  const values = points.map(([, value]) => value).concat(series.map(line => line.threshold).filter(Number.isFinite));
  if (options.fromZero) values.push(0);
  const low = Math.min(...values), high = Math.max(...values);
  const x = value => start === end ? (left + right) / 2 : left + (value - start) / (end - start) * (right - left);
  const y = energy => bottom - (energy - low) / (high - low || 1) * (bottom - top);
  context.clearRect(0, 0, width, height);
  context.font = "15px sans-serif";
  context.fillStyle = style.getPropertyValue("--muted").trim();
  context.strokeStyle = style.getPropertyValue("--border").trim();
  for (const energy of new Set([low, (low + high) / 2, high])) {
    context.beginPath();
    context.moveTo(left, y(energy));
    context.lineTo(right, y(energy));
    context.stroke();
    context.fillText(energy.toPrecision(4), 4, y(energy) + 5);
  }
  context.fillText(start.toFixed(2) + " " + unit, left, height - 7);
  context.textAlign = "right";
  context.fillText(end.toFixed(2) + " " + unit, right, height - 7);
  context.textAlign = "left";
  const targets = [];
  for (const line of series) {
    context.strokeStyle = context.fillStyle = line.color ?? style.getPropertyValue("--accent").trim();
    if (Number.isFinite(line.threshold)) {
      context.setLineDash([6, 5]);
      context.beginPath();
      context.moveTo(left, y(line.threshold));
      context.lineTo(right, y(line.threshold));
      context.stroke();
      context.setLineDash([]);
    }
    context.beginPath();
    let previousValid = false;
    for (const point of line.samples) {
      if (valid(point)) {
        const coords = [x(point[0]), y(point[1])];
        if (previousValid) context.lineTo(...coords);
        else context.moveTo(...coords);
      }
      previousValid = valid(point);
    }
    context.stroke();
    for (const [position, value, frame] of line.samples.filter(valid)) {
      const px = x(position), py = y(value);
      const selected = line.id === options.id && frame === options.frame;
      if (markers || selected) {
        context.beginPath();
        context.arc(px, py, selected ? 5 : 3, 0, Math.PI * 2);
        context.fill();
      }
      if (frame != null) targets.push({px, py, frame, id: line.id});
    }
  }
  if (options.pick && targets.length) {
    chart.onclick = event => {
      const box = chart.getBoundingClientRect();
      const px = (event.clientX - box.left) * width / box.width, py = (event.clientY - box.top) * height / box.height;
      if (px < left - 8 || px > right + 8 || py > bottom + 10) return;
      const distance = item => Math.hypot((item.px - px) * 2, item.py - py);
      const nearest = targets.reduce((a, b) => distance(a) <= distance(b) ? a : b);
      options.pick(nearest);
    };
  }
  chart.setAttribute("aria-label", title + " · " + points.length + " 个采样点" + (options.pick ? " · 点选结构帧" : ""));
}

function analysisSources() {
  return [analysisTask, ...Array.from(analysisComparisons.values()).filter(
    task => task.id !== analysisTask.id && task.result.calculation === result.calculation,
  )];
}

function analysisQuantity() {
  return result?.eos ? "energy" : $("analysis-quantity").value;
}

function analysisValue(raw, task, unit) {
  if (!Number.isFinite(raw)) return null;
  if (unit === "meV/atom") return raw / task.result.atom_count * 1000;
  if (unit === "eV/atom") return raw / task.result.atom_count;
  if (unit === "nN") return raw * 1.602176634;
  return raw;
}

function syncAnalysisOptions() {
  const unit = $("analysis-unit");
  const current = unit.value;
  const units = analysisQuantity() === "force" ? ["eV/Å", "nN"] : ["eV", "eV/atom", "meV/atom"];
  unit.replaceChildren(...units.map(value => new Option(value)));
  unit.value = units.includes(current) ? current : units[0];
  $("analysis-quantity-field").hidden = Boolean(result.eos);
}

function analysisConditions(task) {
  const reading = task.result;
  const description = [reading.material, reading.method, "ASE " + reading.ase_version, reading.atom_count + " 原子"];
  const reference = reading.reference_state ?? task.parameters?.reference_state;
  if (reference) description.push("参考态 " + reference);
  if (reading.optimization) {
    const options = reading.optimization;
    const fixed = options.fixed_atoms ?? [];
    description.push("fmax " + options.fmax + " eV/Å", options.max_steps + " 步上限",
      options.relax_cell ? "晶胞弛豫" : "固定晶胞", fixed.length ? "固定索引 " + fixed.join(", ") : "原子均可移动");
  } else {
    description.push(reading.eos.points.length + " 测点",
      "初始边长 " + (reading.initial_cell_angstrom ?? reading.cell_angstrom).toFixed(5) + " Å");
  }
  return description.join(" · ");
}

function renderAnalysisSources() {
  const color = getComputedStyle($("plot")).getPropertyValue("--accent").trim();
  $("analysis-sources").replaceChildren(...analysisSources().map((task, index) => {
    const row = document.createElement("li");
    row.style.setProperty("--series-color", index ? analysisColors[index - 1] : color);
    const link = document.createElement("a");
    link.href = "/?experiment=" + task.id;
    link.textContent = task.id.slice(0, 8);
    row.append(link, " · " + analysisConditions(task));
    if (index) {
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "quiet";
      remove.textContent = "移除 " + task.id.slice(0, 8);
      remove.onclick = () => {
        analysisComparisons.delete(task.id);
        renderAnalysisSources();
        drawAnalysisPlot();
      };
      row.append(" ", remove);
    }
    return row;
  }));
}

function drawAnalysisPlot() {
  const unit = $("analysis-unit").value, quantity = analysisQuantity();
  const force = quantity === "force", scan = Boolean(result.eos);
  const perAtomVolume = scan && unit.endsWith("/atom");
  const volumeUnit = perAtomVolume ? "Å³/atom" : "Å³";
  const sources = analysisSources();
  const notes = [];
  if (new Set(sources.map(task => task.result.atom_count)).size > 1) {
    notes.push(force ? "原子数不同，最大受力对应不同大小的结构。"
      : "原子数不同。跨体系比较时请查看每原子能量。");
  }
  if (new Set(sources.map(task => [
    task.result.method, task.result.potential?.id, task.result.potential?.model_sha256,
  ].join("|"))).size > 1) {
    notes.push("势函数或方法不同，绝对能量可能使用不同的零点。");
  }
  if (new Set(sources.map(task => task.result.reference_state ?? task.parameters?.reference_state ?? null)).size > 1) {
    notes.push("参考态不同或记录缺失，比较前请核对各实验的参考态。");
  }
  const compatibility = $("analysis-compatibility");
  compatibility.textContent = notes.length ? "当前单位 " + unit + "。" + notes.join("") : "";
  compatibility.hidden = !notes.length;
  const generalized = force && sources.every(task => task.result.optimization?.relax_cell);
  const field = generalized ? "optimizer_max_force_ev_per_angstrom" : force ? "max_force_ev_per_angstrom" : "energy_ev";
  const lines = sources.map((task, index) => {
    const matchThreshold = force && Boolean(task.result.optimization?.relax_cell) === generalized;
    const points = scan ? task.result.eos.points : task.result.trajectory;
    return {
      id: task.id, color: index ? analysisColors[index - 1] : undefined,
      threshold: matchThreshold ? analysisValue(task.result.force_threshold_ev_per_angstrom, task, unit) : null,
      samples: points.map((point, frame) => [
        scan ? point.volume_angstrom3 / (perAtomVolume ? task.result.atom_count : 1) : point.step,
        analysisValue(point[field], task, unit), scan ? null : frame,
      ]),
    };
  });
  const [current, ...others] = lines;
  const title = scan ? "能量–体积扫描 · 体积 " + volumeUnit : generalized ? "优化曲线 · 最大广义力"
    : force ? "优化曲线 · 最大原子受力" : "优化曲线 · 势能";
  drawXYPlot(current.samples, title + "（" + unit + "）", scan ? volumeUnit : "步", true, {
    id: current.id, others, threshold: current.threshold, fromZero: force,
    frame: Number($("frame").value), pick: scan ? undefined : ({id, frame}) => {
      if (id === taskId) selectFrame(frame);
      else {
        analysisComparisons.delete(id);
        analysisComparisons.set(analysisTask.id, analysisTask);
        openTask(id, frame);
      }
    },
  });
}

function drawDynamicsPlot() {
  const field = $("dynamics-chart").value;
  $("diffusion-form").hidden = field !== "lag_msd" || (result.lag_msd?.length ?? 0) < 10;
  if (field === "rdf" && result.rdf) {
    drawXYPlot(result.rdf.radius_angstrom.map((radius, index) => [radius, result.rdf.g[index]]),
      "径向分布函数 g(r) · " + result.rdf.sampled_frames + " 帧", "Å");
  } else if (field === "lag_msd" && result.lag_msd?.length) {
    drawXYPlot(result.lag_msd.map(point => [point.time_fs, point.msd_angstrom2]), "多时间原点均方位移（Å²）", "fs");
  } else {
    const titles = {temperature_k: "温度（K）", total_energy_ev: "总能量（eV）", msd_angstrom2: "去除质心漂移的均方位移（Å²）"};
    drawXYPlot(result.trajectory.map((point, frame) => [point.time_fs, point[field], frame]), titles[field], "fs", false, {
      frame: Number($("frame").value), pick: ({frame}) => selectFrame(frame),
    });
  }
}

function renderVolumeScan(scan) {
  const fit = scan.fit;
  const count = scan.points.filter(point => point.energy_ev !== null).length;
  const reasons = {
    insufficient_points: "有效测点不足，无法拟合。",
    minimum_outside_scan: "测点范围内未找到可拟合的极小值，可调整输入晶胞边长后重试。",
    fit_failed: "拟合未得到有效参数。",
  };
  $("result-message").textContent = (result.potential?.method ?? "ASE EMT") + " · " + count + "/" + scan.points.length + " 个有效测点 · " +
    (fit ? scan.model + " 拟合 · 残差 RMSE " + fit.rmse_ev.toExponential(2) + " eV" : reasons[scan.reason]);
  const metrics = [];
  if (fit) metrics.push(
    metric("平衡晶格常数", fit.lattice_angstrom.toFixed(4) + " Å"),
    metric("平衡体积", fit.volume_angstrom3.toFixed(3) + " Å³"),
    metric("体模量", fit.bulk_modulus_gpa.toFixed(2) + " GPa"),
  );
  if (scan.best_sample) metrics.push(metric("最低采样能量", scan.best_sample.energy_ev.toFixed(4) + " eV"));
  $("metrics").replaceChildren(...metrics);
  drawVolumePlot(scan);
}

function renderProperty(reading, type) {
  const elastic = type === "elastic";
  const amplitudeUnit = elastic ? "" : " Å";
  $("result-message").textContent = result.method + " · " + names[type] + " · 扰动幅度 " + reading.amplitude + " 与 " +
    reading.amplitude / 2 + amplitudeUnit + (elastic ? " · Voigt 顺序 " + reading.voigt.join(", ") : " · 负值表示虚频");
  $("metrics").replaceChildren(metric("两幅度最大差值", reading.max_difference.toPrecision(4) + " " + reading.unit));
  if (elastic) {
    $("plot-box").hidden = true;
    $("metrics").append(metric("Voigt 体模量", reading.bulk_modulus_voigt_gpa.toFixed(3) + " GPa"),
      metric("张量最大不对称量", reading.max_asymmetry_gpa.toPrecision(4) + " GPa"));
  } else {
    $("metrics").append(metric("虚频模式（绝对值超过 0.1 meV）", reading.imaginary_modes));
    drawXYPlot(reading.fine.map((value, index) => [index + 1, value]), "有限位移谐振模式（meV）", "号", true);
  }
}

function showTask(task) {
  const state = task?.status;
  const isEspresso = task?.parameters.backend === "espresso";
  $("notebook").hidden = !task;
  $("status").dataset.state = state || "";
  $("status").textContent = states[state] || "等待提交";
  $("timeline").hidden = !task;
  if (task) $("task-trace").href = "/api/tasks/" + task.id + "/trace";
  $("cancel-task").hidden = state !== "queued" && state !== "running";
  $("edit-failed-task").hidden = state !== "failed" || !task.parameters.structure;
  const remote = task?.remote_execution;
  $("remote-execution").hidden = !remote;
  if (remote) {
    const remoteStates = {...states, reconnecting: "等待 SSH 重连"};
    $("remote-job").textContent = [remote.executor.toUpperCase(), remote.job_id, remote.workdir,
      remote.cancel_pending ? "等待远端接收取消" : remoteStates[remote.status],
      "日志 " + remote.log_cursor + " 字节"].filter(Boolean).join(" · ");
    $("remote-log").textContent = remote.log_tail;
  }
  const checkpoint = task?.recovery?.checkpoint_step;
  const limit = task?.parameters.structure?.optimization?.max_steps ?? 60;
  $("task-progress").textContent = state === "running" && Number.isInteger(checkpoint)
    ? "已保存第 " + checkpoint + " 步 · 步数上限 " + limit : "";
  $("report-downloads").hidden = !["succeeded", "failed", "cancelled"].includes(state);
  if (!$("report-downloads").hidden) {
    for (const link of $("report-downloads").querySelectorAll("a[data-report-format]")) {
      link.href = "/api/tasks/" + task.id + "/report." + link.dataset.reportFormat;
    }
  }
  $("reproduction-download").hidden = !task?.reproduction;
  if (task?.reproduction) $("reproduction-download").href = "/api/tasks/" + task.id + "/reproduction.zip";
  const cacheSource = task?.reproduction?.cached_from;
  $("cache-source").hidden = !cacheSource;
  if (cacheSource) $("cache-source").href = "/?experiment=" + cacheSource;
  $("report").hidden = !task?.result || isEspresso;
  $("qe-task-result").hidden = !isEspresso || !task?.result;
  const next = task?.result;
  const sameResult = result?.structure_xyz === next?.structure_xyz;
  result = next;
  if (!result?.structure_xyz || isEspresso) {
    $("overlay").disabled = true;
    $("overlay").setAttribute("aria-pressed", "false");
    $("overlay-legend").hidden = true;
  }
  analysisTask = task?.status === "succeeded" && ["relaxation", "eos"].includes(result?.calculation) ? task : null;
  if (analysisTask) {
    for (const [id, compared] of analysisComparisons) {
      if (id === task.id || compared.result.calculation !== result.calculation) analysisComparisons.delete(id);
    }
  }
  $("analysis-controls").hidden = !analysisTask;
  $("force-controls").hidden = !result?.frames?.some(frame => frame.forces_ev_per_angstrom?.length);
  $("dynamics-charts").hidden = !result?.dynamics;
  if (!result?.dynamics) $("diffusion-form").hidden = true;
  $("frame-controls").hidden = !result?.frames?.length;
  $("result-message").textContent = result?.eos || result?.property || result?.dynamics ? "" : state === "cancelled" ? "计算已取消。"
    : state === "failed" ? (task.error || "计算未完成")
    : state === "succeeded" ? (result.converged === null ? "单点能量计算 · " + result.method
      : (result.converged ? "已达到收敛阈值" : "达到迭代上限") + " · " + result.steps + " 步 · " + result.method)
    : state ? "任务已提交，进度会自动更新。" : "提交实验后，这里会显示势能、最大受力和优化曲线。";
  $("events").replaceChildren(...(task?.events || []).map(event => {
    const row = document.createElement("li");
    const reason = failures[event.details.category ?? event.details.outcome];
    row.textContent = [events[event.event] || event.event, reason, event.details.cached_from ? "缓存复用" : null]
      .filter(Boolean).join(" · ");
    return row;
  }));
  if (isEspresso) {
    $("after").disabled = true;
    if (result) {
      $("result-message").textContent = task.error ?? "Quantum ESPRESSO · SCF";
      renderEspressoOutput(result, $("qe-task-result"));
      const download = document.createElement("button");
      download.type = "button";
      download.className = "quiet";
      download.textContent = "下载原始 pw.out";
      download.onclick = () => downloadBlob(new Blob([result.output], {type: "text/plain"}), "pw.out");
      $("qe-task-result").append(download);
    }
    return;
  }
  if (!result) {
    stage = "initial";
    $("after").disabled = true;
    $("after").setAttribute("aria-pressed", "false");
    $("before").setAttribute("aria-pressed", "true");
    return;
  }
  if (result.resumed_from_step != null) {
    $("result-message").textContent += " · 从第 " + result.resumed_from_step + " 步续算";
  }
  initial = result.initial_structure_xyz;
  initialGeometry = result.initial_geometry;
  cell = result.initial_cell_angstrom || result.cell_angstrom || task.parameters.structure?.cell;
  if (!sameResult) {
    selectedFrame = null;
    stage = result.structure_xyz ? "final" : "initial";
  }
  if (result.frames?.length) {
    $("frame").max = result.frames.length - 1;
    $("frame").value = selectedFrame ?? (stage === "initial" ? 0 : result.frames.length - 1);
    showFrameReading();
  }
  if (analysisTask) {
    syncAnalysisOptions();
    renderAnalysisSources();
  }
  drawStructure(!sameResult);
  if (result.eos) renderVolumeScan(result.eos);
  else if (result.property) renderProperty(result.property, result.calculation);
  else if (result.dynamics) {
    const last = result.trajectory.at(-1);
    $("result-message").textContent = result.method + " · " + result.dynamics.ensemble.toUpperCase() + " · " + last.time_fs + " fs";
    $("metrics").replaceChildren(metric("末帧温度", last.temperature_k.toFixed(2) + " K"),
      metric("末帧总能量", last.total_energy_ev.toFixed(5) + " eV"));
    if (result.max_total_energy_drift_ev_per_atom !== null) {
      $("metrics").append(metric("最大总能量漂移", result.max_total_energy_drift_ev_per_atom.toExponential(2) + " eV/原子"));
    }
    $("dynamics-chart").querySelector('[value="rdf"]').disabled = !result.rdf;
    $("dynamics-chart").querySelector('[value="lag_msd"]').disabled = !result.lag_msd?.length;
    $("download-rdf").hidden = !result.rdf;
    if ($("dynamics-chart").value === "rdf" && !result.rdf) $("dynamics-chart").value = "temperature_k";
    if ($("dynamics-chart").value === "lag_msd" && !result.lag_msd?.length) $("dynamics-chart").value = "temperature_k";
    if (!sameResult) {
      $("diffusion-result").textContent = "";
      $("diffusion-start").value = result.lag_msd?.[0]?.time_fs ?? "";
      $("diffusion-end").value = result.lag_msd?.at(-1)?.time_fs ?? "";
    }
    drawDynamicsPlot();
  }
  else {
    const change = (before, after, unit) => before.toFixed(4) + " → " + after.toFixed(4) + " " + unit;
    $("metrics").replaceChildren(
      metric("势能", change(result.initial_energy_ev, result.energy_ev, "eV")),
      metric("每原子势能", (result.energy_ev_per_atom ?? result.energy_ev / result.atom_count).toFixed(4) + " eV/原子"),
      metric("最大原子受力", change(result.initial_max_force_ev_per_angstrom, result.max_force_ev_per_angstrom, "eV/Å")),
    );
    if (result.optimization?.relax_cell) {
      $("metrics").append(
        metric("晶胞边长", change(result.initial_cell_angstrom, result.cell_angstrom, "Å")),
        metric("静水压力", change(result.trajectory[0].pressure_gpa, result.trajectory.at(-1).pressure_gpa, "GPa")),
      );
    }
    if (result.energy_reading && result.energy_reading.unit !== "eV/atom") {
      $("metrics").append(metric("请求单位", result.energy_reading.value.toPrecision(8) + " " + result.energy_reading.unit));
    }
    if (analysisTask) drawAnalysisPlot();
    else $("plot-box").hidden = true;
  }
  $("download-in").href = "/api/tasks/" + task.id + "/structure?stage=initial";
  $("download-out").href = "/api/tasks/" + task.id + "/structure";
  $("download-out").textContent = result.eos ? "最低能量采样结构" : "最终结构";
  $("after").textContent = result.eos ? "最低能量采样结构" : "计算结果";
  $("download-out").hidden = $("continue-energy").hidden = !result.structure_xyz;
  $("pin-source").hidden = !result.structure_xyz;
  $("download-csv").textContent = result.eos ? "测点数据 CSV" : result.dynamics ? "轨迹数据 CSV"
    : result.property ? "两幅度结果 CSV" : "迭代数据 CSV";
  $("continue-energy").href = "/agent?source=" + task.id;
}

async function openTask(id, frame = null) {
  $("pin-status").textContent = "";
  ++previewVersion;
  clearTimeout(previewTimer);
  const version = ++taskVersion;
  stream?.close();
  taskId = id;
  replaceTaskInUrl();
  showTask();
  const connection = $("task-connection");
  const reload = $("reload-task");
  connection.textContent = "";
  reload.hidden = true;
  let loadedParameters = false;
  loadNotebook(id, version);

  async function snapshot() {
    const task = await api("/api/tasks/" + id);
    if (version !== taskVersion) return null;
    if (task.parameters.backend === "espresso") {
      showTask(task);
      return task;
    }
    const structure = task.parameters.structure || (task.result?.initial_structure_xyz && {
      xyz: task.result.initial_structure_xyz,
      cell: task.result.cell_angstrom,
    });
    if (!structure) throw new Error("这条任务没有可用的三维结构。");
    if (!loadedParameters) {
      $("preset").value = "custom";
      $("xyz").value = structure.xyz;
      $("cell").value = structure.cell;
      $("structure-format").value = structure.format ?? "xyz";
      $("occupancy").value = structure.occupancy ?? "reject";
      inputGeometry = structure.lattice ? {lattice: structure.lattice, pbc: structure.pbc} : undefined;
      transformations = structure.derivation?.operations ?? [];
      renderTransformChain();
      showStructureInputFields();
      showDiagnostics({occupancy_approximation_sites: structure.occupancy_approximation_sites});
      $("calculation").value = task.parameters.calculation;
      $("potential").value = structure.potential?.id ?? task.result?.potential?.id ?? "emt";
      const options = structure.optimization || {};
      $("optimizer").value = options.optimizer ?? "BFGS";
      $("max-steps").value = options.max_steps ?? 60;
      $("fmax").value = options.fmax ?? 0.03;
      $("fixed-atoms").value = (options.fixed_atoms ?? []).join(", ");
      $("relax-cell").checked = options.relax_cell ?? false;
      const dynamics = structure.dynamics || {};
      $("md-ensemble").value = dynamics.ensemble ?? "nve";
      $("md-temperature").value = dynamics.temperature_k ?? 300;
      $("md-timestep").value = dynamics.timestep_fs ?? 1;
      $("md-steps").value = dynamics.steps ?? 50;
      $("md-seed").value = dynamics.seed ?? 42;
      $("property-amplitude").value = structure.amplitude ?? (task.parameters.calculation === "elastic" ? 0.005 : 0.01);
      showCalculationSettings();
      $("approved").checked = false;
      stage = "initial";
      if (!task.result) {
        const prepared = await api("/api/structures/preview", values());
        if (version !== taskVersion) return null;
        initial = prepared.xyz;
        cell = prepared.cell;
        initialGeometry = {lattice: prepared.lattice, pbc: prepared.pbc};
        $("structure-info").textContent = describeGeometry(prepared.formula, prepared.atom_count, initialGeometry, cell);
        showDiagnostics(prepared.diagnostics);
        drawStructure(true);
      }
      loadedParameters = true;
    }
    showTask(task);
    if (frame != null && task.result?.frames?.[frame]) {
      selectFrame(frame);
      frame = null;
    }
    return task;
  }

  let timer;
  let polling = false;
  function schedulePoll(delay) {
    clearTimeout(timer);
    timer = setTimeout(poll, delay);
  }
  async function poll() {
    if (version !== taskVersion || polling) return;
    polling = true;
    try {
      const task = await snapshot();
      if (!task) return;
      connection.textContent = "";
      reload.hidden = true;
      if (task.status === "running" || task.status === "queued" || task.remote_execution?.cancel_pending) schedulePoll(1500);
      else {
        clearTimeout(timer);
        stream?.close();
        loadHistory();
      }
    } catch (error) {
      if (version !== taskVersion) return;
      connection.textContent = "暂时无法读取任务，正在重连。";
      reload.hidden = false;
      schedulePoll(2000);
    } finally {
      polling = false;
    }
  }

  try {
    const task = await snapshot();
    if (!task) return;
    loadHistory();
    if (task.remote_execution?.cancel_pending) schedulePoll(1500);
    if (task.status !== "running" && task.status !== "queued") return;
    const source = new EventSource("/api/tasks/" + id + "/events?after=" + (task.events.at(-1)?.id ?? 0));
    stream = source;
    schedulePoll(1500);
    source.addEventListener("task_event", () => {
      if (version === taskVersion) schedulePoll(0);
    });
    function finishStream() {
      source.close();
      if (version === taskVersion) schedulePoll(0);
    }
    source.addEventListener("done", finishStream);
    source.onerror = finishStream;
  } catch (error) {
    if (version !== taskVersion) return;
    connection.textContent = error.message;
    reload.hidden = false;
  }
}

function renderNotebook(entry) {
  $("notebook-tags").value = entry.tags.join(", ");
  $("notebook-notes").value = entry.notes;
  $("notebook-conclusion").value = entry.conclusion;
  $("notebook-comparisons").value = entry.comparisons.join("\n");
  const links = $("notebook-links");
  links.replaceChildren();
  const relations = {parent: "来源实验", child: "派生实验", comparison: "对照实验"};
  const list = document.createElement("ul");
  for (const reference of entry.links) {
    const item = document.createElement("li");
    const link = document.createElement("a");
    link.href = "/?experiment=" + reference.task_id;
    link.textContent = reference.relations.map(relation => relations[relation]).join(" / ") +
      " · " + reference.material + " · " + names[reference.calculation] + " · " + reference.task_id.slice(0, 8);
    item.append(link);
    list.append(item);
  }
  for (const evidence of entry.evidence) {
    const item = document.createElement("li");
    const pdf = /^\/api\/knowledge\/pdfs\/[a-f0-9]{64}#page=[1-9][0-9]*$/.test(evidence.url);
    const url = pdf ? new URL(evidence.url, location.origin)
      : URL.canParse(evidence.url ?? "") ? new URL(evidence.url) : null;
    const label = "资料 · " + evidence.title + (evidence.page ? " · 第 " + evidence.page + " 页" : "");
    if (url && ["https:", "http:"].includes(url.protocol)) {
      const link = document.createElement("a");
      link.href = url.href;
      link.textContent = label;
      item.append(link);
    } else item.textContent = label;
    list.append(item);
  }
  if (list.childNodes.length) links.append(list);
  if (entry.derivation?.operations.length) {
    const note = document.createElement("p");
    note.textContent = "按实验参数派生 · " + entry.derivation.operations.length + " 步结构变换";
    links.append(note);
  }
}

async function loadNotebook(id, version) {
  $("notebook-form").reset();
  $("notebook-links").replaceChildren();
  $("notebook-status").textContent = "";
  $("notebook-save").disabled = true;
  try {
    const entry = await api("/api/tasks/" + id + "/notebook");
    if (version !== taskVersion) return;
    renderNotebook(entry);
    $("notebook-save").disabled = false;
  } catch (error) {
    if (version === taskVersion) $("notebook-status").textContent = error.message;
  }
}

$("notebook-form").onsubmit = async event => {
  event.preventDefault();
  const version = taskVersion;
  $("notebook-save").disabled = true;
  try {
    const body = {
      tags: $("notebook-tags").value.split(/[,，]/).map(tag => tag.trim()).filter(Boolean),
      notes: $("notebook-notes").value, conclusion: $("notebook-conclusion").value,
      comparisons: $("notebook-comparisons").value.split(/\r?\n/).map(value => value.trim()).filter(Boolean).map(energyTaskId),
    };
    const entry = await api("/api/tasks/" + taskId + "/notebook", body, undefined, "PUT");
    if (version !== taskVersion) return;
    renderNotebook(entry);
    $("notebook-status").textContent = "笔记已保存。";
  } catch (error) {
    if (version === taskVersion) $("notebook-status").textContent = error.message;
  } finally {
    if (version === taskVersion) $("notebook-save").disabled = false;
  }
};

$("experiment").addEventListener("submit", async event => {
  event.preventDefault();
  const body = { ...values(), calculation: $("calculation").value, potential: $("potential").value,
    approved: $("approved").checked, reuse_cached: !$("reuse-cached").disabled && $("reuse-cached").checked };
  if (body.calculation === "relaxation") {
    const fixed = $("relax-cell").checked ? "" : $("fixed-atoms").value.trim();
    body.optimization = {
      optimizer: $("optimizer").value, max_steps: Number($("max-steps").value),
      fmax: Number($("fmax").value), fixed_atoms: fixed ? fixed.split(",").map(Number) : [],
      relax_cell: $("relax-cell").checked,
    };
  }
  if (body.calculation === "md") {
    body.dynamics = {
      ensemble: $("md-ensemble").value, temperature_k: Number($("md-temperature").value),
      timestep_fs: Number($("md-timestep").value), steps: Number($("md-steps").value), seed: Number($("md-seed").value),
    };
  }
  if (["elastic", "vibrations"].includes(body.calculation)) body.amplitude = Number($("property-amplitude").value);
  if ($("executor").value !== "local") {
    body.executor = $("executor").value;
    body.resources = {cpus: Number($("remote-cpus").value), memory_mib: Number($("remote-memory").value),
      minutes: Number($("remote-minutes").value)};
  }
  const fingerprint = JSON.stringify(body);
  if (submission?.fingerprint !== fingerprint) submission = { fingerprint, key: crypto.randomUUID() };
  $("submit").disabled = true;
  $("submit").textContent = "正在提交…";
  $("form-error").textContent = "";
  try {
    const data = await api("/api/experiments?conversation_id=" + conversationId, body, submission.key);
    submission = undefined;
    await openTask(data.task_id);
    if (taskId === data.task_id && document.activeElement === document.body) $("status").focus();
  } catch (error) {
    $("form-error").textContent = error.message;
  } finally {
    $("submit").disabled = false;
    $("submit").textContent = "提交实验";
  }
});

$("import").onclick = () => $("file").click();
$("reproduction-file").onchange = async event => {
  const picker = event.currentTarget;
  const file = picker.files[0];
  const input = $("reproduction-input");
  const status = $("reproduction-status");
  input.hidden = true;
  input.value = "";
  status.textContent = "";
  if (!file) return;
  status.textContent = "正在校验复现包…";
  try {
    const response = await fetch("/api/reproductions/preview", {
      method: "POST", headers: {"Content-Type": "application/zip"}, body: file,
    });
    const reading = await response.json();
    if (!response.ok) throw new Error(reading.detail || "无法读取复现包");
    if (picker.files[0] !== file) return;
    input.value = JSON.stringify(reading.input, null, 2);
    input.hidden = false;
    status.textContent = "摘要通过校验 · " + reading.model.id + " · " + reading.environment.numeric_precision;
    const differences = (reading.environment_checks ?? []).filter(check => check.status !== "match");
    if (!differences.length) status.append(" · 已检查的本地环境项一致");
    else {
      const list = document.createElement("ul");
      for (const check of differences) {
        const row = document.createElement("li");
        row.textContent = check.field + " · 原实验 " + (check.recorded ?? "未记录")
          + " · 当前服务 " + (check.current ?? "不可用");
        list.append(row);
      }
      status.append(list);
    }
  } catch (error) {
    if (picker.files[0] === file) status.textContent = error.message;
  }
};
$("file").onchange = async () => {
  const file = $("file").files[0];
  $("file").value = "";
  if (!file) return;
  if (file.size > 16000) {
    $("form-error").textContent = "结构文件最多 16,000 字节。";
    return;
  }
  const name = file.name.toLowerCase();
  $("structure-format").value = name.endsWith(".cif") ? "cif"
    : name === "poscar" || name === "contcar" || /\.(vasp|poscar)$/.test(name) ? "poscar"
    : name.endsWith(".extxyz") ? "extxyz" : "xyz";
  inputGeometry = undefined;
  transformations = [];
  $("occupancy").value = "reject";
  renderTransformChain();
  $("xyz").value = await file.text();
  $("preset").value = "custom";
  schedulePreview();
};
$("preset").onchange = fillSample;
$("xyz").oninput = () => { $("preset").value = "custom"; schedulePreview(); };
$("structure-format").onchange = () => {
  $("preset").value = "custom";
  inputGeometry = undefined;
  $("occupancy").value = "reject";
  schedulePreview();
};
$("occupancy").onchange = schedulePreview;
$("cell").oninput = () => { $("preset").value = "custom"; schedulePreview(); };
$("transform-kind").onchange = renderTransformFields;
$("transform-fields").onkeydown = event => {
  if (event.key === "Enter") { event.preventDefault(); $("add-transform").click(); }
};
$("add-transform").onclick = () => {
  const kind = $("transform-kind").value;
  const operation = {kind};
  for (const [name, label, example] of transformFields[kind]) {
    const raw = $("transform-" + name).value.trim();
    const parts = raw.split(",").map(part => part.trim());
    if (!raw || (name !== "element" && (parts.length !== example.split(",").length ||
        parts.some(part => !part || !Number.isFinite(Number(part)))))) {
      $("form-error").textContent = "请填写有效参数。 " + label;
      return;
    }
    operation[name] = name === "element" ? raw : example.includes(",") ? parts.map(Number) : Number(raw);
  }
  transformations = [...transformations, operation];
  renderTransformChain();
  schedulePreview();
};
$("undo-transform").onclick = () => {
  transformations = transformations.slice(0, -1);
  renderTransformChain();
  schedulePreview();
};
renderTransformFields();
function showCalculationSettings() {
  const calculation = $("calculation").value;
  $("reuse-cached").disabled = calculation === "md";
  $("scan-note").hidden = calculation !== "eos";
  const settings = $("optimization-settings");
  settings.hidden = calculation !== "relaxation";
  settings.querySelectorAll("input, select").forEach(input => { input.disabled = settings.hidden; });
  $("fixed-atoms").disabled = settings.hidden || $("relax-cell").checked;
  $("dynamics-settings").disabled = $("dynamics-settings").hidden = calculation !== "md";
  $("property-settings").hidden = $("property-amplitude").disabled = !["elastic", "vibrations"].includes(calculation);
  $("amplitude-label").textContent = calculation === "elastic" ? "应变幅度（无量纲）" : "原子位移幅度（Å）";
}
$("calculation").onchange = () => {
  $("approved").checked = false;
  $("property-amplitude").value = $("calculation").value === "elastic" ? 0.005 : 0.01;
  showCalculationSettings();
};
$("property-amplitude").oninput = () => { $("approved").checked = false; };
$("potential").onchange = () => { $("approved").checked = false; };
$("executor").onchange = () => {
  const remote = $("executor").value !== "local";
  $("executor-resources").hidden = !remote;
  $("executor-resources").querySelectorAll("input").forEach(input => { input.disabled = !remote; });
  $("reuse-cached").disabled = remote;
  if (remote) $("reuse-cached").checked = false;
  $("approved").checked = false;
};
$("optimization-settings").oninput = () => { $("approved").checked = false; };
$("dynamics-settings").oninput = () => { $("approved").checked = false; };
$("relax-cell").onchange = showCalculationSettings;
$("reset").onclick = () => drawStructure(true);
$("pin-source").onclick = async () => {
  const version = taskVersion;
  const button = $("pin-source");
  button.disabled = true;
  try {
    await api("/api/conversations/" + conversationId + "/source", {task_id: taskId}, undefined, "PUT");
    if (version === taskVersion) $("pin-status").textContent = "已固定。研究 Agent 可以用“当前结构”引用它。";
  } catch (error) {
    if (version === taskVersion) $("pin-status").textContent = error.message;
  } finally {
    button.disabled = false;
  }
};
$("cancel-task").onclick = async () => {
  const id = taskId;
  const version = taskVersion;
  $("cancel-task").disabled = true;
  try {
    await api("/api/tasks/" + id + "/cancel", {});
    if (version === taskVersion) {
      await openTask(id);
      if (taskId === id && document.activeElement === document.body) $("status").focus();
    }
  } catch (error) {
    if (version === taskVersion) $("result-message").textContent = error.message;
  } finally {
    $("cancel-task").disabled = false;
  }
};
$("reload-task").onclick = () => openTask(taskId);
$("edit-failed-task").onclick = () => $("xyz").focus();
function showFrameReading() {
  const step = Number($("frame").value);
  const point = result.trajectory[step];
  $("frame-reading").textContent = result.dynamics ? point.time_fs + " fs · " + point.temperature_k.toFixed(2) + " K"
    : "第 " + step + " 步 · " + point.energy_ev.toFixed(5) + " eV";
  if (result.optimization?.relax_cell) {
    $("frame-reading").textContent += " · " + result.frames[step].cell_angstrom.toFixed(4) + " Å";
  }
  $("download-frame").href = "/api/tasks/" + taskId + "/structure?step=" + step;
}
function selectFrame(index) {
  $("frame").value = index;
  selectedFrame = Number($("frame").value);
  stage = "frame";
  showFrameReading();
  drawStructure();
  if (analysisTask) drawAnalysisPlot();
  else if (result.dynamics) drawDynamicsPlot();
}
$("frame").oninput = () => selectFrame(Number($("frame").value));
$("before").onclick = () => {
  stage = "initial";
  selectedFrame = null;
  if (result?.frames?.length) { $("frame").value = 0; showFrameReading(); }
  drawStructure();
  if (analysisTask) drawAnalysisPlot();
};
function showFinal(showOverlay) {
  stage = showOverlay ? "overlay" : "final";
  selectedFrame = null;
  if (result?.frames?.length) { $("frame").value = result.frames.length - 1; showFrameReading(); }
  drawStructure();
  if (analysisTask) drawAnalysisPlot();
}
$("after").onclick = () => showFinal(false);
$("overlay").onclick = () => showFinal(stage !== "overlay");
$("force-arrows").onchange = () => drawStructure();
$("force-scale").oninput = () => {
  $("force-scale-reading").value = $("force-scale").value;
  drawStructure();
};
$("analysis-quantity").onchange = () => {
  syncAnalysisOptions();
  drawAnalysisPlot();
};
$("analysis-unit").onchange = drawAnalysisPlot;
$("analysis-compare").onsubmit = async event => {
  event.preventDefault();
  const error = $("analysis-error");
  error.textContent = "";
  const version = taskVersion;
  try {
    const id = energyTaskId($("analysis-task").value);
    if (id === taskId || analysisComparisons.has(id)) throw new Error("该实验已在图中。");
    if (analysisComparisons.size >= analysisColors.length) throw new Error("请先移除一个对照实验。");
    const comparison = await api("/api/tasks/" + id);
    if (version !== taskVersion) return;
    if (comparison.status !== "succeeded" || comparison.result?.calculation !== result?.calculation) {
      throw new Error("请选择已完成且计算类型相同的实验。");
    }
    if (analysisComparisons.size >= analysisColors.length) throw new Error("请先移除一个对照实验。");
    analysisComparisons.set(id, comparison);
    $("analysis-task").value = "";
    if (analysisQuantity() === "energy" && $("analysis-unit").value === "eV"
        && analysisSources().some(task => task.result.atom_count !== analysisTask.result.atom_count)) {
      $("analysis-unit").value = "eV/atom";
    }
    renderAnalysisSources();
    drawAnalysisPlot();
  } catch (failure) {
    if (version === taskVersion) error.textContent = failure.message;
  }
};
$("refresh").onclick = loadHistory;
$("dynamics-chart").onchange = drawDynamicsPlot;
$("diffusion-form").onsubmit = async event => {
  event.preventDefault();
  const version = taskVersion;
  const query = new URLSearchParams({start_fs: $("diffusion-start").value, end_fs: $("diffusion-end").value});
  try {
    const estimate = await api("/api/tasks/" + taskId + "/diffusion?" + query);
    if (version !== taskVersion) return;
    $("diffusion-result").textContent = (estimate.diffusion_m2_per_s === null
      ? "未找到稳定的正斜率，当前窗口无法估计扩散系数。"
      : "探索性估计 " + estimate.diffusion_m2_per_s.toExponential(4) + " m²/s。") +
      " R² " + estimate.r_squared.toFixed(4) + " · 使用 " + estimate.points + " 个滞后点";
  } catch (error) {
    if (version === taskVersion) $("diffusion-result").textContent = error.message;
  }
};
function downloadCsv(columns, rows, filename) {
  const escapeCell = value => {
    const text = String(value);
    return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
  };
  const csv = [columns.join(","), ...rows.map(row => row.map(escapeCell).join(","))].join("\n");
  downloadBlob(new Blob([csv], {type: "text/csv"}), filename);
}
function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function readElementSettings(source, parseValue) {
  const entries = source.trim().split(/\r?\n/).filter(Boolean).map(line => {
    const pair = line.split("=").map(value => value.trim());
    if (pair.length !== 2 || !/^[A-Z][a-z]?$/.test(pair[0]) || !pair[1]) {
      throw new Error("每行使用“元素=值”。");
    }
    return [pair[0], parseValue(pair[1])];
  });
  if (new Set(entries.map(([element]) => element)).size !== entries.length) throw new Error("每种元素只填一次。");
  return Object.fromEntries(entries);
}

let qeSubmission;
$("qe-input-form").onsubmit = async event => {
  event.preventDefault();
  const status = $("qe-input-status");
  const button = event.submitter;
  button.disabled = true;
  try {
    if (transformations.length) throw new Error("请先导出派生结构并重新导入，再生成该结构的 QE 输入。");
    const input = values();
    const soc = $("qe-soc").checked;
    const body = {
        xyz: input.xyz, format: input.format, cell: input.cell, lattice: input.lattice, pbc: input.pbc,
        occupancy: input.occupancy, pseudopotentials: readElementSettings($("qe-pseudo").value, String),
        k_grid: $("qe-grid").value.split(",").map(Number), ecutwfc_ry: Number($("qe-wave").value),
        ecutrho_ry: Number($("qe-rho").value), smearing_ry: Number($("qe-smearing").value) || null,
        spin: $("qe-spin").value, soc, fully_relativistic_pseudopotentials: soc,
        starting_magnetization: readElementSettings($("qe-magnetization").value, Number),
    };
    if (button.value === "submit") {
      if (!$("qe-approved").checked) throw new Error("请确认本机运行。");
      const fingerprint = JSON.stringify(body);
      if (qeSubmission?.fingerprint !== fingerprint) qeSubmission = {fingerprint, key: crypto.randomUUID()};
      const data = await api("/api/espresso/jobs", {...body, approved: true}, qeSubmission.key);
      qeSubmission = undefined;
      $("qe-approved").checked = false;
      status.textContent = "已进入实验队列。";
      await openTask(data.task_id);
      return;
    }
    const response = await fetch("/api/espresso/input", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(typeof error.detail === "string" ? error.detail : "请检查 QE 参数与结构。");
    }
    downloadBlob(await response.blob(), "pw.in");
    status.textContent = "已导出 SCF 输入。运行时需提供表中指定的 UPF 文件。";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
};

function renderEspressoOutput(reading, panel) {
  panel.replaceChildren();
  if (!reading.qe_version) return;
  const summary = document.createElement("p");
  const convergence = reading.electronic_converged === null ? "没有电子收敛标记"
    : reading.electronic_converged ? "电子迭代已收敛" : "电子迭代未收敛";
  summary.textContent = [reading.formula, convergence, reading.job_done ? "作业已结束" : "输出未见结束标记",
    reading.energy_ev == null ? null : "总能量 " + reading.energy_ev.toPrecision(9) + " eV",
    reading.fermi_ev == null ? null : "费米能 " + reading.fermi_ev.toPrecision(7) + " eV"].filter(Boolean).join(" · ");
  panel.append(summary);
  if (reading.bands.length) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "quiet";
    button.textContent = reading.band_run ? "下载能带路径 CSV" : "下载 k 点本征值 CSV";
    button.onclick = () => {
      const rows = reading.bands.flatMap(({spin, energies_ev}) =>
        energies_ev.flatMap((levels, index) => levels.map((energy, band) =>
          [spin + 1, index + 1, ...reading.k_points[index].crystal,
            reading.band_run ? reading.k_points[index].distance_inverse_angstrom : "", band + 1, energy])));
      downloadCsv(["spin", "k_index", "ka", "kb", "kc", "path_inverse_angstrom", "band", "energy_ev"], rows, "qe-bands.csv");
    };
    panel.append(button);
  }
}

$("qe-output-form").onsubmit = async event => {
  event.preventDefault();
  const panel = $("qe-output-result");
  const file = $("qe-output-file").files[0];
  try {
    if (!file || file.size > 1_000_000) throw new Error("请选择不超过 1 MB 的 pw.x 文本输出。");
    const reading = await api("/api/espresso/output", {output: await file.text()});
    renderEspressoOutput(reading, panel);
  } catch (error) {
    panel.textContent = error.message;
  }
};
$("download-csv").onclick = () => {
  if (result.property) {
    const reading = result.property;
    const elastic = result.calculation === "elastic";
    const rows = elastic ? reading.voigt.flatMap((stress, row) =>
      reading.voigt.map((strain, column) => [stress, strain, reading.coarse[row][column], reading.fine[row][column]]))
      : reading.fine.map((energy, index) => [index + 1, reading.coarse[index], energy]);
    const columns = elastic ? ["stress_component", "strain_component", "coarse_gpa", "fine_gpa"]
      : ["mode", "coarse_signed_mev", "fine_signed_mev"];
    downloadCsv(columns, rows, result.calculation + ".csv");
    return;
  }
  const columns = result.eos
    ? ["volume_scale", "volume_angstrom3", "lattice_angstrom", "energy_ev", "error"]
    : result.dynamics
    ? ["step", "time_fs", "energy_ev", "kinetic_energy_ev", "total_energy_ev", "temperature_k", "msd_angstrom2"]
    : ["step", "energy_ev", "max_force_ev_per_angstrom"];
  if (result.optimization?.relax_cell) columns.push("optimizer_max_force_ev_per_angstrom", "pressure_gpa");
  const rows = (result.eos?.points ?? result.trajectory).map(point => columns.map(key => point[key] ?? ""));
  downloadCsv(columns, rows, result.eos ? "volume-scan.csv" : result.dynamics ? "dynamics.csv" : "optimization.csv");
};
$("download-rdf").onclick = () => {
  const {radius_angstrom: radii, g} = result.rdf;
  downloadCsv(["radius_angstrom", "g"], radii.map((radius, index) => [radius, g[index]]), "radial-distribution.csv");
};
$("analysis-download").onclick = () => {
  if (!analysisTask) return;
  const rows = [];
  for (const task of analysisSources()) {
    const reading = task.result;
    (reading.eos?.points ?? reading.trajectory).forEach((point, index) => {
      rows.push([task.id, reading.method, reading.eos ? "volume_scan" : "trajectory", point.step ?? index, "",
        point.volume_scale ?? "", point.volume_angstrom3 ?? "", point.lattice_angstrom ?? "", point.energy_ev ?? "",
        point.max_force_ev_per_angstrom ?? "", point.optimizer_max_force_ev_per_angstrom ?? "", point.pressure_gpa ?? "",
        "", "", "", point.error ?? ""]);
      (reading.frames?.[index]?.forces_ev_per_angstrom ?? []).forEach((force, atom) => {
        rows.push([task.id, reading.method, "atom_force", point.step ?? index, atom, "", "", "", "", "", "", "", ...force, ""]);
      });
    });
  }
  downloadCsv(["task_id", "method", "dataset", "step_or_index", "atom_index", "volume_scale", "volume_angstrom3",
    "lattice_angstrom", "energy_ev", "max_force_ev_per_angstrom", "optimizer_max_force_ev_per_angstrom",
    "pressure_gpa", "fx_ev_per_angstrom", "fy_ev_per_angstrom", "fz_ev_per_angstrom", "error"],
    rows, "experiment-comparison.csv");
};
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  if (analysisTask) {
    renderAnalysisSources();
    drawAnalysisPlot();
  }
  else if (result?.dynamics) drawDynamicsPlot();
  else if (result?.property) renderProperty(result.property, result.calculation);
});

try {
  viewer = window.$3Dmol.createViewer($("viewer"), { backgroundColor: "#192944" });
  if (!viewer?.getRenderer().getContext()) {
    viewer = undefined;
    drawingUnavailable();
  }
} catch {
  viewer = undefined;
  drawingUnavailable();
}
const opened = new URLSearchParams(location.search).get("experiment");
api("/api/capabilities").then(capabilities => {
  const ase = capabilities.calculation_backends.ase;
  $("format").textContent = "支持单帧 XYZ、extxyz、CIF 和 POSCAR，最多 " + ase.max_atoms +
    " 个原子。支持 " + Object.keys(ase.elements).join("、") + "。";
  const executors = capabilities.executors ?? ["local"];
  $("executor-settings").hidden = executors.length === 1;
  for (const executor of executors.filter(value => value !== "local")) {
    $("executor").append(new Option(executor === "slurm" ? "Slurm" : "SSH", executor));
  }
}).catch(() => {});
if (opened && /^[a-f0-9]{32}$/.test(opened)) openTask(opened);
else fillSample();
loadHistory();
