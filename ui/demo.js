// Paper & Studio demo app: a To-do or Table view, the MuSDK widget, a model switcher and a live
// telemetry side panel. It talks to ui/app.py through window.pywebview.api inside the desktop
// window, or through the local /api/* endpoints in --browser mode.

import { createMuSDKWidget } from "./src/musdkWidget.js";

const POLL_MS = 500;
const FLASH_MS = 900;
const BRIDGE_WAIT_MS = 600;

const $ = (id) => document.getElementById(id);

// Transport ------------------------------------------------------------------------------------

const HTTP_ROUTES = {
  get_bootstrap: () => ["GET", "/api/bootstrap"],
  poll_telemetry: () => ["GET", "/api/telemetry"],
  send_message: (message) => ["POST", "/api/send", { message }],
  confirm_pending: () => ["POST", "/api/confirm", {}],
  cancel_pending: () => ["POST", "/api/cancel", {}],
  toggle_todo: (taskId) => ["POST", "/api/toggle_todo", { taskId }],
  reset_state: () => ["POST", "/api/reset", {}],
  switch_model: (model) => ["POST", "/api/switch_model", { model }],
  set_options: (reasoning, knownCases) => ["POST", "/api/options", { reasoning, knownCases }],
};

function pywebviewApi() {
  return window.pywebview && window.pywebview.api ? window.pywebview.api : null;
}

// Inside pywebview the api object can appear a moment after the page loads; a plain browser
// never fires pywebviewready, so the timeout falls through to the HTTP endpoints.
function waitForBridge() {
  if (pywebviewApi()) return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, BRIDGE_WAIT_MS);
    window.addEventListener("pywebviewready", () => { clearTimeout(timer); resolve(); }, { once: true });
  });
}

async function call(name, ...args) {
  const api = pywebviewApi();
  if (api && typeof api[name] === "function") return api[name](...args);
  const [method, path, body] = HTTP_ROUTES[name](...args);
  const response = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  return response.json();
}

// Formatting ------------------------------------------------------------------------------------

const mib = (value) => (Number.isFinite(value) ? `${value.toFixed(1)} MiB` : "--");

function duration(ms) {
  if (!Number.isFinite(ms)) return "--";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms`;
}

const DUE_FORMAT = new Intl.DateTimeFormat(undefined, { weekday: "short", day: "numeric", month: "short" });

function formatDue(iso) {
  if (!iso) return "";
  const [y, m, d] = iso.split("-").map(Number);
  const when = new Date(y, m - 1, d);
  return Number.isNaN(when.getTime()) ? iso : DUE_FORMAT.format(when);
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// State -----------------------------------------------------------------------------------------

const ui = {
  boot: null,
  payload: null,
  telemetry: null,
  metaByIndex: new Map(), // history index of an assistant reply -> its meta line
  previousItems: null, // id -> JSON of the last rendered task or row
  switching: false,
  settingOptions: false,
  panelOpen: false,
  polling: false,
};

let widget = null;
const workspaceEl = $("workspace");
const viewEl = $("view");
const panelEl = $("stats-panel");

// Views -----------------------------------------------------------------------------------------

function isPendingDelete(id) {
  const pending = ui.payload && ui.payload.pending;
  return Boolean(pending && pending.canConfirm && pending.risk === "delete" && pending.targetId === id);
}

function markRow(row, id, changed) {
  row.dataset.id = String(id);
  if (isPendingDelete(id)) {
    row.classList.add("is-pending-delete");
    row.dataset.pendingDelete = "";
  }
  if (changed.has(id)) row.classList.add("is-flash");
}

function changedIds(items) {
  const next = new Map(items.map((item) => [item.id, JSON.stringify(item)]));
  const changed = new Set();
  if (ui.previousItems) {
    for (const [id, json] of next) if (ui.previousItems.get(id) !== json) changed.add(id);
  }
  ui.previousItems = next;
  return changed;
}

const CHECK_SVG =
  '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 6.2 5 8.6 9.6 3.6" fill="none" stroke="#f1efea" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';

function renderTodo(snapshot) {
  const tasks = snapshot.tasks || [];
  const changed = changedIds(tasks);
  const open = tasks.filter((task) => !task.done).length;
  const head = el("div", "view-head");
  head.append(el("h2", "", "Tasks"), el("p", "", `${open} open of ${tasks.length}`));
  const list = el("ul", "todo-list");
  for (const task of tasks) {
    const row = el("li", "todo-row");
    row.classList.toggle("is-done", Boolean(task.done));
    markRow(row, task.id, changed);
    const box = el("button", "todo-check");
    box.type = "button";
    box.setAttribute("role", "checkbox");
    box.setAttribute("aria-checked", String(Boolean(task.done)));
    box.setAttribute("aria-label", task.title);
    box.innerHTML = CHECK_SVG;
    box.addEventListener("click", () => run(() => call("toggle_todo", task.id)));
    row.append(box, el("span", "todo-title", task.title), el("span", "todo-due", formatDue(task.due)));
    list.append(row);
  }
  if (tasks.length === 0) list.append(el("li", "empty", "No tasks. Ask MuSDK to add one."));
  return [head, list];
}

function renderTable(snapshot) {
  const columns = snapshot.columns || [];
  const rows = snapshot.rows || [];
  const changed = changedIds(rows);
  const head = el("div", "view-head");
  head.append(el("h2", "", "Records"), el("p", "", `${columns.length} columns`));
  const table = el("table", "data-table");
  const headRow = el("tr");
  headRow.append(el("th", "col-id", "#"), ...columns.map((name) => el("th", "", name)));
  table.createTHead().append(headRow);
  const body = table.createTBody();
  for (const row of rows) {
    const tr = el("tr");
    markRow(tr, row.id, changed);
    tr.append(el("td", "col-id", String(row.id)));
    for (const name of columns) tr.append(el("td", "", String(row.cells?.[name] ?? "")));
    body.append(tr);
  }
  if (rows.length === 0) {
    const tr = el("tr");
    const td = el("td", "empty", "No rows. Ask MuSDK to add one.");
    td.colSpan = columns.length + 1;
    tr.append(td);
    body.append(tr);
  }
  return [head, table];
}

function renderView() {
  const snapshot = ui.payload.snapshot || {};
  const isTodo = ui.boot.app === "todo";
  const inner = el("div", "view-inner");
  inner.append(...(isTodo ? renderTodo(snapshot) : renderTable(snapshot)));
  viewEl.replaceChildren(inner);
  const count = isTodo ? (snapshot.tasks || []).length : (snapshot.rows || []).length;
  $("item-count").textContent = `${count} ${isTodo ? "item" : "row"}${count === 1 ? "" : "s"}`;
  const flashing = viewEl.querySelectorAll(".is-flash");
  if (flashing.length) {
    setTimeout(() => {
      flashing.forEach((node) => node.classList.remove("is-flash"));
      setTimeout(refreshBackdrop, 650);
    }, FLASH_MS);
  }
}

// Model switcher ----------------------------------------------------------------------------------

function renderModels() {
  const group = $("model-switcher");
  const active = ui.payload.activeModel;
  group.setAttribute("aria-busy", String(ui.switching));
  group.replaceChildren(
    ...(ui.payload.models || []).map((model) => {
      const button = el("button", model.available ? "" : "is-unavailable", model.label);
      button.type = "button";
      button.setAttribute("aria-pressed", String(model.key === active));
      button.title = model.available ? `${model.label} (${model.backend})` : `Not installed: ${model.hint}`;
      button.addEventListener("click", () => chooseModel(model));
      return button;
    })
  );
}

async function chooseModel(model) {
  if (ui.switching || model.key === ui.payload.activeModel) return;
  if (!model.available) {
    showBanner(`${model.label} is not available on this machine. Run:`, model.hint);
    return;
  }
  hideBanner();
  ui.switching = true;
  $("model-spinner").hidden = false;
  renderModels();
  try {
    const result = await call("switch_model", model.key);
    if (result.ok === false) showBanner(result.error || "Could not switch the model.", "");
    else render(result);
  } catch (error) {
    showBanner(`Could not switch the model: ${error.message || error}`, "");
  } finally {
    ui.switching = false;
    $("model-spinner").hidden = true;
    renderModels();
  }
}

// Reasoning options ------------------------------------------------------------------------------

const KNOWN_CASES_TITLE = "Known cases: replay saved tool calls for requests in the bundled known-case cache";

function renderOptions() {
  const options = ui.payload.options || {};
  const reasoningBtn = $("reasoning-btn");
  const knownBtn = $("known-cases-btn");
  $("option-toggles").setAttribute("aria-busy", String(ui.settingOptions));
  reasoningBtn.setAttribute("aria-pressed", String(Boolean(options.reasoning)));
  knownBtn.setAttribute("aria-pressed", String(Boolean(options.knownCases)));
  knownBtn.disabled = !options.knownCasesAvailable;
  knownBtn.title = options.knownCasesAvailable ? KNOWN_CASES_TITLE : "No known-cases file is available for this app";
}

// Each toggle sends only its own option (the other stays null); the backend keeps them consistent.
async function setOption(reasoning, knownCases) {
  if (ui.settingOptions) return;
  ui.settingOptions = true;
  renderOptions();
  try {
    const result = await call("set_options", reasoning, knownCases);
    if (result.ok === false) showBanner(result.error || "Could not change the options.", "");
    else render(result);
  } catch (error) {
    showBanner(`Could not change the options: ${error.message || error}`, "");
  } finally {
    ui.settingOptions = false;
    renderOptions();
  }
}

function showBanner(text, code) {
  $("banner-text").textContent = text;
  $("banner-code").textContent = code;
  $("banner-code").hidden = !code;
  $("banner-copy").hidden = !code;
  $("banner-copy").textContent = "Copy";
  $("banner").hidden = false;
  refreshBackdrop();
}

function hideBanner() {
  if ($("banner").hidden) return;
  $("banner").hidden = true;
  refreshBackdrop();
}

async function copyBannerCode() {
  const text = $("banner-code").textContent;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("banner-code"));
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    document.execCommand("copy");
  }
  $("banner-copy").textContent = "Copied";
}

// Widget ------------------------------------------------------------------------------------------

function activeModelLabel() {
  const model = (ui.payload.models || []).find((m) => m.key === ui.payload.activeModel);
  return model ? model.label : ui.payload.activeModel;
}

function renderWidget() {
  const history = ui.payload.history || [];
  widget.setMessages(
    history.map((entry, index) => ({
      role: entry.role,
      text: entry.content,
      meta: ui.metaByIndex.get(index),
    }))
  );
  const pending = ui.payload.pending;
  const count = pending?.plannedCallsCount || 0;
  const action = count > 1
    ? `Confirm ${count} actions?`
    : (pending?.tool ? `Confirm ${pending.tool.replaceAll("_", " ")}?` : "Confirm this action?");
  widget.setPending(pending ? { ...pending, summary: action } : null);
  widget.setModelLabel(activeModelLabel());
}

function refreshBackdrop() {
  if (widget) widget.refreshBackdrop();
}

// Render ------------------------------------------------------------------------------------------

function render(payload) {
  if (!payload || payload.ok === false) return;
  ui.payload = payload;
  if (payload.request) {
    const r = payload.request;
    const qLabel = r.questionCount === 1 ? "question" : "questions";
    const meta = `${activeModelLabel()} · ${duration(r.latencyMs)} · ${r.questionCount} ${qLabel}`;
    ui.metaByIndex.set((payload.history || []).length - 1, meta);
  }
  if ((payload.history || []).length === 0) ui.metaByIndex.clear();
  renderView();
  renderModels();
  renderOptions();
  renderWidget();
  if (payload.telemetry) renderTelemetry(payload.telemetry);
  refreshBackdrop();
}

async function run(step) {
  try {
    render(await step());
  } catch (error) {
    showBanner(`Request failed: ${error.message || error}`, "");
  }
}

async function runChat(step, userText) {
  widget.setBusy(true);
  if (userText) {
    const history = [...(ui.payload.history || []), { role: "user", content: userText }];
    widget.setMessages(history.map((entry, index) => ({ role: entry.role, text: entry.content, meta: ui.metaByIndex.get(index) })));
  }
  try {
    render(await step());
  } catch (error) {
    widget.setMessages([
      ...(ui.payload.history || []).map((entry) => ({ role: entry.role, text: entry.content })),
      { role: "assistant", text: `Request failed: ${error.message || error}` },
    ]);
  } finally {
    widget.setBusy(false);
  }
}

// Telemetry panel ---------------------------------------------------------------------------------

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

const INK = "#0c0c0d";
const INK_SOFT = "rgba(12, 12, 13, 0.5)";
const HAIRLINE = "rgba(12, 12, 13, 0.1)";
const DANGER = "#d6402f";
const COOL = "#5b86c4";
const WARM = "#e0954f";
const LABEL_FONT = "10.5px ui-sans-serif, system-ui, sans-serif";

function drawRssChart(telemetry) {
  const canvas = $("rss-chart");
  const { ctx, width, height } = setupCanvas(canvas);
  const samples = telemetry.samples || [];
  if (width < 10 || samples.length === 0) return;
  const pad = { left: 52, right: 6, top: 8, bottom: 8 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const values = samples.map((s) => s.rssMib);
  const peak = telemetry.peakMib || Math.max(...values);
  let lo = Math.min(...values);
  let hi = Math.max(peak, ...values);
  const span = Math.max(hi - lo, 1);
  lo = Math.max(0, lo - span * 0.15);
  hi += span * 0.1;
  const t0 = samples[0].t;
  const t1 = samples[samples.length - 1].t;
  const x = (s, i) =>
    pad.left + (t1 > t0 ? ((s.t - t0) / (t1 - t0)) * plotW : (i / Math.max(1, samples.length - 1)) * plotW);
  const y = (v) => pad.top + plotH - ((v - lo) / (hi - lo)) * plotH;

  // Grid and axis labels.
  ctx.font = LABEL_FONT;
  ctx.fillStyle = INK_SOFT;
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  const decimals = hi - lo < 10 ? 1 : 0;
  for (const v of [hi, (hi + lo) / 2, lo]) {
    ctx.fillStyle = HAIRLINE;
    ctx.fillRect(pad.left, Math.round(y(v)) + 0.5, plotW, 1);
    ctx.fillStyle = INK_SOFT;
    ctx.fillText(`${v.toFixed(decimals)} MiB`, pad.left - 6, y(v));
  }

  // Event ticks.
  samples.forEach((s, i) => {
    if (!s.event) return;
    const isLoad = s.event.startsWith("load:");
    if (!isLoad && s.event !== "req") return;
    ctx.fillStyle = isLoad ? COOL : WARM;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(Math.round(x(s, i)) - 0.5, pad.top, 1.5, plotH);
    ctx.globalAlpha = 1;
  });

  // Area and line.
  ctx.beginPath();
  samples.forEach((s, i) => (i === 0 ? ctx.moveTo(x(s, i), y(s.rssMib)) : ctx.lineTo(x(s, i), y(s.rssMib))));
  ctx.lineWidth = 1.6;
  ctx.lineJoin = "round";
  ctx.strokeStyle = INK;
  ctx.stroke();
  ctx.lineTo(x(samples[samples.length - 1], samples.length - 1), pad.top + plotH);
  ctx.lineTo(x(samples[0], 0), pad.top + plotH);
  ctx.closePath();
  const fill = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
  fill.addColorStop(0, "rgba(12, 12, 13, 0.14)");
  fill.addColorStop(1, "rgba(12, 12, 13, 0)");
  ctx.fillStyle = fill;
  ctx.fill();

  // Peak reference line.
  ctx.save();
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = DANGER;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, Math.round(y(peak)) + 0.5);
  ctx.lineTo(pad.left + plotW, Math.round(y(peak)) + 0.5);
  ctx.stroke();
  ctx.restore();

  // Current point.
  const last = samples[samples.length - 1];
  ctx.fillStyle = INK;
  ctx.beginPath();
  ctx.arc(x(last, samples.length - 1), y(last.rssMib), 2.6, 0, Math.PI * 2);
  ctx.fill();
}

function drawLatencyBars(latencies) {
  const { ctx, width, height } = setupCanvas($("latency-chart"));
  if (width < 10) return;
  ctx.font = LABEL_FONT;
  if (!latencies.length) {
    ctx.fillStyle = INK_SOFT;
    ctx.textBaseline = "middle";
    ctx.fillText("No requests yet", 0, height / 2);
    return;
  }
  const max = Math.max(...latencies, 1);
  const slots = Math.max(latencies.length, 12);
  const gap = 3;
  const barW = (width - gap * (slots - 1)) / slots;
  const top = 12;
  latencies.forEach((ms, i) => {
    const h = Math.max(2, (ms / max) * (height - top));
    ctx.fillStyle = i === latencies.length - 1 ? INK : "rgba(12, 12, 13, 0.32)";
    ctx.fillRect(i * (barW + gap), height - h, barW, h);
  });
  ctx.fillStyle = INK_SOFT;
  ctx.textBaseline = "top";
  ctx.textAlign = "right";
  ctx.fillText(`max ${duration(max)}`, width, 0);
  ctx.textAlign = "left";
}

function renderTrace(request) {
  const list = $("trace");
  if (!request) {
    list.replaceChildren(el("li", "trace-empty", "No requests yet"));
    return;
  }
  const trace = request.trace || [];
  if (trace.length === 0) {
    list.replaceChildren(el("li", "trace-empty", `"${request.request}" asked the model no questions.`));
    return;
  }
  list.replaceChildren(
    ...trace.map((step) => {
      const item = el("li");
      const pct = Math.round((step.confidence || 0) * 100);
      const row = el("div", "tr-row");
      const bar = el("span", "tr-bar");
      const fill = el("span");
      fill.style.width = `${pct}%`;
      bar.append(fill);
      row.append(bar, el("span", "tr-pct", `${pct}%`), el("span", "", `${step.optionsCount} options`),
        el("span", "", duration(step.latencyMs)));
      item.append(el("div", "tr-q", step.question), el("div", "tr-choice", step.choice), row);
      return item;
    })
  );
}

let lastTraceKey = null;

function renderTelemetry(telemetry) {
  ui.telemetry = telemetry;
  $("stats-rss").textContent = `· ${telemetry.rssMib.toFixed(0)} MiB`;
  if (!ui.panelOpen) return;
  $("m-rss").textContent = mib(telemetry.rssMib);
  $("m-peak").textContent = mib(telemetry.peakMib);
  $("m-model").textContent = telemetry.activeModelLabel;
  $("m-backend").textContent = telemetry.activeBackend;
  $("m-disk").textContent = telemetry.activeModelDiskMib ? mib(telemetry.activeModelDiskMib) : "built in";
  $("m-load").textContent = duration(telemetry.modelLoadMs);
  const options = telemetry.options || {};
  $("m-reasoning").textContent = options.reasoning ? "on" : "off";
  $("m-known-cases").textContent = options.knownCases ? "on" : "off";
  const r = telemetry.lastRequest;
  $("m-latency").textContent = r ? duration(r.latencyMs) : "--";
  $("m-perq").textContent = r && r.questionCount ? `${duration(r.latencyMs / r.questionCount)} / question` : "--";
  $("m-steps").textContent = r ? String(r.stepCount) : "--";
  $("m-questions").textContent = r ? String(r.questionCount) : "--";
  $("m-outcome").textContent = r ? r.outcome : "--";
  const sess = $("m-session");
  if (sess) {
    const reqs = telemetry.requestCount || 0;
    const qs = telemetry.totalQuestions || 0;
    sess.textContent = `${reqs} req · ${qs} q`;
  }
  drawRssChart(telemetry);
  drawLatencyBars(telemetry.recentLatencies || []);
  const traceKey = r ? `${r.at}:${r.request}` : null;
  if (traceKey !== lastTraceKey) {
    lastTraceKey = traceKey;
    renderTrace(r);
  }
}

async function pollTelemetry() {
  if (ui.polling) return;
  ui.polling = true;
  try {
    const result = await call("poll_telemetry");
    if (result && result.telemetry) renderTelemetry(result.telemetry);
  } catch {
    // The backend is busy or gone; the next tick tries again.
  } finally {
    ui.polling = false;
  }
}

function setPanelOpen(open) {
  ui.panelOpen = open;
  panelEl.classList.toggle("is-open", open);
  panelEl.setAttribute("aria-hidden", String(!open));
  $("stats-btn").setAttribute("aria-expanded", String(open));
  if (open && ui.telemetry) {
    lastTraceKey = undefined;
    renderTelemetry(ui.telemetry);
  }
}

// Boot --------------------------------------------------------------------------------------------

function wireControls() {
  $("reset-btn").addEventListener("click", () => {
    ui.previousItems = null;
    run(() => call("reset_state"));
  });
  $("stats-btn").addEventListener("click", () => setPanelOpen(!ui.panelOpen));
  $("reasoning-btn").addEventListener("click", () => setOption(!ui.payload.options?.reasoning, null));
  $("known-cases-btn").addEventListener("click", () => setOption(null, !ui.payload.options?.knownCases));
  panelEl.addEventListener("transitionend", (event) => {
    if (event.target !== panelEl || event.propertyName !== "width") return;
    refreshBackdrop();
    if (ui.panelOpen && ui.telemetry) renderTelemetry(ui.telemetry);
  });
  $("banner-close").addEventListener("click", hideBanner);
  $("banner-copy").addEventListener("click", copyBannerCode);
  const glassButtons = [...document.querySelectorAll("[data-glass]")];
  const setGlass = (finish) => {
    glassButtons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.glass === finish)));
    widget.setFinish(finish);
  };
  glassButtons.forEach((b) => b.addEventListener("click", () => setGlass(b.dataset.glass)));
  setGlass(ui.boot.glass === "white" ? "white" : "clear");
  let resizeRaf = 0;
  window.addEventListener("resize", () => {
    cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      refreshBackdrop();
      if (ui.panelOpen && ui.telemetry) renderTelemetry(ui.telemetry);
    });
  });
}

async function boot() {
  await waitForBridge();
  const bootstrap = await call("get_bootstrap");
  ui.boot = bootstrap;
  const title = bootstrap.app === "todo" ? "To-do" : "Table";
  $("app-title").textContent = title;
  document.title = `MuSDK: ${title}`;
  widget = createMuSDKWidget(workspaceEl, {
    finish: bootstrap.glass === "white" ? "white" : "clear",
    surfaceTone: "light",
    contained: true,
    backdropHost: workspaceEl,
    title: `${title} assistant`,
    placeholder: bootstrap.app === "todo" ? "Ask to add, finish or delete a task" : "Ask to sort, edit or add a row",
    samples: bootstrap.samples || [],
    onSend: (text) => runChat(() => call("send_message", text), text),
    onConfirm: () => runChat(() => call("confirm_pending")),
    onCancel: () => runChat(() => call("cancel_pending")),
  });
  widget.setSamples(bootstrap.samples || []);
  wireControls();
  render(bootstrap);
  setInterval(pollTelemetry, POLL_MS);
}

boot().catch((error) => {
  viewEl.replaceChildren(el("p", "empty", `Could not reach the MuSDK backend: ${error.message || error}`));
});
