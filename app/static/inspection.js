/* 缺测分流控制台 —— 原生 JS，无外部依赖。
 * 判件全部在服务端完成：本脚本只负责受理配置、发起补测与渲染
 * （检查点快照、区间枚举、实发补测记录、判定用时）。
 */
"use strict";

const bootEl = document.getElementById("boot-state");
const BOOT = JSON.parse(bootEl.textContent);
let SAMPLES = BOOT.samples || [];
let CASES = BOOT.cases || [];
let LIVE_HEAD = BOOT.live_head || {};
const FEATURE_NAMES = BOOT.feature_names || [];

let selectedSampleId = SAMPLES[0] ? SAMPLES[0].id : null;
let selectedCaseId = CASES.length ? CASES[CASES.length - 1].id : null;
// 传感器模拟配置：{ [channel]: { delayMs: number, fault: boolean } }
let sensorDraft = {};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const esc = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));

const fmtNum = (v, digits = 3) => {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return n.toFixed(digits);
};

const fmtTime = (iso) => {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const p = (n) => String(n).padStart(2, "0");
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
};

class ApiError extends Error {
  constructor(message, code, status) {
    super(message);
    this.code = code || "http_error";
    this.status = status || 0;
  }
}

async function api(path, payload = {}) {
  let res;
  try {
    res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (networkErr) {
    throw new ApiError(`无法连接服务：${networkErr.message}`, "network_error", 0);
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    /* non-JSON error page */
  }
  if (!res.ok || !data || data.ok === false) {
    throw new ApiError(
      data && data.error ? data.error.message : `请求失败（HTTP ${res.status}）`,
      data && data.error ? data.error.code : "http_error",
      res.status
    );
  }
  if (data.case) upsertCase(data.case);
  if (data.live_head) LIVE_HEAD = data.live_head;
  return data;
}

async function refreshCases() {
  const res = await fetch("/api/inspection/cases", { cache: "no-store" });
  const data = await res.json();
  if (data.ok) {
    CASES = data.cases || [];
    LIVE_HEAD = data.live_head || LIVE_HEAD;
  }
  renderCaseList();
  renderCaseSelect();
  renderCaseDetail();
}

function toast(message, type = "info") {
  const stack = $("#toastStack");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.transition = "opacity .3s ease";
    el.style.opacity = "0";
    setTimeout(() => el.remove(), 320);
  }, 4800);
}

function showInlineError(err) {
  const el = $("#acceptFormError");
  el.hidden = false;
  el.textContent = err.message || String(err);
}
function clearInlineError() {
  const el = $("#acceptFormError");
  el.hidden = true;
  el.textContent = "";
}

function currentSample() {
  return SAMPLES.find((s) => s.id === selectedSampleId) || null;
}

function currentCase() {
  return CASES.find((c) => c.id === selectedCaseId) || null;
}

/* ----------------------------- 受理配置区 ----------------------------- */

function renderSampleList() {
  const host = $("#sampleList");
  host.innerHTML = SAMPLES.map((sample) => {
    const active = sample.id === selectedSampleId;
    return `
      <label class="sample-option ${active ? "active" : ""}">
        <input type="radio" name="sampleRadio" value="${esc(sample.id)}" ${active ? "checked" : ""}>
        <span class="sample-id">${esc(sample.id)}</span>
        <span class="sample-name">${esc(sample.name)}</span>
        <span class="sample-desc">${esc(sample.description)}</span>
      </label>`;
  }).join("");
  $$("input[name=sampleRadio]", host).forEach((radio) => {
    radio.addEventListener("change", () => {
      selectedSampleId = radio.value;
      sensorDraft = {};
      renderAllConfig();
    });
  });
}

function renderIntervalTable() {
  const sample = currentSample();
  const head = $("#intervalTable thead");
  const body = $("#intervalTable tbody");
  head.innerHTML = `<tr><th>#</th><th>特征通道</th>${FEATURE_NAMES.map((n, i) => `<th>f${i + 1}<br>${esc(n)}</th>`).join("")}</tr>`;
  if (!sample) {
    body.innerHTML = `<tr><td class="batch-empty" colspan="${FEATURE_NAMES.length + 2}">暂无样例。</td></tr>`;
    return;
  }
  const intervalByChannel = {};
  sample.missing_intervals.forEach((item) => { intervalByChannel[item.channel] = item; });
  const rowChannels = FEATURE_NAMES.map((_, i) => i);
  body.innerHTML = `
    <tr>
      <td class="row-num">读数</td>
      <th class="row-label">受理时已入账读数</th>
      ${sample.readings.map((v, i) => `<td class="cell-mono ${intervalByChannel[i] ? "cell-missing" : ""}">${intervalByChannel[i] ? "缺测" : fmtNum(v)}</td>`).join("")}
    </tr>
    <tr>
      <td class="row-num">区间</td>
      <th class="row-label">样例提供的可能区间</th>
      ${rowChannels.map((i) => intervalByChannel[i]
        ? `<td class="cell-mono interval-cell">[${fmtNum(intervalByChannel[i].lo)}, ${fmtNum(intervalByChannel[i].hi)}]</td>`
        : `<td class="cell-muted">—</td>`).join("")}
    </tr>`;
}

function renderMissingPicker() {
  const sample = currentSample();
  const host = $("#missingPicker");
  if (!sample) {
    host.innerHTML = `<span class="cell-muted">请先选择样例。</span>`;
    return;
  }
  host.innerHTML = sample.missing_intervals.map((item) => {
    const name = FEATURE_NAMES[item.channel] || `f${item.channel + 1}`;
    return `
      <label class="check-pill">
        <input type="checkbox" data-missing-channel="${item.channel}" checked>
        <span><b>f${item.channel + 1} ${esc(name)}</b>（通道 ${item.channel}）<br>
        <small class="cell-muted">可能区间 [${fmtNum(item.lo)}, ${fmtNum(item.hi)}]</small></span>
      </label>`;
  }).join("");
}

function renderSensorTable() {
  const sample = currentSample();
  const body = $("#sensorTable tbody");
  if (!sample) {
    body.innerHTML = "";
    return;
  }
  body.innerHTML = sample.missing_intervals.map((item) => {
    const channel = item.channel;
    const draft = sensorDraft[channel] || { delayMs: 0, fault: false };
    const name = FEATURE_NAMES[channel] || `f${channel + 1}`;
    return `
      <tr data-sensor-channel="${channel}">
        <td class="cell-mono">${channel}</td>
        <td>f${channel + 1} ${esc(name)}</td>
        <td><input type="number" class="sensor-delay" data-delay-channel="${channel}"
             min="0" max="10000" step="50" value="${Number(draft.delayMs) || 0}"></td>
        <td style="text-align:center">
          <label class="switch-pill">
            <input type="checkbox" data-fault-channel="${channel}" ${draft.fault ? "checked" : ""}>
            <span>故障</span>
          </label>
        </td>
      </tr>`;
  }).join("");

  $$(".sensor-delay", body).forEach((input) => {
    input.addEventListener("input", () => {
      const channel = Number(input.dataset.delayChannel);
      sensorDraft[channel] = sensorDraft[channel] || { delayMs: 0, fault: false };
      sensorDraft[channel].delayMs = Math.max(0, Number(input.value) || 0);
    });
  });
  $$("[data-fault-channel]", body).forEach((box) => {
    box.addEventListener("change", () => {
      const channel = Number(box.dataset.faultChannel);
      sensorDraft[channel] = sensorDraft[channel] || { delayMs: 0, fault: false };
      sensorDraft[channel].fault = box.checked;
    });
  });
}

function renderBudgetHint() {
  const sample = currentSample();
  const chosen = chosenMissingChannels();
  const budget = Number($("#retryBudgetInput").value) || 0;
  if (!sample) return;
  $("#budgetHint").textContent =
    `缺测 ${chosen.length} 路，额度 ${budget} 次；每路最多补测一次，${budget > chosen.length ? "额度将受缺测路数约束" : "不足额度时未补通道保持缺测"}。`;
}

function chosenMissingChannels() {
  return $$("[data-missing-channel]:checked").map((box) => Number(box.dataset.missingChannel));
}

function renderAllConfig() {
  renderSampleList();
  renderIntervalTable();
  renderMissingPicker();
  renderSensorTable();
  renderBudgetHint();
}

/* ----------------------------- 案件详情 ----------------------------- */

const STATUS_META = {
  open: { text: "待补测 / 判定中", cls: "amber" },
  verdicted: { text: "已判定分流", cls: "green" },
  manual: { text: "转人工复核", cls: "red" },
};

function renderCaseSelect() {
  const select = $("#caseSelect");
  if (!CASES.length) {
    select.innerHTML = `<option value="">（暂无案件）</option>`;
    return;
  }
  select.innerHTML = CASES.slice().reverse().map((c) =>
    `<option value="${esc(c.id)}" ${c.id === selectedCaseId ? "selected" : ""}>${esc(c.id)} · ${esc(statusText(c.status))} · ${esc(c.sample_id)}</option>`
  ).join("");
}

function statusText(status) {
  return (STATUS_META[status] || { text: status }).text;
}

function headCompareBadges(caseItem) {
  const snap = caseItem.head_snapshot;
  const live = LIVE_HEAD || {};
  const drifted =
    live.revision !== undefined &&
    (live.revision !== snap.revision || live.schema_version !== snap.schema_version);
  return `
    <div class="head-compare">
      <div class="head-box head-box-frozen">
        <h4>受理时冻结的分类头（本案件判件使用）</h4>
        <div class="metric-chips">
          <span class="metric-chip">检查点 revision<b>${snap.revision}</b></span>
          <span class="metric-chip">标签头版本<b>v${snap.schema_version}</b></span>
          <span class="metric-chip">已入账步数<b>${snap.step}</b></span>
        </div>
        <div class="head-labels">${snap.labels.map((l, i) =>
          `<span class="q-tag kept">#${i + 1} ${esc(l.name)} · ${esc(l.id)}</span>`).join("")}</div>
      </div>
      <div class="head-box ${drifted ? "head-box-drifted" : ""}">
        <h4>实时检查点（另一页实训/迁移后的当前头）</h4>
        <div class="metric-chips">
          <span class="metric-chip">检查点 revision<b>${live.revision ?? "—"}</b></span>
          <span class="metric-chip">标签头版本<b>v${live.schema_version ?? "—"}</b></span>
          <span class="metric-chip">已入账步数<b>${live.step ?? "—"}</b></span>
        </div>
        <div class="head-labels">${(live.labels || []).map((l, i) =>
          `<span class="q-tag kept">#${i + 1} ${esc(l.name)} · ${esc(l.id)}</span>`).join("") || '<span class="cell-muted">—</span>'}</div>
        ${drifted ? `<p class="drift-note">⚠ 实时头已换版/推进，但本案件仍按受理快照判件。</p>` : `<p class="drift-note ok">实时头与受理快照一致。</p>`}
      </div>
    </div>`;
}

function renderEvalBlock(caseItem) {
  const ev = caseItem.last_evaluation;
  if (!ev) return "";
  const counts = Object.entries(ev.label_counts || {})
    .map(([labelId, count]) => {
      const label = (caseItem.head_snapshot.labels || []).find((l) => l.id === labelId);
      return `<span class="q-tag ${ev.possible_labels.length === 1 ? "kept" : "removed"}">${esc(label ? label.name : labelId)} · ${count} 种组合</span>`;
    }).join("");
  return `
    <div class="eval-block">
      <h4>最近一次区间枚举重判（触发：${esc(ev.trigger)}，${fmtTime(ev.at)}）</h4>
      <p class="cell-muted">仍缺测通道 [${(ev.missing_evaluated || []).join(", ")}]，共枚举 <b>${ev.combinations}</b> 种候选组合：</p>
      <div class="queue-target">${counts}</div>
      <p class="rule-note">${ev.possible_labels.length === 1
        ? "所有可能读数判中同一标签 → 可立即判定，停止发起补测。"
        : "存在多标签歧义 → 需要补测（若额度与通道允许）。"}</p>
    </div>`;
}

function renderRetryRecords(caseItem) {
  const records = caseItem.retry_records || [];
  if (!records.length) {
    return `<p class="cell-muted">尚未实发任何补测（区间一致时会直接判定，不发起补测）。</p>`;
  }
  return `
    <div class="table-wrap">
      <table class="insp-table retry-table">
        <thead><tr><th>#</th><th>通道</th><th>发起时刻</th><th>延迟/耗时</th><th>状态</th><th>回包实值</th></tr></thead>
        <tbody>
          ${records.map((r) => `
            <tr class="retry-row ${r.status}">
              <td class="cell-mono">${r.seq}</td>
              <td class="cell-mono">${r.channel}</td>
              <td>${fmtTime(r.initiated_at)}</td>
              <td class="cell-mono">${r.latency_ms} ms / ${r.elapsed_ms ?? "—"} ms</td>
              <td>${r.status === "ok"
                ? '<span class="status-tag ok">成功</span>'
                : '<span class="status-tag failed">故障失败（仍算缺测）</span>'}</td>
              <td class="cell-mono">${r.status === "ok" ? fmtNum(r.value, 4) : "—"}</td>
            </tr>`).join("")}
        </tbody>
      </table>
    </div>
    <p class="token-hint">已用补测 ${caseItem.retry_used} / 额度 ${caseItem.retry_budget}（发起即扣次数）。</p>`;
}

function renderCaseDetail() {
  const host = $("#caseDetail");
  const caseItem = currentCase();
  if (!caseItem) {
    host.innerHTML = `<div class="empty-block">暂无案件：在左侧受理一个工件样例开始判件。</div>`;
    return;
  }
  const meta = STATUS_META[caseItem.status] || { text: caseItem.status, cls: "gray" };
  const missing = caseItem.missing_channels || [];
  const resolved = caseItem.resolved_channels || [];
  const result = caseItem.result;

  host.innerHTML = `
    <div class="case-head-row">
      <div>
        <h3>${esc(caseItem.id)} <span class="status-tag ${meta.cls}">${esc(meta.text)}</span></h3>
        <p class="cell-muted">${esc(caseItem.sample_id)} · ${esc(caseItem.sample_name)} ｜ 受理于 ${fmtTime(caseItem.accepted_at)}</p>
      </div>
      <div class="case-actions">
        ${caseItem.status === "open"
          ? `<button type="button" class="btn btn-primary" id="runRetryBtn">▶ 按额度发起补测并自动重判</button>`
          : ""}
      </div>
    </div>

    ${headCompareBadges(caseItem)}

    <div class="eval-block">
      <h4>缺测与补测进展</h4>
      <div class="queue-target">
        ${missing.map((c) => {
          const isResolved = resolved.includes(c);
          const interval = (caseItem.missing_intervals || []).find((i) => i.channel === c);
          if (isResolved) {
            return `<span class="q-tag new">通道 ${c} 已补测：实值 ${fmtNum(caseItem.resolved_values[String(c)], 4)}</span>`;
          }
          return `<span class="q-tag removed">通道 ${c} 仍缺测 · 区间[${fmtNum(interval.lo)}, ${fmtNum(interval.hi)}]</span>`;
        }).join("")}
      </div>
    </div>

    ${renderEvalBlock(caseItem)}

    <div class="eval-block">
      <h4>实发补测记录</h4>
      ${renderRetryRecords(caseItem)}
    </div>

    ${result ? `
      <div class="verdict-box verdict-${esc(caseItem.status)}">
        <h4>${caseItem.status === "verdicted" ? "✓ 判定结果" : "⛔ 转人工结果"}</h4>
        <div class="metric-chips">
          <span class="metric-chip">判件标签<b>#${result.label_index + 1} ${esc(result.label_name)}（${esc(result.label_id)}）</b></span>
          <span class="metric-chip">同分并列列<b>[${(result.tied_columns || []).join(", ")}]</b></span>
          <span class="metric-chip">判定用时<b>${caseItem.duration_ms ?? "—"} ms</b></span>
          <span class="metric-chip">收口原因<b>${esc(result.reason)}</b></span>
        </div>
        <p class="rule-note">${esc(result.note || "")}</p>
      </div>` : ""}

    <details class="csv-box">
      <summary>案件事件日志（${(caseItem.events || []).length} 条）</summary>
      <ul class="case-event-list">
        ${(caseItem.events || []).slice().reverse().map((ev) => `
          <li><span class="activity-time">${fmtTime(ev.at)}</span>
              <span class="activity-type t-${esc(ev.type)}">${esc(ev.type)}</span>
              <span class="activity-detail">${esc(JSON.stringify(ev.detail))}</span>
          </li>`).join("")}
      </ul>
    </details>`;

  const runBtn = $("#runRetryBtn");
  if (runBtn) {
    runBtn.addEventListener("click", () => onRunRetries(caseItem.id));
  }
}

function renderCaseList() {
  const host = $("#caseList");
  if (!CASES.length) {
    host.innerHTML = `<li class="empty-block">暂无案件。</li>`;
    return;
  }
  host.innerHTML = CASES.slice().reverse().map((c) => {
    const meta = STATUS_META[c.status] || { text: c.status, cls: "gray" };
    const label = c.result ? `#${c.result.label_index + 1} ${c.result.label_name}` : "—";
    return `
      <li class="case-list-item ${c.id === selectedCaseId ? "active" : ""}" data-case-id="${esc(c.id)}">
        <div>
          <b>${esc(c.id)}</b> <span class="status-tag ${meta.cls}">${esc(meta.text)}</span>
          <div class="cell-muted small">${esc(c.sample_id)} ｜ 补测 ${c.retry_used}/${c.retry_budget} ｜ 判件 ${esc(label)} ｜ ${c.duration_ms ?? "—"} ms</div>
        </div>
        <span class="cell-mono small">v${c.head_snapshot.schema_version}/r${c.head_snapshot.revision}</span>
      </li>`;
  }).join("");
  $$(".case-list-item", host).forEach((item) => {
    item.addEventListener("click", () => {
      selectedCaseId = item.dataset.caseId;
      renderCaseList();
      renderCaseSelect();
      renderCaseDetail();
    });
  });
}

function upsertCase(caseItem) {
  const idx = CASES.findIndex((c) => c.id === caseItem.id);
  if (idx >= 0) CASES[idx] = caseItem;
  else CASES.push(caseItem);
  selectedCaseId = caseItem.id;
  renderCaseList();
  renderCaseSelect();
  renderCaseDetail();
}

/* ----------------------------- 动作 ----------------------------- */

async function onAccept() {
  clearInlineError();
  const sample = currentSample();
  if (!sample) {
    showInlineError(new Error("请先选择一个本地工件样例。"));
    return;
  }
  const missing = chosenMissingChannels();
  if (!missing.length) {
    showInlineError(new Error("请至少勾选一个缺测项。"));
    return;
  }
  const budget = Number($("#retryBudgetInput").value);
  if (!Number.isInteger(budget) || budget < 1 || budget > 6) {
    showInlineError(new Error("补测次数上限必须是 1..6 的整数。"));
    return;
  }
  const latencyMs = {};
  const faultChannels = [];
  Object.entries(sensorDraft).forEach(([channel, draft]) => {
    if (Number(draft.delayMs) > 0) latencyMs[channel] = Number(draft.delayMs);
    if (draft.fault) faultChannels.push(Number(channel));
  });

  const btn = $("#acceptBtn");
  btn.disabled = true;
  btn.textContent = "受理判件中…";
  try {
    const data = await api("/api/inspection/accept", {
      sample_id: sample.id,
      missing_channels: missing,
      retry_budget: budget,
      latency_ms: latencyMs,
      fault_channels: faultChannels,
    });
    const c = data.case;
    if (c.status === "verdicted" && c.retry_used === 0) {
      toast(`区间内所有组合判中同一标签，已直接判定：${c.result.label_name}，未发起补测。`, "success");
    } else if (c.status === "open") {
      toast("受理完成：区间存在歧义，可在右侧发起补测。", "warn");
    } else {
      toast(`受理后案件状态：${statusText(c.status)}。`, "info");
    }
  } catch (err) {
    showInlineError(err);
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ 受理并立即判件（区间一致则直接分流）";
  }
}

async function onRunRetries(caseId) {
  const btn = $("#runRetryBtn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "补测进行中（含模拟延迟）…";
  }
  try {
    const data = await api(`/api/inspection/cases/${encodeURIComponent(caseId)}/retry`, {});
    const c = data.case;
    if (c.status === "verdicted") {
      toast(`补测后判定完成：${c.result.label_name}（${c.retry_used} 次补测，用时 ${c.duration_ms} ms）。`, "success");
    } else if (c.status === "manual") {
      toast("补测结束仍判不出唯一标签，已转人工复核。", "error");
    } else {
      toast("本轮补测已执行，案件仍有待判定歧义。", "warn");
    }
  } catch (err) {
    toast(err.message, "error");
  } finally {
    renderCaseDetail();
  }
}

function bindEvents() {
  $("#acceptBtn").addEventListener("click", onAccept);
  $("#caseSelect").addEventListener("change", () => {
    selectedCaseId = $("#caseSelect").value || selectedCaseId;
    renderCaseList();
    renderCaseDetail();
  });
  $("#retryBudgetInput").addEventListener("input", renderBudgetHint);
  $("#missingPicker").addEventListener("change", renderBudgetHint);
  $("#inspResetBtn").addEventListener("click", async () => {
    if (!window.confirm("将清空全部缺测分流案件记录（不影响分类头检查点）。确定继续？")) return;
    try {
      await api("/api/inspection/reset", {});
      CASES = [];
      selectedCaseId = null;
      renderCaseList();
      renderCaseSelect();
      renderCaseDetail();
      toast("案件记录已清空。", "info");
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

function init() {
  renderAllConfig();
  renderCaseList();
  renderCaseSelect();
  renderCaseDetail();
  bindEvents();
}

init();
