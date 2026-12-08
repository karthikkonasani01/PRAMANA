"use strict";

const $ = (id) => document.getElementById(id);
const state = { options: null, series: {}, examples: [], last: null };

const REASONS = {
  "low estimated risk, sufficient evidence": "Low chance of a large error, and enough history to judge.",
  "low estimated error risk, sufficient evidence": "Low chance of a large error, and enough history to judge.",
  "high estimated risk of a > 30% error": "High chance that the prediction is more than 30% away from the true yield.",
  "high estimated error risk": "High chance of a large error.",
  "intermediate estimated risk": "The chance of a large error is neither low nor high.",
  "intermediate risk": "The chance of a large error is neither low nor high.",
  "historical evidence warns": "Past yields of this series raise a warning.",
  "historical evidence warns (claim gate)": "Past yields of this series raise a warning about the reported value.",
  "insufficient evidence (abstain)": "There is not enough history to judge, so the system does not decide.",
  "evidence pattern not supported by calibration data (abstain)": "Too few similar past cases to judge reliably, so the system does not decide.",
  "agronomic contradiction": "The value breaks a hard agronomic limit, such as the crop's maximum possible yield.",
  "claimed value inside the calibrated interval, consistent with history": "The reported value lies inside the expected range and fits past yields.",
  "claimed value outside the calibrated interval": "The reported value lies outside the expected range.",
  "claimed value far outside the calibrated interval": "The reported value is far outside the expected range.",
  "claimed value has an elevated error risk": "The reported value is inside the range, but its risk score is too high to accept.",
};
const TITLES = {
  prediction: { ACCEPT: "The prediction can be used", REVIEW: "The prediction needs a person to check it", FLAG: "The prediction should not be used" },
  submitted: { ACCEPT: "The reported yield looks right", REVIEW: "The reported yield needs a person to check it", FLAG: "The reported yield looks wrong" },
};
const PERIOD_SHORT = { training: "training year", development: "development year", test: "test year", independent: "independent test" };

const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d);
const agYear = (y) => `${y}-${String(y + 1).slice(-2)}`;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) {
    let msg = `Request failed (${res.status}).`;
    try { const j = await res.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : j.detail.map((d) => d.msg).join(" "); } catch (_) { /* ignore */ }
    throw new Error(msg);
  }
  return res.json();
}

/* ------------------------------------------------------------ form */
function setOptions(select, values, labelFn = (v) => v, keep) {
  const prev = keep ?? select.value;
  select.innerHTML = values.map((v) => `<option value="${esc(v)}">${esc(labelFn(v))}</option>`).join("");
  if (values.map(String).includes(String(prev))) select.value = prev;
}

function seriesFor(st, cr, se) {
  return state.options.series.find((s) => s.state === st && s.crop === cr && s.season === se);
}

function refreshCrops(keep) {
  const st = $("state").value;
  const crops = [...new Set(state.options.series.filter((s) => s.state === st).map((s) => s.crop))].sort();
  setOptions($("crop"), crops, undefined, keep?.crop);
  refreshSeasons(keep);
}
function refreshSeasons(keep) {
  const st = $("state").value, cr = $("crop").value;
  const seasons = state.options.series.filter((s) => s.state === st && s.crop === cr).map((s) => s.season).sort();
  setOptions($("season"), seasons, undefined, keep?.season);
  refreshYears(keep);
}
async function refreshYears(keep) {
  const s = seriesFor($("state").value, $("crop").value, $("season").value);
  if (!s) return;
  const key = `${s.state}|${s.crop}|${s.season}`;
  if (!state.series[key]) state.series[key] = await api(`/api/series?state=${encodeURIComponent(s.state)}&crop=${encodeURIComponent(s.crop)}&season=${encodeURIComponent(s.season)}`);
  const period = Object.fromEntries(state.series[key].map((r) => [r.year, r.period]));
  const years = [...s.years].reverse();
  setOptions($("year"), years, (y) => `${agYear(y)}  (${PERIOD_SHORT[period[y]] || ""})`, keep?.year ?? (years.includes(2020) ? 2020 : years[0]));
  updateHints();
}
function updateHints() {
  const s = seriesFor($("state").value, $("crop").value, $("season").value);
  const y = Number($("year").value);
  const rows = s ? state.series[`${s.state}|${s.crop}|${s.season}`] || [] : [];
  const rec = rows.find((r) => r.year === y);
  const p = rec?.period;
  $("period-hint").textContent = p ? state.options.periods[p] : "";
  $("official-hint").textContent = rec ? `The official figure for this record is ${fmt(rec.yield_t_ha, 3)} t/ha.` : "";
}
function mode() { return document.querySelector('input[name="mode"]:checked').value; }

/* ------------------------------------------------------------ run a check */
async function runCheck(req) {
  const btn = $("run");
  $("form-error").hidden = true;
  btn.disabled = true; btn.textContent = "Checking…";
  $("result").classList.add("loading");
  try {
    const out = await api("/api/check", { method: "POST", body: JSON.stringify(req) });
    render(out);
    loadHistory();
  } catch (e) {
    $("form-error").textContent = e.message;
    $("form-error").hidden = false;
  } finally {
    btn.disabled = false; btn.textContent = "Run check";
    $("result").classList.remove("loading");
  }
}

function formRequest() {
  const req = { state: $("state").value, crop: $("crop").value, season: $("season").value, year: Number($("year").value) };
  if (mode() === "submitted") {
    const v = parseFloat($("submitted").value);
    if (!(v > 0)) throw new Error("Enter the reported yield in tonnes per hectare, for example 4.85.");
    req.submitted_yield = v;
  }
  return req;
}

async function applyRequest(req) {
  $("state").value = req.state;
  refreshCrops({ crop: req.crop, season: req.season, year: req.year });
  await refreshYears({ year: req.year });
  const isSub = req.submitted_yield !== undefined && req.submitted_yield !== null;
  document.querySelector(`input[name="mode"][value="${isSub ? "submitted" : "prediction"}"]`).checked = true;
  $("submitted-field").hidden = !isSub;
  $("submitted").value = isSub ? req.submitted_yield : "";
  updateHints();
}

/* ------------------------------------------------------------ render */
function render(o) {
  state.last = o;
  $("empty").hidden = true;
  $("result").hidden = false;
  const d = o.decision, r = o.record;

  const v = $("verdict");
  v.className = `panel verdict ${d.toLowerCase()}`;
  $("verdict-word").textContent = d;
  $("verdict-title").textContent = TITLES[o.mode][d];
  $("verdict-summary").textContent = o.summary;
  const reason = REASONS[o.reason] || (o.reason.charAt(0).toUpperCase() + o.reason.slice(1) + ".");
  $("verdict-reason").innerHTML = `<strong>Reason:</strong> ${esc(reason)} <span class="muted">${esc(r.crop)}, ${esc(r.season.toLowerCase())} season, ${esc(r.state)}, ${agYear(r.year)}.</span>`;

  const p = o.prediction;
  const riskVal = o.risk.value === null ? "–" : o.risk.is_probability ? `${fmt(100 * o.risk.value, 1)}%` : fmt(o.risk.value, 3);
  const riskSub = o.mode === "submitted" ? "plausibility score, not a probability" : o.risk.is_probability ? "chance of a >30% error" : "risk score (too few similar cases to give a probability)";
  const errSub = o.official_error_pct !== null ? `prediction is ${fmt(o.official_error_pct, 1)}% away` : (o.mode === "submitted" && r.official_yield ? "official figure for comparison" : "not yet published");
  const cells = [
    ["Predicted yield", `${fmt(p.yield)} <small>t/ha</small>`, "M6-H model"],
    ["Expected range (80%)", `${fmt(p.low)}–${fmt(p.high)}`, p.interval_calibrated ? "t/ha" : "t/ha, not calibrated (short history)"],
    o.mode === "submitted"
      ? ["Reported yield", `${fmt(o.submitted_yield)} <small>t/ha</small>`, r.official_yield !== null ? `official: ${fmt(r.official_yield)} t/ha` : ""]
      : ["Official yield", `${fmt(r.official_yield)} <small>t/ha</small>`, errSub],
    ["Risk", riskVal, riskSub],
  ];
  $("figures").innerHTML = cells.map(([l, val, s]) => `<div class="figure"><div class="label">${l}</div><div class="value">${val}</div><div class="sub">${esc(s)}</div></div>`).join("");

  drawChart(o);

  $("evidence").innerHTML = o.evidence.map((a) => `
    <div class="agent"><h3>${esc(a.agent)}</h3>
      ${a.items.length ? `<ul>${a.items.map((e) => `<li><span class="sev ${esc(e.severity)}">${esc(e.severity)}</span><span>${esc(e.message)}</span></li>`).join("")}</ul>`
        : `<p class="none">${esc(a.note)}</p>`}
    </div>`).join("");

  const det = [
    ["Area", r.area_ha ? `${Math.round(r.area_ha).toLocaleString("en-IN")} ha` : "–"],
    ["Production", r.production_t ? `${Math.round(r.production_t).toLocaleString("en-IN")} t` : "–"],
    ["Earlier records", r.earlier_records],
    ["Period", r.period_label || "–"],
    ["Source", r.source || "–"],
    ["Evidence sufficient", o.sufficient_evidence ? "Yes" : "No"],
  ];
  $("details").innerHTML = det.map(([k, val]) => `<div><dt>${k}</dt><dd>${esc(val)}</dd></div>`).join("");
  const saved = o.check_id ? ` Saved in the database as check ${o.check_id}.` : "";
  $("meta").textContent = `PRAMANA model v${o.model_version}.${o.elapsed_ms ? ` Checked in ${Math.round(o.elapsed_ms)} ms.` : ""}${saved}`;
  if (window.innerWidth < 920) $("verdict").scrollIntoView({ behavior: "smooth", block: "start" });
}

function drawChart(o) {
  const rows = (o.series || []).filter((x) => x.yield_t_ha !== null);
  const r = o.record, p = o.prediction;
  const W = 720, H = 280, m = { l: 46, r: 16, t: 14, b: 30 };
  const years = rows.map((x) => x.year);
  const x0 = Math.min(...years, r.year), x1 = Math.max(...years, r.year);
  const vals = rows.map((x) => x.yield_t_ha).concat([p.low, p.high, p.yield]);
  if (o.submitted_yield) vals.push(o.submitted_yield);
  let y0 = Math.min(...vals), y1 = Math.max(...vals);
  const pad = (y1 - y0) * 0.12 || 0.5; y0 = Math.max(0, y0 - pad); y1 = y1 + pad;
  const X = (y) => m.l + ((y - x0) / Math.max(1, x1 - x0)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const raw = (y1 - y0) / 5, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((k) => k >= raw);
  const dec = step < 1 ? (step < 0.25 ? 2 : 1) : 0;
  let g = "";
  for (let v = Math.ceil(y0 / step) * step; v <= y1 + 1e-9; v += step) {
    g += `<g class="grid"><line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/></g><g class="axis"><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(dec)}</text></g>`;
  }
  const every = x1 - x0 > 16 ? 4 : 2;
  for (let y = x0; y <= x1; y++) if (y === r.year || ((y - x0) % every === 0 && Math.abs(y - r.year) > 1))
    g += `<g class="axis"><text x="${X(y)}" y="${H - 10}" text-anchor="middle" ${y === r.year ? 'font-weight="700" fill="#15231c"' : ""}>${y}</text></g>`;
  g += `<rect x="${X(r.year) - 9}" y="${m.t}" width="18" height="${H - m.t - m.b}" fill="#1f5a43" opacity="0.07" rx="3"/>`;
  const pts = rows.map((x) => `${X(x.year)},${Y(x.yield_t_ha)}`).join(" ");
  g += `<polyline points="${pts}" fill="none" stroke="#8aa597" stroke-width="2"/>`;
  rows.forEach((x) => {
    if (x.year === r.year) return;
    g += `<circle cx="${X(x.year)}" cy="${Y(x.yield_t_ha)}" r="3.2" fill="#8aa597"><title>${agYear(x.year)}: ${fmt(x.yield_t_ha, 3)} t/ha (official)</title></circle>`;
  });
  const cx = X(r.year);
  g += `<line x1="${cx}" x2="${cx}" y1="${Y(p.low)}" y2="${Y(p.high)}" stroke="#1f5a43" stroke-width="5" opacity="0.45" stroke-linecap="round"><title>80% range: ${fmt(p.low)} to ${fmt(p.high)} t/ha</title></line>`;
  g += `<circle cx="${cx}" cy="${Y(p.yield)}" r="6" fill="#1f5a43"><title>Prediction: ${fmt(p.yield, 3)} t/ha</title></circle>`;
  if (r.official_yield !== null) g += `<circle cx="${cx + 14}" cy="${Y(r.official_yield)}" r="5.5" fill="#fff" stroke="#15231c" stroke-width="2"><title>Official: ${fmt(r.official_yield, 3)} t/ha</title></circle>`;
  if (o.submitted_yield) {
    const sy = Y(o.submitted_yield), sx = cx - 14;
    g += `<rect x="${sx - 5.5}" y="${sy - 5.5}" width="11" height="11" fill="#c98a12" transform="rotate(45 ${sx} ${sy})"><title>Reported: ${fmt(o.submitted_yield, 3)} t/ha</title></rect>`;
  }
  $("chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Official yields by year with the prediction for ${agYear(r.year)}">${g}</svg>`;
  $("chart-caption").textContent = `${r.crop}, ${r.season.toLowerCase()} season, ${r.state} (t/ha)`;
  $("legend").innerHTML = `<span><i class="key line"></i>Official yields</span><span><i class="key pred"></i>Prediction</span><span><i class="key range"></i>80% range</span>${r.official_yield !== null ? '<span><i class="key official"></i>Official yield, checked year</span>' : ""}${o.submitted_yield ? '<span><i class="key reported"></i>Reported yield</span>' : ""}`;
}

/* ------------------------------------------------------------ history */
async function loadHistory() {
  try {
    const rows = await api("/api/checks?limit=15");
    const body = $("history-body");
    if (!rows.length) { body.innerHTML = '<tr><td colspan="6" class="muted">No checks stored yet.</td></tr>'; return; }
    body.innerHTML = rows.map((c) => {
      const when = new Date(c.created_at).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
      const value = c.mode === "submitted" ? c.submitted_yield : c.predicted_yield;
      return `<tr class="clickable" tabindex="0" data-id="${c.id}"><td>${esc(when)}</td><td>${esc(c.crop)}, ${esc(c.season)}, ${esc(c.state)}, ${agYear(c.year)}</td>
        <td>${c.mode === "submitted" ? "Reported yield" : "Prediction"}</td><td class="num">${fmt(value)}</td><td class="num">${fmt(c.official_yield)}</td>
        <td><span class="tag ${esc(c.decision)}">${esc(c.decision)}</span></td></tr>`;
    }).join("");
    body.querySelectorAll("tr.clickable").forEach((tr) => {
      const open = async () => { const o = await api(`/api/checks/${tr.dataset.id}`); render(o); applyRequest({ ...o.record, submitted_yield: o.submitted_yield }); window.scrollTo({ top: 0, behavior: "smooth" }); };
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
    });
  } catch (_) { /* history is optional */ }
}

/* ------------------------------------------------------------ start */
async function init() {
  try {
    const h = await api("/api/health");
    $("status").classList.add("ok");
    $("status-text").textContent = `Model v${h.model_version} ready. Database connected (${h.database.records.toLocaleString("en-IN")} records).`;
  } catch (_) {
    $("status").classList.add("down");
    $("status-text").textContent = "The server is not reachable.";
  }
  state.options = await api("/api/options");
  setOptions($("state"), state.options.states, undefined, "Punjab");
  refreshCrops({ crop: "Wheat", season: "Rabi", year: 2020 });

  $("state").addEventListener("change", () => refreshCrops());
  $("crop").addEventListener("change", () => refreshSeasons());
  $("season").addEventListener("change", () => refreshYears());
  $("year").addEventListener("change", updateHints);
  document.querySelectorAll('input[name="mode"]').forEach((r) => r.addEventListener("change", () => {
    $("submitted-field").hidden = mode() !== "submitted";
    if (mode() === "submitted") $("submitted").focus();
  }));
  $("check-form").addEventListener("submit", (e) => {
    e.preventDefault();
    try { runCheck(formRequest()); } catch (err) { $("form-error").textContent = err.message; $("form-error").hidden = false; }
  });

  state.examples = await api("/api/examples");
  $("examples").innerHTML = state.examples.map((ex, i) => `<button type="button" class="example" data-i="${i}"><b>${esc(ex.title)}</b><span>${esc(ex.note)}${ex.request.submitted_yield ? ` (${ex.request.submitted_yield} t/ha)` : ""}</span></button>`).join("");
  $("examples").querySelectorAll(".example").forEach((b) => b.addEventListener("click", async () => {
    const req = state.examples[Number(b.dataset.i)].request;
    await applyRequest(req);
    runCheck(req);
  }));
  loadHistory();
}

init();
