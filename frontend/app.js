// PRAMANA web app: home story, check a field, result, history, compare, results.
// Talks only to the FastAPI service in pramana/api/app.py.
import { createGlobe } from "./globe.js";
import { STRINGS } from "./i18n.js";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(+v)) ? "–" : (+v).toFixed(d);
const view = $("#view");
// write into an element only if it is still on the page (async results can arrive after navigating away)
const put = (sel, html) => { const el = $(sel); if (el) el.innerHTML = html; return el; };
const globe = createGlobe($("#globe"));

let LANG = "en";
try { LANG = localStorage.getItem("pramana-lang") || "en"; } catch (e) { /* storage unavailable */ }
const t = k => (STRINGS[LANG] && STRINGS[LANG][k]) || STRINGS.en[k] || k;

const api = {
  async get(path) { const r = await fetch(path); if (!r.ok) throw new Error(`${r.status} ${await r.text()}`); return r.json(); },
  async post(path, body) {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`); return r.json();
  },
};
const cache = {};
const once = (key, fn) => (cache[key] ??= fn().catch(e => { delete cache[key]; throw e; }));
const meta = () => once("meta", () => api.get("/api/meta"));
const results = () => once("results", () => api.get("/api/results"));
const presets = () => once("presets", () => api.get("/api/presets"));
const geo = () => once("geo", () => api.get("/app/data/india_states.json"));

const AGENTS = {
  yield_prediction: { name: "Yield Prediction", src: "3-year mean × history-dynamics correction (ridge), normalised conformal 80% interval", step: "step_yield" },
  historical: { name: "Historical Evidence", src: "Official yields of earlier years, state and districts (data.gov.in)", step: "step_historical" },
  crop_requirement: { name: "Crop Requirement", src: "FAO ECOCROP ranges, heat limits, irrigation share", step: "step_crop" },
  weather: { name: "Weather", src: "IMD rainfall and NASA POWER weather vs. the local normal", step: "step_weather" },
  soil: { name: "Soil", src: "ISRIC SoilGrids, or a field soil test", step: "step_soil" },
};
const ICON = {
  ACCEPT: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  REVIEW: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/></svg>',
  FLAG: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l9.5 17h-19z"/><path d="M12 10v4.5M12 17.4v.1"/></svg>',
};
const SEV = {
  OK: '<svg class="sev" viewBox="0 0 20 20" aria-label="passed"><circle cx="10" cy="10" r="9" fill="rgba(63,185,80,.18)"/><path d="M6 10.5l2.6 2.6L14 7.5" stroke="#3fb950" stroke-width="2" fill="none" stroke-linecap="round"/></svg>',
  INFO: '<svg class="sev" viewBox="0 0 20 20" aria-label="note"><circle cx="10" cy="10" r="9" fill="rgba(121,168,255,.18)"/><path d="M10 9v5M10 6.2v.1" stroke="#79a8ff" stroke-width="2" stroke-linecap="round"/></svg>',
  WARNING: '<svg class="sev" viewBox="0 0 20 20" aria-label="warning"><path d="M10 2l8.5 15h-17z" fill="rgba(227,179,65,.18)" stroke="#e3b341" stroke-width="1.2"/><path d="M10 7.5v4.5M10 14.6v.1" stroke="#e3b341" stroke-width="2" stroke-linecap="round"/></svg>',
  CRITICAL: '<svg class="sev" viewBox="0 0 20 20" aria-label="critical"><circle cx="10" cy="10" r="9" fill="rgba(240,96,90,.18)"/><path d="M6.8 6.8l6.4 6.4M13.2 6.8l-6.4 6.4" stroke="#f0605a" stroke-width="2" stroke-linecap="round"/></svg>',
};
const decWord = d => t(d === "ACCEPT" ? "accept" : d === "REVIEW" ? "review" : "flag");
const badge = d => `<span class="badge ${esc(d)}">${ICON[d] || ""}${esc(decWord(d))}</span>`;
const when = iso => { try { return new Date(iso).toLocaleString(LANG === "kn" ? "kn-IN" : "en-IN", { dateStyle: "medium", timeStyle: "short" }); } catch { return iso; } };

// ------------------------------------------------------------------ i18n + chrome
function applyI18n() {
  document.documentElement.lang = LANG;
  $$("[data-i18n]").forEach(el => { el.textContent = t(el.dataset.i18n); });
}
$("#lang-btn").addEventListener("click", () => {
  LANG = LANG === "en" ? "kn" : "en";
  try { localStorage.setItem("pramana-lang", LANG); } catch (e) { /* ignore */ }
  applyI18n(); route();
});

// ------------------------------------------------------------------ router
const routes = [
  [/^#?\/?$/, home], [/^#\/check$/, check], [/^#\/run\/([a-z0-9]+)$/, runPage], [/^#\/history$/, history],
  [/^#\/compare\/([a-z0-9]+)\/([a-z0-9]+)$/, compare], [/^#\/results$/, resultsPage],
];
let sectionObserver = null;
function route() {
  const h = location.hash || "#/";
  if (sectionObserver) { sectionObserver.disconnect(); sectionObserver = null; }
  $(".placename")?.remove();
  $$(".top nav a").forEach(a => { if (h.startsWith(a.getAttribute("href"))) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  for (const [re, fn] of routes) {
    const m = h.match(re);
    if (m) { window.scrollTo(0, 0); fn(...m.slice(1)); view.focus({ preventScroll: true }); return; }
  }
  home();
}
window.addEventListener("hashchange", route);
function solid(on) { document.body.classList.toggle("solid", on); }
function showError(e, host = view) { host.innerHTML = `<div class="page"><p class="error">${esc(e.message || e)}</p></div>`; }

// ------------------------------------------------------------------ HOME
const METHOD_STYLE = {
  "PRAMANA (full)": { label: "PRAMANA", color: "#f3c66b" },
  "Historical range only": { label: "History only", color: "#79a8ff" },
  "Agronomic rules only (crop requirements)": { label: "Crop rules only", color: "#e07b53" },
  "Conformal interval only (CQR)": { label: "Conformal interval", color: "#b392f0" },
  "Anomaly detection only (Isolation Forest)": { label: "Isolation Forest", color: "#56d4c3" },
  "Uncertainty only (interval width)": { label: "Interval width", color: "#8b949e" },
};
const METHOD_NOTE = {
  "PRAMANA (full)": "Catches the most: four agents and the engine together.",
  "Historical range only": "Good at numbers out of line with the past; blind to impossible weather or soil.",
  "Agronomic rules only (crop requirements)": "Catches crops in impossible conditions; blind to unit errors in ordinary ranges.",
  "Conformal interval only (CQR)": "Catches numbers outside the model's own range; cannot see wrong inputs.",
  "Anomaly detection only (Isolation Forest)": "Unusual is not the same as wrong: it catches very little.",
  "Uncertainty only (interval width)": "Knows when the model is unsure, not when the inputs disagree.",
};

async function home() {
  solid(false);
  globe.release();
  view.innerHTML = `
  <div class="story">
    <section class="hero" data-globe='{"x":0,"y":-0.74,"scale":1.55}'>
      <p class="label" style="text-align:center">${esc(t("hero_kicker"))}</p>
      <h1>PRAMANA</h1>
      <p class="acro"><b>P</b>redictive <b>R</b>easoning with <b>A</b>gronomic <b>M</b>ulti-<b>A</b>gent <b>N</b>umerical <b>A</b>ssessment</p>
      <p class="lead">${esc(t("hero_lead"))}</p>
      <div class="cta"><a class="btn" href="#/check">${esc(t("hero_cta"))} →</a><a class="btn ghost" href="#/results">${esc(t("hero_cta2"))}</a></div>
    </section>

    <section data-globe='{"x":-0.34,"y":0.02,"scale":1.1}'>
      <div class="right wide">
        <p class="label">${esc(t("wrong_kicker"))}</p>
        <h2>${esc(t("wrong_title"))}</h2>
        <p class="lead">${esc(t("wrong_lead"))}</p>
        <div class="panel" id="contra" style="margin-top:20px"><div class="skeleton"></div><div class="skeleton"></div></div>
        <div class="twocol">
          <div class="panel scatter" id="scatter"><div class="skeleton"></div></div>
          <div class="panel bars" id="bars"><div class="skeleton"></div></div>
        </div>
      </div>
    </section>

    <section data-globe='{"x":0.3,"y":0,"scale":1.15}'>
      <div class="left" style="max-width:640px">
        <p class="label">${esc(t("made_kicker"))}</p>
        <h2>${esc(t("made_title"))}</h2>
        <p class="lead">${esc(t("made_lead"))}</p>
        <div class="cards6">
          ${card("Yield Prediction Agent", "Estimates the yield from the season's weather, the soil and recent official harvests, with an 80% range and a check for unfamiliar inputs.", "histogram gradient boosting · conformal interval · kNN distance")}
          ${card("Historical Evidence", "Compares the number with this state's own past harvests and with what its districts usually produce.", "Theil–Sen trend · robust z · district expectation")}
          ${card("Crop Requirement", "Asks whether the crop can grow in this season and temperature, and whether the yield is physically possible.", "FAO ECOCROP · heat limits · yield ceilings")}
          ${card("Weather", "Checks that the season's weather is plausible and that the yield moves the right way under drought or heat.", "IMD rainfall · NASA POWER · counterfactual")}
          ${card("Soil", "Checks pH, fertility and moisture against the crop's needs; trusts a field soil test more than a map.", "ISRIC SoilGrids · ICAR ratings")}
          ${card("Verification Engine", "Weighs the evidence into one score. Any impossible finding means FLAG. Same inputs, same answer.", "rule-based · no AI model · calibrated on 2010–11")}
        </div>
      </div>
    </section>

    <section data-globe='{"x":0,"y":0.05,"scale":0.95,"dim":0.55}'>
      <div class="center" style="max-width:1080px">
        <p class="label">${esc(t("works_kicker"))}</p>
        <h2>${esc(t("works_title"))}</h2>
        <div class="tiles" id="tiles"><div class="skeleton"></div></div>
      </div>
    </section>

    <section data-globe='{"x":0,"y":-0.6,"scale":1.6}'>
      <div class="center">
        <p class="label">${esc(t("plan_kicker"))}</p>
        <h2>${esc(t("plan_title"))}</h2>
        <p class="lead">${esc(t("plan_lead"))}</p>
        <p class="lead" style="margin-top:14px;color:var(--ink-3)">${esc(t("plan_note"))}</p>
        <div class="cta" style="margin-top:26px;display:flex;gap:12px;justify-content:center"><a class="btn" href="#/check">${esc(t("hero_cta"))} →</a></div>
      </div>
    </section>
  </div>
  ${footer()}`;

  sectionObserver = new IntersectionObserver(entries => {
    const vis = entries.filter(e => e.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
    if (vis) globe.setLayout(JSON.parse(vis.target.dataset.globe));
  }, { threshold: [0.35, 0.6] });
  $$(".story section").forEach(s => sectionObserver.observe(s));
  globe.setLayout({ x: 0, y: -0.74, scale: 1.55 });

  fillContradiction().catch(e => { put("#contra", `<p class="error">${esc(e.message)}</p>`); });
  results().then(fillHomeResults).catch(e => { put("#scatter", `<p class="error">${esc(e.message)}</p>`); });
}
function card(title, body, tech) {
  return `<div class="card"><span class="label">${esc(title)}</span><p>${esc(body)}</p><span class="tech">${esc(tech)}</span></div>`;
}
function footer() {
  return `<footer class="footer"><span class="brand">PRAMANA</span>
    <span class="small">Ayesha Farheen · Konasani Karthik · Kumbha Sirisha · guide Mr. Vinay Kumar. Data: data.gov.in, IMD, NASA POWER, ISRIC SoilGrids, FAO ECOCROP. Earth imagery: NASA Blue Marble.</span>
    <a class="chip" href="#/check">${esc(t("nav_check"))}</a><a class="chip" href="#/history">${esc(t("nav_history"))}</a></footer>`;
}

async function fillContradiction() {
  const q = { crop: "Sorghum", state: "Uttar Pradesh", season: "Kharif", year: 2014 };
  const [c, v] = await Promise.all([
    api.get(`/api/case?${new URLSearchParams(q)}`),
    api.post("/api/verify", { ...q, candidate_yield: 1.6, save: false }),
  ]);
  const inp = c.inputs, dep = inp.rain_dep_pct, hist = v.agents.historical?.extras || {};
  const usual = hist.expected_yield_t_ha;
  put("#contra", `
    <div class="contra">
      <div><span class="label">${esc(t("rain_label"))}</span>
        <div class="big bad" style="margin-top:8px">${fmt(dep, 0)}%</div>
        <div class="meter"><i style="width:${Math.max(4, Math.min(100, 100 + dep))}%;background:var(--bad)"></i></div>
        <span class="faint mono" style="font-size:12px">${fmt(inp.rain_season_mm, 0)} mm vs. normal ${fmt(inp.rain_normal_mm, 0)} mm · IMD</span></div>
      <div><span class="label">${esc(t("claim_label"))}</span>
        <div class="big good" style="margin-top:8px">1.60 <small style="font-size:.4em">t/ha</small></div>
        <div class="meter"><i style="width:${Math.min(100, 1.6 / (usual * 2.2) * 100)}%;background:var(--ok)"></i></div>
        <span class="faint mono" style="font-size:12px">${usual ? `expected in this season ≈ ${fmt(usual)} t/ha` : ""}</span></div>
    </div>
    <p class="both">${esc(t("both"))}</p>
    <p class="muted" style="font-size:14px;margin-top:8px">PRAMANA's answer: ${badge(v.decision)} <span class="mono">score ${fmt(v.agronomic_consistency_score)}</span> — ${esc((v.reasons || [])[0] || "")}</p>`);
}

function fillHomeResults(R) {
  const fair = R.fair || [];
  const rows = Object.keys(METHOD_STYLE).map(m => fair.find(f => f.method === m)).filter(Boolean);
  // scatter: recall (unreliable flagged) vs precision of flags
  const W = 440, H = 260, L = 42, B = 34, T = 14, Rr = 14;
  const X = v => L + (W - L - Rr) * v / 100, Y = v => T + (H - T - B) * (1 - v / 100);
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Flag precision against share of unreliable predictions caught, for each method">`;
  for (let g = 0; g <= 100; g += 25) {
    svg += `<line x1="${X(g)}" x2="${X(g)}" y1="${T}" y2="${H - B}" stroke="rgba(255,255,255,.06)"/><line x1="${L}" x2="${W - Rr}" y1="${Y(g)}" y2="${Y(g)}" stroke="rgba(255,255,255,.06)"/>`;
    svg += `<text x="${X(g)}" y="${H - B + 16}" fill="#6f7a8b" font-size="11" text-anchor="middle" font-family="IBM Plex Mono">${g}</text><text x="${L - 8}" y="${Y(g) + 4}" fill="#6f7a8b" font-size="11" text-anchor="end" font-family="IBM Plex Mono">${g}</text>`;
  }
  svg += `<text x="${(L + W - Rr) / 2}" y="${H - 2}" fill="#a7b1c0" font-size="11" text-anchor="middle">unreliable predictions caught (%)</text>`;
  svg += `<text transform="translate(11 ${(T + H - B) / 2}) rotate(-90)" fill="#a7b1c0" font-size="11" text-anchor="middle">flags that were right (%)</text>`;
  rows.forEach(r => {
    const st = METHOD_STYLE[r.method], x = X(r.unreliable_flagged_pct), y = Y(r.flag_precision_pct ?? 0);
    svg += `<circle cx="${x}" cy="${y}" r="${r.method === "PRAMANA (full)" ? 7 : 5.5}" fill="${st.color}" stroke="#04060b" stroke-width="2"><title>${esc(st.label)}: caught ${fmt(r.unreliable_flagged_pct, 1)}%, flags right ${fmt(r.flag_precision_pct, 1)}%</title></circle>`;
    if (r.method === "PRAMANA (full)") svg += `<text x="${x - 10}" y="${y - 10}" fill="#f3c66b" font-size="12" text-anchor="end">PRAMANA</text>`;
  });
  svg += `</svg>`;
  put("#scatter", `<h3>${esc(t("catch_label"))}</h3><p class="sub">${esc(t("catch_q"))}</p>${svg}
    <table class="mini"><thead><tr><th>${esc(t("catch_method"))}</th><th>${esc(t("catch_caught"))}</th><th>${esc(t("catch_prec"))}</th></tr></thead><tbody>
    ${rows.map(r => `<tr class="${r.method === "PRAMANA (full)" ? "me" : ""}"><td><span class="swatch" style="background:${METHOD_STYLE[r.method].color}"></span>${esc(METHOD_STYLE[r.method].label)}</td><td>${fmt(r.unreliable_flagged_pct, 1)}%</td><td>${r.flag_precision_pct == null ? "–" : fmt(r.flag_precision_pct, 1) + "%"}</td></tr>`).join("")}
    </tbody></table>
    <p class="faint" style="font-size:12px;margin-top:10px">Test years 2012–2014: ${(R.by_scenario || []).reduce((a, r) => r.scenario !== "all (pooled)" ? a + (r.n || 0) : a, 0)} cases (real, noisy and deliberately contradictory). Each method may wrongly flag at most 5% of good predictions on 2010–11.</p>`);
  put("#bars", `<h3>${esc(t("each_label"))}</h3><p class="sub">Share of deliberately contradictory cases flagged (unit errors, wrong season, impossible weather or soil, bumper claims in droughts).</p>
    ${rows.map(r => `<div class="row"><div class="head"><span>${esc(METHOD_STYLE[r.method].label)}</span><b>${fmt(r.contradictions_flagged_pct, 1)}%</b></div>
      <div class="meter"><i style="width:${r.contradictions_flagged_pct}%;background:${METHOD_STYLE[r.method].color}"></i></div>
      <p class="note">${esc(METHOD_NOTE[r.method])}</p></div>`).join("")}`);

  const models = R.models || [], pq = R.prediction || [];
  const mrow = (name) => models.find(m => m.model === name && m.split === "test") || {};
  const base = mrow("Baseline (base-paper inputs)"), full = mrow("Enhanced (PRAMANA inputs)");
  const acc = pq.find(p => p.system === "Enhanced model + PRAMANA, ACCEPTED only") || {};
  const pr = fair.find(f => f.method === "PRAMANA (full)") || {};
  put("#tiles", `
    <div class="tile"><div class="v">${fmt(full.R2_pct, 1)}%</div><div class="k">R² of PRAMANA's yield model on future years</div><div class="d">base-paper inputs: ${fmt(base.R2_pct, 1)}%</div></div>
    <div class="tile"><div class="v">${fmt(full.MAPE_pct, 1)}%</div><div class="k">average error of its estimates</div><div class="d">base-paper inputs: ${fmt(base.MAPE_pct, 1)}%</div></div>
    <div class="tile"><div class="v">${fmt(pr.contradictions_flagged_pct, 1)}%</div><div class="k">contradictory inputs caught</div><div class="d">best single check: ${fmt(Math.max(...rows.filter(r => r.method !== "PRAMANA (full)").map(r => r.contradictions_flagged_pct)), 1)}%</div></div>
    <div class="tile"><div class="v">${fmt(acc.MAPE_pct, 1)}%</div><div class="k">error of the estimates it accepts</div><div class="d">${fmt(acc.coverage_pct, 0)}% accepted · R² ${fmt(acc.R2_pct, 1)}%</div></div>`);
}

// ------------------------------------------------------------------ CHECK A FIELD
const WEATHER = [["rain_season_mm", "Season rainfall, mm", 0], ["rain_annual_mm", "Annual rainfall, mm", 0], ["t2m", "Mean temp, °C", 1],
  ["tmax", "Max temp, °C", 1], ["tmin_winter", "Winter min, °C", 1], ["rh", "Humidity, %", 0], ["gwr", "Soil wetness 0–1", 2]];
const SOIL = [["soil_ph", "pH", 1], ["soil_oc_pct", "Organic carbon, %", 2], ["soil_clay_pct", "Clay, %", 0], ["soil_sand_pct", "Sand, %", 0]];
let BASE = {};

async function check() {
  solid(false);
  globe.setLayout({ x: 0.02, y: 0, scale: 1 });
  globe.lookAtIndia();
  view.innerHTML = `<div class="check">
    <form class="panel form" id="form" autocomplete="off">
      <h3>${esc(t("your_field"))}</h3>
      <div class="field"><label for="ex">${esc(t("try_example"))}</label><select id="ex"><option value="">${esc(t("pick_example"))}</option></select></div>
      <div class="grid2">
        <div class="field full"><label for="state">${esc(t("state"))}</label><select id="state"></select></div>
        <div class="field"><label for="crop">${esc(t("crop"))}</label><select id="crop"></select></div>
        <div class="field"><label for="season">${esc(t("season"))}</label><select id="season"></select></div>
        <div class="field"><label for="year">${esc(t("year"))}</label><select id="year"></select></div>
      </div>
      <p class="faint" id="rec" style="font-size:12.5px;margin:-2px 0 10px;min-height:18px"></p>
      <div class="field"><label for="cand">${esc(t("candidate"))}</label><input id="cand" type="number" step="0.01" min="0" inputmode="decimal"><span class="hint">${esc(t("candidate_hint"))}</span></div>
      <details class="more"><summary>${esc(t("change_inputs"))}</summary>
        <p class="fieldset-label" style="margin:8px 0">${esc(t("weather"))}</p><div class="grid2">${WEATHER.map(f => inputField(f)).join("")}</div>
        <p class="fieldset-label" style="margin:8px 0">${esc(t("soil"))}</p><div class="grid2">${SOIL.map(f => inputField(f)).join("")}</div>
        <label class="tick"><input type="checkbox" id="ftest"> ${esc(t("field_test"))}</label>
      </details>
      <button class="btn wide" id="go" type="submit">${esc(t("run"))}</button>
      <p id="err" style="margin-top:10px"></p>
    </form>
    <div class="spacer"></div>
    <aside class="panel doing" id="doing" hidden><h3>${esc(t("doing"))}</h3><ol id="steps"></ol><p class="faint" id="doing-note" style="font-size:12.5px;margin-top:10px"></p></aside>
  </div>`;
  try {
    const [M, P] = await Promise.all([meta(), presets()]);
    const opt = (v, sel) => `<option value="${esc(v)}"${String(v) === String(sel) ? " selected" : ""}>${esc(v)}</option>`;
    $("#state").innerHTML = M.states.map(s => opt(s, "Punjab")).join("");
    $("#crop").innerHTML = M.crops.map(c => opt(c, "Rice")).join("");
    $("#year").innerHTML = M.years.map(y => opt(y, 2013)).join("");
    $("#ex").innerHTML += P.map(p => `<option value="${esc(p.id)}">${esc(p.label)}</option>`).join("");
    const seasons = () => {
      const have = (M.combos[$("#state").value] || {})[$("#crop").value] || [];
      const cur = $("#season").value;
      $("#season").innerHTML = (have.length ? have : M.seasons).map(s => opt(s, have.includes(cur) ? cur : have[0])).join("");
    };
    const onPlace = async () => { seasons(); await focusState(M); await loadInputs(); };
    $("#state").addEventListener("change", onPlace);
    $("#crop").addEventListener("change", onPlace);
    $("#season").addEventListener("change", loadInputs);
    $("#year").addEventListener("change", loadInputs);
    $$("#form input[data-key]").forEach(i => i.addEventListener("input", () => {
      const b = BASE[i.dataset.key];
      i.classList.toggle("edited", i.value !== "" && (b == null || Math.abs(+i.value - b) > 1e-9));
    }));
    $("#ex").addEventListener("change", async () => {
      const p = P.find(x => x.id === $("#ex").value); if (!p) return;
      const q = p.request;
      $("#state").value = q.state; $("#crop").value = q.crop; seasons(); $("#season").value = q.season; $("#year").value = q.year;
      await focusState(M); await loadInputs();
      $("#cand").value = q.candidate_yield ?? "";
      $$("#form input[data-key]").forEach(i => { if (q[i.dataset.key] !== undefined) { i.value = q[i.dataset.key]; i.classList.add("edited"); } });
      $("#ftest").checked = q.soil_source === "field_test";
      $("#rec").textContent = p.note;
    });
    $("#form").addEventListener("submit", e => { e.preventDefault(); submit(); });
    seasons(); await focusState(M); await loadInputs();
  } catch (e) { $("#err").innerHTML = `<span class="error">${esc(e.message)}</span>`; }
}
function inputField([k, label]) {
  return `<div class="field"><label for="f-${k}">${esc(label)}</label><input type="number" step="any" id="f-${k}" data-key="${k}"></div>`;
}
async function focusState(M) {
  const st = $("#state").value, loc = M.state_locations[st];
  let rings = null;
  try { rings = (await geo()).states[st] || null; } catch (e) { /* outline is optional */ }
  if (st === "Telangana") rings = null;   // the outline file predates Telangana; show the marker only
  if (loc) globe.focus(loc.lat, loc.lon, { zoom: 2.4, rings });
  let tag = $(".placename");
  if (!tag) { tag = document.createElement("div"); tag.className = "placename"; document.body.appendChild(tag); }
  tag.textContent = `${st} · ${$("#crop").value}`;
}
async function loadInputs() {
  const q = { crop: $("#crop").value, state: $("#state").value, season: $("#season").value, year: $("#year").value };
  $("#rec").textContent = "…";
  try {
    const r = await api.get(`/api/case?${new URLSearchParams(q)}`);
    BASE = r.inputs;
    [...WEATHER, ...SOIL].forEach(([k, , d]) => { const el = $(`#f-${k}`); if (!el) return; el.value = r.inputs[k] == null ? "" : (+r.inputs[k]).toFixed(d); el.classList.remove("edited"); });
    $("#rec").textContent = r.record_exists ? `Reported yield ${fmt(r.actual_yield_t_ha)} t/ha (${r.split} year)` : "No official record for this combination – inputs are estimated from the same state and season.";
  } catch (e) { $("#rec").textContent = e.message; }
}
async function submit() {
  const btn = $("#go"); btn.disabled = true; btn.textContent = t("working"); $("#err").innerHTML = "";
  const req = { crop: $("#crop").value, state: $("#state").value, season: $("#season").value, year: +$("#year").value };
  if ($("#cand").value !== "") req.candidate_yield = +$("#cand").value;
  $$("#form input[data-key]").forEach(i => { if (i.classList.contains("edited") && i.value !== "") req[i.dataset.key] = +i.value; });
  if ($("#ftest").checked) req.soil_source = "field_test";
  const keys = ["yield_prediction", "historical", "crop_requirement", "weather", "soil", "engine"];
  const label = k => t(k === "engine" ? "step_engine" : AGENTS[k].step);
  $("#doing").hidden = false;
  $("#steps").innerHTML = keys.map(k => `<li data-k="${k}"><span class="dot"></span><span>${esc(label(k))}</span><span class="ms"></span></li>`).join("");
  $("#doing-note").textContent = "";
  let i = 0;
  const tick = setInterval(() => { const li = $$("#steps li")[i]; if (li) { li.classList.add("on"); } i = Math.min(i + 1, keys.length - 1); }, 260);
  try {
    const r = await api.post("/api/verify", req);
    clearInterval(tick);
    $$("#steps li").forEach(li => {
      li.classList.remove("on"); li.classList.add("done");
      const ms = li.dataset.k === "engine" ? null : r.timings_ms?.[li.dataset.k];
      li.querySelector(".ms").textContent = ms == null ? "" : `${fmt(ms, ms < 10 ? 1 : 0)} ms`;
    });
    $("#doing-note").textContent = `Total ${fmt(r.timings_ms?.total, 0)} ms on this computer. Saved to History.`;
    setTimeout(() => { location.hash = `#/run/${r.run_id}`; }, 700);
  } catch (e) {
    clearInterval(tick);
    $("#err").innerHTML = `<span class="error">${esc(e.message)}</span>`;
    btn.disabled = false; btn.textContent = t("run");
  }
}

// ------------------------------------------------------------------ RESULT OF ONE CHECK
async function runPage(id) {
  solid(true);
  globe.setLayout({ x: 0, y: 0, scale: 1, dim: 1 });
  view.innerHTML = `<div class="page"><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div></div>`;
  let r;
  try { r = await api.get(`/api/runs/${id}`); } catch (e) { return showError(e); }
  const c = r.case, ta = r.thresholds.accept, tf = r.thresholds.flag, acs = r.agronomic_consistency_score;
  const order = ["yield_prediction", "historical", "crop_requirement", "weather", "soil"];
  view.innerHTML = `<div class="page">
    <div class="page-title"><h1>${esc(c.state)} · ${esc(c.crop)} · ${esc(c.season)} ${esc(c.year)}</h1>
      <span class="meta">${esc(r.run_id)} · ${esc(when(r.created_at))}</span></div>

    <div class="panel"><h3>${esc(t("timeline"))}</h3><div class="timeline">
      ${order.map(k => `<span><span class="swatch" style="background:${r.agents[k]?.abstained && k !== "yield_prediction" ? "var(--ink-3)" : "var(--gold)"}"></span>${esc(AGENTS[k].name)} <span class="ms">${fmt(r.timings_ms?.[k], 1)} ms</span></span>`).join("")}
      <span><span class="swatch" style="background:var(--ink)"></span>Engine <span class="ms">total ${fmt(r.timings_ms?.total, 0)} ms</span></span>
    </div></div>

    <div class="grid-2">
      <div class="panel"><h3>${esc(t("predicted"))}</h3>
        <div class="yield-big">${fmt(r.candidate_yield_t_ha)}<small>t/ha</small> ${badge(r.decision)}</div>
        <div class="facts"><span>${esc(r.candidate_source)}</span>
          ${r.candidate_source !== "PRAMANA yield model" ? `<span>${esc(t("model_est"))} <b>${fmt(r.model_prediction_t_ha)}</b></span>` : ""}
          <span>80% range <b>${fmt(r.agents.yield_prediction?.extras?.y_lo)}–${fmt(r.agents.yield_prediction?.extras?.y_hi)}</b></span>
          ${r.actual_yield_t_ha != null ? `<span>${esc(t("reported"))} <b>${fmt(r.actual_yield_t_ha)}</b></span>` : ""}</div>
        <p class="explain">${esc(r.explanation)}</p>
      </div>
      <div class="panel"><h3>${esc(t("verdict"))}</h3>
        ${r.v2 ? riskBlock(r) : ""}
        <div class="acs" style="${r.v2 ? "margin-top:18px" : ""}"><span class="v" style="${r.v2 ? "font-size:28px" : ""}">${fmt(acs)}</span><span class="muted" style="margin-left:8px">${esc(t("score"))}${r.v2 ? " (consistency, not a probability; v1 engine says " + esc(r.v1?.decision || "") + ")" : ""}</span></div>
        <div class="acsbar" style="--tf:${tf * 100}%;--ta:${ta * 100}%"><span class="pin" style="left:${acs * 100}%"></span>
          <span class="tick" style="left:${tf * 100}%">${fmt(tf)}</span></div>
        <div class="facts"><span>weighted agents <b>${fmt(r.weighted_agent_score)}</b></span><span>− uncertainty <b>${fmt(r.uncertainty_penalty)}</b></span></div>
        ${(r.missing_evidence || []).length ? `<div class="missing"><b>${esc(t("missing_title"))}</b><ul>${r.missing_evidence.map(m => `<li>${esc(m)}</li>`).join("")}</ul></div>` : ""}
        ${(r.vetoes || []).length ? `<div class="vetoes">${r.vetoes.map(v => `<div>${SEV.CRITICAL}<span>${esc(v)}</span></div>`).join("")}</div>` : ""}
        <ul class="reasons">${(r.reasons || []).map(x => `<li>${esc(x)}</li>`).join("")}</ul>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel waterfall"><h3>${esc(t("moved"))}</h3><p class="sub">${esc(t("moved_note"))}</p>${movedRows(r.what_moved || [])}</div>
      <div class="panel yl"><h3>${esc(t("where"))}</h3><div id="yl"></div><div class="legend" id="yl-legend"></div></div>
    </div>

    <div class="grid-2">
      <div class="panel"><h3>${esc(t("evidence"))}</h3>${order.map(k => agentBlock(k, r.agents[k])).join("")}</div>
      <div>
        ${districtBlock(r)}
        <div class="panel" style="margin-top:${r.district_record ? 16 : 0}px"><h3>${esc(t("provenance"))}</h3>${provBlock(r)}</div>
      </div>
    </div>
  </div>${footer()}`;
  yieldLine(r);
}
const GROUP_NAME = { weather: "Season's weather", recent_yields: "Recent official yields", district_expectation: "District expectation",
  soil: "Soil", year_trend: "Year (technology trend)" };
function movedRows(rows) {
  if (!rows.length) return `<p class="muted">Not available for this case.</p>`;
  const m = Math.max(...rows.map(x => Math.abs(x.effect_t_ha)), 1e-6);
  return rows.map(x => {
    const w = Math.abs(x.effect_t_ha) / m * 50, pos = x.effect_t_ha >= 0;
    return `<div class="row"><span>${esc(GROUP_NAME[x.group] || x.group)}</span>
      <span class="track"><span class="zero"></span><i style="${pos ? `left:50%` : `right:50%`};width:${w}%;background:${pos ? "var(--ok)" : "var(--bad)"}"></i></span>
      <span class="v ${pos ? "pos" : "neg"}">${pos ? "+" : "−"}${fmt(Math.abs(x.effect_t_ha))}</span></div>`;
  }).join("") + `<p class="faint" style="font-size:12px;margin-top:8px">t/ha versus usual values (${esc(rows[0].reference)}).</p>`;
}
function agentBlock(k, a) {
  if (!a) return "";
  const ev = a.evidence || [];
  const worst = ev.some(e => e.severity === "CRITICAL") || ev.some(e => e.severity === "WARNING");
  const score = a.score == null ? `<span class="num faint">${k === "yield_prediction" ? "penalty" : "no data"}</span>`
    : `<span class="sbar"><i style="width:${a.score * 100}%"></i></span>`;
  return `<details class="agent"${worst ? " open" : ""}><summary><span class="name">${esc(AGENTS[k].name)}<span class="src">${esc(AGENTS[k].src)}</span></span>
    ${score}<span class="num">${a.score == null ? "" : fmt(a.score)}</span></summary>
    <ul class="ev">${ev.map(e => `<li>${SEV[e.severity] || SEV.INFO}<div>${esc(e.message)}<span class="src">${e.expected ? `Expected: ${esc(e.expected)}. ` : ""}${esc(e.source || "")}</span></div></li>`).join("")}</ul></details>`;
}
function districtBlock(r) {
  const d = r.district_record;
  if (!d || !d.districts?.length) return "";
  const cat = { "record problem": "The official record itself looks doubtful", "real season event": "Most districts moved together: a real season event",
    "consistent record": "The district figures look ordinary" }[d.category] || "";
  return `<div class="panel"><h3>${esc(t("districts"))}</h3><p class="sub">${esc(cat)}${d.issue ? ": " + esc(d.issue) : ""}. Shown to check the official record; the decision does not use this year's district figures.</p>
    <div class="scroll"><table class="data"><thead><tr><th>District</th><th class="num">Area, ha</th><th class="num">Yield</th><th class="num">Own normal</th></tr></thead><tbody>
    ${d.districts.map(x => `<tr><td>${esc(x.district)}</td><td class="num">${Math.round(x.area_ha).toLocaleString("en-IN")}</td><td class="num">${fmt(x.yield_t_ha)}</td><td class="num">${x.normal_t_ha == null ? "–" : fmt(x.normal_t_ha)}</td></tr>`).join("")}
    </tbody></table></div></div>`;
}
function riskBlock(r) {
  const v = r.v2, risk = v.risk_of_large_error, ta = v.tau_accept, tf = v.tau_flag;
  const label = v.is_claim ? t("claim_score_label") : (v.risk_is_calibrated_probability === false ? t("risk_score_label") : t("risk_label"));
  return `<div class="acs"><span class="v">${fmt(100 * risk, 0)}%</span><span class="muted">${esc(label)}</span></div>
    <div class="riskbar" style="--ta:${ta * 100}%;--tf:${tf * 100}%"><span class="pin" style="left:${Math.min(100, risk * 100)}%"></span>
      <span class="tick acc" style="left:${ta * 100}%">ACCEPT ≤ ${fmt(100 * ta, 0)}%</span><span class="tick flg" style="left:${tf * 100}%">FLAG ≥ ${fmt(100 * tf, 0)}%</span></div>
    <p class="faint" style="font-size:12px;margin-top:8px">${esc(v.risk_definition)}. ${v.part_a_veto ? "A critical agronomic finding forces FLAG. " : ""}${v.sufficient_evidence ? "" : "Evidence is not sufficient to accept. "}</p>`;
}
function provBlock(r) {
  const p = r.provenance || {};
  const th = p.thresholds || {};
  const thText = th.accept_risk_at_most != null ? `ACCEPT if risk ≤ ${fmt(th.accept_risk_at_most, 3)} · FLAG if risk ≥ ${fmt(th.flag_risk_at_least, 3)}`
    : `ACCEPT ≥ ${fmt(th.accept, 3)} · FLAG < ${fmt(th.flag, 3)}`;
  const items = [["Model", `${p.model_file || ""} · v${p.model_version || r.model_version || "1.0"} · sha256 ${p.model_sha256 || "–"}`],
    ["Predictor", p.predictor || ""], ["Configuration", `sha256 ${p.config_sha256 || "–"}`],
    ["Dataset", `sha256 ${p.dataset_sha256 || "–"}`], ["Thresholds", thText],
    ["Calibrated on", p.calibrated_on], ["ACS weights", Object.entries(p.acs_weights || p.weights || {}).map(([k, v]) => `${k} ${v}`).join(" · ")],
    ["Units", Object.entries(r.units || {}).slice(0, 6).map(([k, v]) => `${k}: ${v}`).join(" · ")],
    ["Data caveats", (p.data_caveats || []).join(" | ")],
    ["Python / scikit-learn", `${p.python || ""} / ${p.scikit_learn || ""}`], ["Raw data", p.raw_data]];
  return `<ul class="prov">${items.map(([k, v]) => `<li><span>${esc(k)}</span><b>${esc(v)}</b></li>`).join("")}</ul>
    <p class="faint" style="font-size:12.5px;margin-top:10px"><b style="color:var(--ink-2)">${esc(t("same_answer"))}.</b> ${esc(p.deterministic || "")}</p>`;
}
function yieldLine(r) {
  const h = r.agents.historical?.extras || {}, y = r.agents.yield_prediction?.extras || {};
  const cand = r.candidate_yield_t_ha, model = r.model_prediction_t_ha, act = r.actual_yield_t_ha, ceil = r.crop_ceiling_t_ha;
  const vals = [cand, model, act, h.history_max_t_ha, y.y_hi, h.expected_yield_t_ha].filter(v => v != null && isFinite(v));
  const xmax = Math.max(...vals) * 1.15, W = 560, H = 150, L = 16, R = 16, base = 98;
  const X = v => L + (W - L - R) * Math.max(0, Math.min(1, v / xmax));
  const raw = xmax / 5, p10 = Math.pow(10, Math.floor(Math.log10(raw))), step = [1, 2, 2.5, 5, 10].find(m => m * p10 >= raw) * p10;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Yield scale with the checked yield, model range, past range and reported yield">`;
  for (let v = 0; v <= xmax; v += step) s += `<line x1="${X(v)}" x2="${X(v)}" y1="30" y2="${base + 4}" stroke="rgba(255,255,255,.06)"/><text x="${X(v)}" y="${base + 20}" fill="#6f7a8b" font-size="11" text-anchor="middle" font-family="IBM Plex Mono">${+v.toFixed(2)}</text>`;
  s += `<line x1="${L}" x2="${W - R}" y1="${base}" y2="${base}" stroke="rgba(255,255,255,.2)"/><text x="${W - R}" y="${base + 36}" fill="#6f7a8b" font-size="11" text-anchor="end">t/ha</text>`;
  if (h.history_min_t_ha != null) s += `<rect x="${X(h.history_min_t_ha)}" y="${base - 20}" width="${Math.max(2, X(h.history_max_t_ha) - X(h.history_min_t_ha))}" height="12" rx="2" fill="rgba(243,198,107,.25)"><title>Past reported range ${fmt(h.history_min_t_ha)}–${fmt(h.history_max_t_ha)} t/ha</title></rect>`;
  if (y.y_lo != null) s += `<rect x="${X(y.y_lo)}" y="${base - 38}" width="${Math.max(2, X(y.y_hi) - X(y.y_lo))}" height="12" rx="2" fill="rgba(121,168,255,.35)"><title>Model's 80% range ${fmt(y.y_lo)}–${fmt(y.y_hi)} t/ha</title></rect>`;
  if (h.expected_yield_t_ha != null) s += `<line x1="${X(h.expected_yield_t_ha)}" x2="${X(h.expected_yield_t_ha)}" y1="${base - 24}" y2="${base}" stroke="#a7b1c0" stroke-width="2"><title>Historical expectation ${fmt(h.expected_yield_t_ha)} t/ha</title></line>`;
  if (ceil != null && ceil <= xmax) s += `<line x1="${X(ceil)}" x2="${X(ceil)}" y1="24" y2="${base}" stroke="#f0605a" stroke-width="3"/><text x="${X(ceil) - 6}" y="22" fill="#f0605a" font-size="11" text-anchor="end">crop ceiling ${ceil}</text>`;
  if (act != null) s += `<circle cx="${X(act)}" cy="${base}" r="6.5" fill="#04060b" stroke="#e7ecf3" stroke-width="2.5"><title>Reported yield ${fmt(act)} t/ha</title></circle>`;
  if (model != null && Math.abs(model - cand) > 1e-6) s += `<circle cx="${X(model)}" cy="${base}" r="5.5" fill="#79a8ff" stroke="#04060b" stroke-width="2"><title>Model estimate ${fmt(model)} t/ha</title></circle>`;
  const col = r.decision === "ACCEPT" ? "#3fb950" : r.decision === "REVIEW" ? "#e3b341" : "#f0605a", cx = X(cand);
  s += `<path d="M${cx} ${base - 11} L${cx + 10} ${base} L${cx} ${base + 11} L${cx - 10} ${base} Z" fill="${col}" stroke="#04060b" stroke-width="2"><title>Checked yield ${fmt(cand)} t/ha</title></path>`;
  s += `<text x="${cx}" y="${base - 46}" fill="#e7ecf3" font-size="12.5" font-weight="600" text-anchor="${cx > W - 90 ? "end" : cx < 90 ? "start" : "middle"}">${fmt(cand)} t/ha${cand > xmax ? " →" : ""}</text></svg>`;
  $("#yl").innerHTML = s;
  const leg = [[`<i style="width:10px;height:10px;background:${col};transform:rotate(45deg)"></i>`, "checked yield"]];
  if (model != null && Math.abs(model - cand) > 1e-6) leg.push([`<i style="width:10px;height:10px;border-radius:50%;background:#79a8ff"></i>`, "model estimate"]);
  if (y.y_lo != null) leg.push([`<i style="width:18px;height:9px;background:rgba(121,168,255,.35)"></i>`, "model's 80% range"]);
  if (h.history_min_t_ha != null) leg.push([`<i style="width:18px;height:9px;background:rgba(243,198,107,.25)"></i>`, "past reported range"]);
  if (h.expected_yield_t_ha != null) leg.push([`<i style="width:2px;height:12px;background:#a7b1c0"></i>`, "historical expectation"]);
  if (act != null) leg.push([`<i style="width:10px;height:10px;border-radius:50%;border:2px solid #e7ecf3"></i>`, "reported yield"]);
  $("#yl-legend").innerHTML = leg.map(([i, l]) => `<span>${i}${esc(l)}</span>`).join("");
}

// ------------------------------------------------------------------ HISTORY
async function history() {
  solid(true);
  globe.setLayout({ x: 0, y: 0, scale: 1, dim: 1 });
  const M = await meta().catch(() => ({ crops: [], states: [] }));
  const sel = (id, label, opts) => `<div class="field"><label for="${id}">${esc(label)}</label><select id="${id}"><option value="">${esc(t("any"))}</option>${opts.map(o => `<option>${esc(o)}</option>`).join("")}</select></div>`;
  view.innerHTML = `<div class="page"><div class="page-title"><h1>${esc(t("history"))}</h1></div>
    <div class="panel"><div class="filters">${sel("fd", t("decision"), ["ACCEPT", "REVIEW", "FLAG"])}${sel("fc", t("crop"), M.crops)}${sel("fs", t("state"), M.states)}
      <div class="field"><label for="fo">${esc(t("sort"))}</label><select id="fo"><option value="newest">${esc(t("newest"))}</option><option value="oldest">${esc(t("oldest"))}</option></select></div></div></div>
    <div class="panel" style="margin-top:14px"><div class="bar-compare"><span id="sel-note">${esc(t("compare_hint"))}</span>
      <button class="btn" id="cmp" disabled style="min-height:34px;padding:7px 12px">${esc(t("compare"))}</button><button class="btn ghost" id="clr" style="min-height:34px;padding:7px 12px">${esc(t("clear"))}</button></div>
      <div class="scroll" id="tbl"><div class="skeleton"></div></div></div></div>${footer()}`;
  const picked = new Set();
  const load = async () => {
    const q = new URLSearchParams({ sort: $("#fo").value });
    if ($("#fd").value) q.set("decision", $("#fd").value);
    if ($("#fc").value) q.set("crop", $("#fc").value);
    if ($("#fs").value) q.set("state", $("#fs").value);
    let rows;
    try { rows = await api.get(`/api/runs?${q}`); } catch (e) { put("#tbl", `<p class="error">${esc(e.message)}</p>`); return; }
    if (!rows.length) { put("#tbl", `<p class="empty">${esc(t("no_runs"))} <a href="#/check">${esc(t("nav_check"))} →</a></p>`); return; }
    put("#tbl", `<table class="data"><thead><tr><th></th><th>Run</th><th>When</th><th>Case</th><th class="num">Checked t/ha</th><th>Source</th><th>Decision</th><th class="num">Score</th><th class="num">Reported</th><th>Changed inputs</th></tr></thead><tbody>
      ${rows.map(r => `<tr><td><input type="checkbox" data-id="${esc(r.run_id)}" aria-label="Select run ${esc(r.run_id)}"${picked.has(r.run_id) ? " checked" : ""}></td>
        <td class="mono"><a href="#/run/${esc(r.run_id)}">${esc(r.run_id.slice(0, 8))}</a></td><td>${esc(when(r.created_at))}</td>
        <td><a href="#/run/${esc(r.run_id)}">${esc(r.state)} · ${esc(r.crop)} · ${esc(r.season)} ${esc(r.year)}</a></td>
        <td class="num">${fmt(r.candidate_t_ha)}</td><td class="faint">${r.candidate_source === "user supplied" ? "entered" : "model"}</td>
        <td>${badge(r.decision)}</td><td class="num mono">${fmt(r.acs)}</td><td class="num">${r.reported_t_ha == null ? "–" : fmt(r.reported_t_ha)}</td>
        <td class="faint mono" style="font-size:12px">${esc((r.edited_inputs || []).join(", ") || "–")}</td></tr>`).join("")}</tbody></table>`);
    $$("#tbl input[type=checkbox]").forEach(cb => cb.addEventListener("change", () => {
      if (cb.checked) { picked.add(cb.dataset.id); if (picked.size > 2) { const first = [...picked][0]; picked.delete(first); const o = $(`#tbl input[data-id="${first}"]`); if (o) o.checked = false; } }
      else picked.delete(cb.dataset.id);
      $("#cmp").disabled = picked.size !== 2;
      $("#sel-note").textContent = picked.size ? [...picked].map(x => x.slice(0, 8)).join(" vs ") : t("compare_hint");
    }));
  };
  ["#fd", "#fc", "#fs", "#fo"].forEach(s => $(s).addEventListener("change", load));
  $("#cmp").addEventListener("click", () => { const [a, b] = [...picked]; location.hash = `#/compare/${a}/${b}`; });
  $("#clr").addEventListener("click", () => { picked.clear(); $("#cmp").disabled = true; $("#sel-note").textContent = t("compare_hint"); $$("#tbl input[type=checkbox]").forEach(c => { c.checked = false; }); });
  load();
}

// ------------------------------------------------------------------ COMPARE
async function compare(a, b) {
  solid(true);
  globe.setLayout({ x: 0, y: 0, scale: 1, dim: 1 });
  view.innerHTML = `<div class="page"><div class="skeleton"></div></div>`;
  let A, B;
  try { [A, B] = await Promise.all([api.get(`/api/runs/${a}`), api.get(`/api/runs/${b}`)]); } catch (e) { return showError(e); }
  const same = ["crop", "state", "season", "year"].every(k => A.case[k] === B.case[k]);
  const side = (r, tag) => `<div class="panel"><h3>${tag} · ${esc(r.case.state)} · ${esc(r.case.crop)} · ${esc(r.case.season)} ${esc(r.case.year)}</h3>
    <p class="mono faint" style="font-size:12px"><a href="#/run/${esc(r.run_id)}">${esc(r.run_id)}</a> · ${esc(when(r.created_at))}</p>
    <div class="yield-big" style="margin-top:10px">${fmt(r.candidate_yield_t_ha)}<small>t/ha</small> ${badge(r.decision)}</div>
    <div class="facts"><span>${esc(r.candidate_source)}</span><span>${esc(t("score"))} <b>${fmt(r.agronomic_consistency_score)}</b></span><span>${fmt(r.timings_ms?.total, 0)} ms</span></div>
    <p class="explain" style="font-size:14px">${esc(r.explanation)}</p></div>`;
  const agents = ["historical", "crop_requirement", "weather", "soil"];
  const inputs = ["rain_season_mm", "rain_dep_pct", "t2m", "tmax", "tmin_winter", "rh", "gwr", "soil_ph", "soil_oc_pct", "y_pred"];
  const diff = inputs.filter(k => A.case[k] != null && B.case[k] != null && Math.abs(A.case[k] - B.case[k]) > 1e-6);
  const d = (x, y, dd = 2) => { const v = y - x; return `<span class="${v >= 0 ? "pos" : "neg"}">${v >= 0 ? "+" : "−"}${fmt(Math.abs(v), dd)}</span>`; };
  view.innerHTML = `<div class="page"><div class="page-title"><h1>${esc(t("comparison"))}</h1>
      <span class="meta">${same ? "same field, two checks" : "different fields"}</span></div>
    <div class="grid-2" style="margin-top:0">${side(A, "A")}${side(B, "B")}</div>
    <div class="panel" style="margin-top:16px"><h3>Difference (B − A)</h3>
      <div class="facts" style="font-size:15px"><span>checked yield ${d(A.candidate_yield_t_ha, B.candidate_yield_t_ha)} t/ha</span>
      <span>score ${d(A.agronomic_consistency_score, B.agronomic_consistency_score, 3)}</span>
      <span>decision <b>${esc(A.decision)} → ${esc(B.decision)}</b></span></div>
      <table class="data" style="margin-top:10px"><thead><tr><th>Agent</th><th class="num">A</th><th class="num">B</th><th class="num">B − A</th></tr></thead><tbody>
      ${agents.map(k => { const x = A.agents[k]?.score, y = B.agents[k]?.score; return `<tr><td>${esc(AGENTS[k].name)}</td><td class="num">${fmt(x)}</td><td class="num">${fmt(y)}</td><td class="num">${x == null || y == null ? "–" : d(x, y)}</td></tr>`; }).join("")}
      </tbody></table>
      ${diff.length ? `<p class="sub" style="margin-top:14px">Inputs that differ</p><table class="data"><thead><tr><th>Input</th><th class="num">A</th><th class="num">B</th></tr></thead><tbody>
        ${diff.map(k => `<tr><td class="mono">${esc(k === "y_pred" ? "checked yield" : k)}</td><td class="num">${fmt(A.case[k])}</td><td class="num">${fmt(B.case[k])}</td></tr>`).join("")}</tbody></table>` : ""}
    </div></div>${footer()}`;
}

// ------------------------------------------------------------------ RESULTS
async function resultsPage() {
  solid(true);
  globe.setLayout({ x: 0, y: 0, scale: 1, dim: 1 });
  view.innerHTML = `<div class="page"><div class="skeleton"></div></div>`;
  let R;
  try { R = await results(); } catch (e) { return showError(e); }
  const fair = R.fair || [];
  const rowsFair = fair.map(f => `<tr class="${f.method === "PRAMANA (full)" ? "me" : ""}"><td>${esc(f.method)}</td><td class="num">${fmt(f.contradictions_flagged_pct, 1)}%</td><td class="num">${fmt(f.unreliable_flagged_pct, 1)}%</td><td class="num">${fmt(f.false_rejection_pct, 1)}%</td><td class="num">${fmt(f.accepted_unreliable_pct, 1)}%</td><td class="num">${fmt(f.auroc_all_pct, 1)}%</td></tr>`).join("");
  const models = (R.models || []).filter(m => m.split === "test").map(m => `<tr><td>${esc(m.model)}</td><td class="num">${fmt(m.R2_pct, 1)}%</td><td class="num">${fmt(m.MAPE_pct, 1)}%</td><td class="num">${fmt(m.RMSE_t_ha, 2)}</td><td class="num">${fmt(m.interval80_coverage_pct, 1)}%</td></tr>`).join("");
  const figs = [["stage6_decisions_by_scenario.png", "Decisions on real, noisy and contradictory test cases (2012–2014)."],
    ["stage6_methods_comparison.png", "PRAMANA against single checks and against itself with one part removed, at equal budgets."],
    ["stage6_contradiction_types.png", "Every type of injected contradiction and how often it was flagged."],
    ["stage1_protocols.png", "The base paper reproduced, then re-tested without duplicate-row leakage."]];
  const pct = v => v == null ? "–" : `${fmt(v, 1)}%`;
  const un = R.v2_untouched_summary || {};
  const ver = (R.v2_untouched_verification || []).filter(v => !/, 20/.test(v.verifier)).map(v => `<tr class="${/v2.1/.test(v.verifier) ? "me" : ""}"><td>${esc(v.verifier)}</td><td class="num">${pct(v.AUROC_pct)}</td><td class="num">${pct(v.accept_pct)}</td><td class="num">${pct(v.review_pct)}</td><td class="num">${pct(v.flag_pct)}</td><td class="num">${pct(v.false_rejection_pct)}</td><td class="num">${pct(v.unreliable_among_accepted_pct)}</td><td class="num">${pct(v.MAPE_accepted_pct)}</td></tr>`).join("");
  const pm = (R.v2_untouched_prediction || []).filter(m => m.years === "2015-2017").map(m => `<tr class="${/M6.*frozen/.test(m.model) ? "me" : ""}"><td>${esc(m.model)}</td><td class="num">${fmt(m.R2_pct, 1)}%</td><td class="num">${fmt(m.MAPE_pct, 1)}%</td><td class="num">${fmt(m.MdAPE_pct, 1)}%</td><td class="num">${fmt(m.MALE, 3)}</td></tr>`).join("");
  const cl = (R.v2_untouched_claims || []).map(c => `<tr><td>${esc(c.group)}</td><td>${esc(c.engine)}</td><td class="num">${pct(c.accept_pct)}</td><td class="num">${pct(c.review_pct)}</td><td class="num">${pct(c.flag_pct)}</td></tr>`).join("");
  const v2html = ver ? `<div class="panel"><h3>v2.1 on untouched years 2015–2017 (${un.records || ""} official records never used for any decision)</h3>
      <p class="sub">India Data Portal APY (DES) yields, IMD rainfall to 2017; NASA POWER inputs missing for 2016–2017. Labels: reliable ≤15% error, unreliable &gt;30%.</p>
      <div class="scroll"><table class="data"><thead><tr><th>Verifier</th><th class="num">AUROC</th><th class="num">Accept</th><th class="num">Review</th><th class="num">Flag</th><th class="num">Good ones flagged</th><th class="num">Unreliable among accepted</th><th class="num">MAPE accepted</th></tr></thead><tbody>${ver}</tbody></table></div></div>
    <div class="grid-2" style="margin-top:16px"><div class="panel"><h3>Predictors, 2015–2017</h3><div class="scroll"><table class="data"><thead><tr><th>Model</th><th class="num">R²</th><th class="num">MAPE</th><th class="num">Median APE</th><th class="num">mean |log err|</th></tr></thead><tbody>${pm}</tbody></table></div>
      <p class="faint" style="font-size:12px;margin-top:8px">M6 is only slightly better than last year's yield; see reports/MODEL_COMPARISON_REPORT.md.</p></div>
      <div class="panel"><h3>Claimed yields, 2015–2017</h3><div class="scroll"><table class="data"><thead><tr><th>Candidate</th><th>Engine</th><th class="num">Accept</th><th class="num">Review</th><th class="num">Flag</th></tr></thead><tbody>${cl}</tbody></table></div></div></div>
    <h2 style="margin:32px 0 12px">v1 results (archived, test years 2012–2014)</h2>` : "";
  view.innerHTML = `<div class="page"><div class="page-title"><h1>${esc(t("nav_results"))}</h1><span class="meta">from reports/tables</span></div>
    ${v2html}
    <div class="panel"><h3>Yield models</h3><div class="scroll"><table class="data"><thead><tr><th>Model</th><th class="num">R²</th><th class="num">MAPE</th><th class="num">RMSE t/ha</th><th class="num">80% range covers</th></tr></thead><tbody>${models}</tbody></table></div></div>
    <div class="panel" style="margin-top:16px"><h3>Verification methods at the same budget</h3><div class="scroll"><table class="data"><thead><tr><th>Method</th><th class="num">Contradictions flagged</th><th class="num">Unreliable flagged</th><th class="num">Good ones flagged</th><th class="num">Unreliable among accepted</th><th class="num">AUROC</th></tr></thead><tbody>${rowsFair}</tbody></table></div></div>
    <div class="figs">${figs.map(([f, c]) => `<div class="panel"><img src="/figures/${f}" alt="${esc(c)}" loading="lazy"><p>${esc(c)}</p></div>`).join("")}</div>
  </div>${footer()}`;
}

applyI18n();
route();
