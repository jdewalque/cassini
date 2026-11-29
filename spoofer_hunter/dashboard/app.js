// Spoofer Hunter dashboard: polls the local simulation and draws it.
"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("map"), ctx = canvas.getContext("2d");
const chart = $("chart"), cctx = chart.getContext("2d");
const css = getComputedStyle(document.documentElement);
const C = (n) => css.getPropertyValue(n).trim();

let S = null;               // last state
let events = [];
let view = null;            // {x0, y0, scale} metres -> pixels
let baseImg = null, mosaicImg = null, mosaicVer = -1, mosaicLoading = false;
let mapKey = "";
let placing = null;         // "home" | "spoofer" | null
let pending = {};           // scenario edits not applied yet
const layers = {};
document.querySelectorAll("[data-layer]").forEach((el) => {
  layers[el.dataset.layer] = el.checked;
  el.addEventListener("change", () => { layers[el.dataset.layer] = el.checked; draw(); });
});

// ------------------------------------------------------------------ API
async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  return r.json();
}

async function loadMaps() {
  const maps = await api("/api/maps");
  const sel = $("map-select");
  sel.innerHTML = "";
  for (const m of maps) {
    const o = document.createElement("option");
    o.value = m.id; o.textContent = m.label; sel.appendChild(o);
  }
}

async function poll() {
  try {
    const s = await api("/api/state?since=" + events.length);
    if (s.n_events < events.length) events = [];
    events = events.concat(s.events);
    S = s;
    const key = s.map.id;
    if (key !== mapKey) {
      mapKey = key; view = null;
      baseImg = await loadImg("/api/map.png?m=" + encodeURIComponent(key) + "&r=" + Date.now());
      $("map-select").value = key;
    }
    if (s.drone.mosaic_version !== mosaicVer && !mosaicLoading) {
      mosaicLoading = true;
      const v = s.drone.mosaic_version;
      loadImg("/api/mosaic.png?v=" + v + "&r=" + Date.now()).then((im) => { mosaicImg = im; mosaicVer = v; mosaicLoading = false; });
    }
    updatePanels();
    draw();
    drawChart();
  } catch (e) { /* server restarting */ }
  setTimeout(poll, 250);
}

function loadImg(src) {
  return new Promise((res) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => res(null); i.src = src; });
}

let frameTick = 0;
setInterval(() => {
  if (!S) return;
  if (S.running || frameTick++ % 8 === 0) $("frame").src = "/api/frame.png?r=" + Date.now();
}, 300);

// ------------------------------------------------------------------ panels
const fmt = (v, d = 0, u = " m") => (v === null || v === undefined || Number.isNaN(v)) ? "-" : v.toFixed(d) + u;
let confirmShown = false;

function updatePanels() {
  const s = S, d = s.drone;
  const ph = $("phase");
  ph.textContent = d.phase + (s.done ? " ✓" : "");
  ph.className = "phase" + (d.spoofed ? " alert" : d.phase === "DONE" ? " good" : "");
  $("time").textContent = Math.floor(s.t / 60) + " min " + String(Math.floor(s.t % 60)).padStart(2, "0") + " s";
  $("battery").textContent = d.battery.toFixed(0) + " %";
  $("gnss-state").textContent = d.spoofed ? "SPOOFED" : "agrees with camera";
  $("gnss-state").style.color = d.spoofed ? C("--fake") : C("--fused");
  $("btn-run").textContent = s.running ? "Pause" : (s.done ? "Finished" : "Start");
  $("speed").value = String(s.speed);
  const m = d.match;
  $("match").textContent = !s.scenario.use_map_matching || s.scenario.naive_gps ? "off" :
    (m.ok ? (m.accepted === false ? "rejected (gate)" : "fix, score " + m.score.toFixed(2)) : (m.score ? "no fix (" + m.score.toFixed(2) + ")" : "-"));
  $("vo").textContent = d.vo_ok ? "tracking" : "lost (dead reckoning)";
  $("frames").textContent = d.frames + " / " + d.keyframes;
  $("loops").textContent = d.n_loops;
  $("note").textContent = d.cmd_note || "-";
  const ch = s.chart, n = ch.t.length;
  $("k-nav").textContent = fmt(n ? ch.err_pos[n - 1] : null, 1);
  $("k-gnss").textContent = fmt(n ? ch.err_gnss[n - 1] : null, 0);
  $("k-gnss").style.color = d.spoofed ? C("--fake") : "";
  $("k-spoof").textContent = fmt(n ? ch.err_spoof[n - 1] : null, 1);
  $("k-ell").textContent = d.est ? d.est.a.toFixed(0) + " x " + d.est.b.toFixed(0) + " m" : "-";
  $("k-closest").textContent = s.truth.closest_m != null ? Math.round(s.truth.closest_m) + " m" : "-";
  // scenario controls (do not overwrite pending edits)
  if (!pending.capture_radius_m) {
    $("capture").value = s.scenario.capture_radius; $("capture-val").textContent = (s.scenario.capture_radius / 1000).toFixed(2) + " km";
    $("capture").max = Math.round(Math.max(s.map.w, s.map.h) * 1.5);
  }
  if (!pending.min_distance_m && s.scenario.min_distance_m) {
    $("mindist").value = s.scenario.min_distance_m; $("mindist-val").textContent = Math.round(s.scenario.min_distance_m) + " m";
  }
  if (!pending.touched) {
    $("opt-match").checked = s.scenario.use_map_matching;
    $("opt-naive").checked = s.scenario.naive_gps;
    $("opt-confirm").checked = s.scenario.confirm_pass;
    $("opt-radio").checked = s.scenario.use_radio !== false;
  }
  // log
  const log = $("log");
  if (log.childElementCount !== events.length) {
    log.innerHTML = "";
    for (const e of events.slice().reverse()) {
      const li = document.createElement("li");
      li.className = e.kind;
      li.innerHTML = "<span>" + Math.round(e.t) + " s</span>";
      li.appendChild(document.createTextNode(e.msg));
      log.appendChild(li);
    }
  }
  if (d.has_confirm && !confirmShown) {
    $("confirm").src = "/api/confirm.png?r=" + Date.now();
    $("confirm-box").hidden = false; confirmShown = true;
  } else if (!d.has_confirm && confirmShown) {
    $("confirm-box").hidden = true; confirmShown = false;
  }
  const rep = d.report;
  $("report-box").hidden = !rep;
  if (rep && $("report").dataset.t !== String(rep.mission_time_s)) {
    $("report").dataset.t = String(rep.mission_time_s);
    const g = s.map.geo;
    const ll = g && rep.x_m !== undefined ? (g.lat0 + rep.y_m / s.map.res * g.dlat).toFixed(5) + "° N, " +
      (g.lon0 + rep.x_m / s.map.res * g.dlon).toFixed(5) + "° E" : null;
    const rows = rep.x_m === undefined ? [["Result", rep.result]] : [
      ["Attack", rep.attack],
      ["Spoofer position", "x " + rep.x_m + " m, y " + rep.y_m + " m" + (ll ? " (" + ll + ")" : "")],
      ["Distance from home", rep.distance_from_home_m + " m"],
      ["95 % ellipse", rep.ellipse95_m[0] + " x " + rep.ellipse95_m[1] + " m"],
      ["Measurement circles", rep.circles],
      ["Fake position broadcast", rep.fake_position_broadcast ? rep.fake_position_broadcast.join(", ") + " m" : "-"],
      ["Estimated EIRP", rep.estimated_eirp_dbm !== null ? rep.estimated_eirp_dbm + " dBm" : "-"],
      ["Time", Math.floor(rep.mission_time_s / 60) + " min " + (rep.mission_time_s % 60) + " s after take-off"],
    ];
    $("report").innerHTML = "";
    for (const [k, v] of rows) {
      const dt = document.createElement("dt"); dt.textContent = k;
      const dd = document.createElement("dd"); dd.textContent = v;
      $("report").append(dt, dd);
    }
  }
  const nar = d.narration && d.narration[$("lang").value];
  $("narration").style.display = nar ? "block" : "none";
  $("narration").textContent = nar || "";
  const eb = $("errorbox");
  if (s.error) { eb.hidden = false; eb.textContent = "Map not loaded: " + s.error; } else eb.hidden = true;
}

// ------------------------------------------------------------------ map view
function fit() {
  const r = canvas.getBoundingClientRect();
  const sc = Math.min(r.width / S.map.w, r.height / S.map.h);
  view = { scale: sc, x0: -(r.width / sc - S.map.w) / 2, y0: -(r.height / sc - S.map.h) / 2 };
}
const X = (x) => (x - view.x0) * view.scale;
const Y = (y) => (y - view.y0) * view.scale;

function resize() {
  const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = r.width * dpr; canvas.height = r.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const cr = chart.getBoundingClientRect();
  chart.width = cr.width * dpr; chart.height = 150 * dpr;
  cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw(); drawChart();
}
window.addEventListener("resize", resize);

function path(pts, color, width, dash) {
  if (!pts || pts.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(X(pts[0][0]), Y(pts[0][1]));
  for (let i = 1; i < pts.length; i++) ctx.lineTo(X(pts[i][0]), Y(pts[i][1]));
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]);
}

function ellipse(e, color, label) {
  if (!e) return;
  ctx.save();
  ctx.translate(X(e.x), Y(e.y));
  ctx.rotate(e.ang * Math.PI / 180);
  ctx.beginPath();
  ctx.ellipse(0, 0, Math.max(2, e.a * view.scale), Math.max(2, e.b * view.scale), 0, 0, 2 * Math.PI);
  ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.stroke();
  ctx.fillStyle = color + "22"; ctx.fill();
  ctx.restore();
  const x = X(e.x), y = Y(e.y);
  ctx.strokeStyle = color; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(x - 6, y); ctx.lineTo(x + 6, y); ctx.moveTo(x, y - 6); ctx.lineTo(x, y + 6); ctx.stroke();
  if (label) { ctx.fillStyle = color; ctx.font = "600 11px system-ui"; ctx.textAlign = "right"; ctx.fillText(label, x - 10, y - 10); ctx.textAlign = "left"; }
}

function house(x, y) {
  const px = X(x), py = Y(y);
  ctx.fillStyle = "#ffd166"; ctx.strokeStyle = "#1b1b1b"; ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(px - 9, py + 8); ctx.lineTo(px - 9, py - 2); ctx.lineTo(px, py - 10); ctx.lineTo(px + 9, py - 2); ctx.lineTo(px + 9, py + 8); ctx.closePath();
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#ffd166"; ctx.font = "600 11px system-ui"; ctx.fillText("HOME", px + 12, py + 4);
}

function spooferIcon(x, y) {
  const px = X(x), py = Y(y);
  ctx.strokeStyle = C("--fake"); ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(px, py + 8); ctx.lineTo(px, py - 8); ctx.stroke();
  for (const r of [6, 11]) { ctx.beginPath(); ctx.arc(px, py - 8, r, -Math.PI * 0.8, -Math.PI * 0.2); ctx.stroke(); }
  ctx.fillStyle = C("--fake"); ctx.font = "600 11px system-ui";
  ctx.fillText("SPOOFER (true position, hidden)", px + 12, py + 4);
}

function droneIcon(x, y, hdg, color, size) {
  ctx.save();
  ctx.translate(X(x), Y(y));
  ctx.rotate(hdg * Math.PI / 180);
  ctx.beginPath();
  ctx.moveTo(0, -size); ctx.lineTo(size * 0.7, size * 0.8); ctx.lineTo(0, size * 0.4); ctx.lineTo(-size * 0.7, size * 0.8); ctx.closePath();
  ctx.fillStyle = color; ctx.fill(); ctx.strokeStyle = "#000"; ctx.lineWidth = 1; ctx.stroke();
  ctx.restore();
}

function draw() {
  if (!S) return;
  const r = canvas.getBoundingClientRect();
  if (!view) fit();
  const d = S.drone, sc = S.scenario;
  if (layers.follow) { view.x0 = d.x - r.width / 2 / view.scale; view.y0 = d.y - r.height / 2 / view.scale; }
  ctx.fillStyle = "#0b0e11"; ctx.fillRect(0, 0, r.width, r.height);
  ctx.imageSmoothingEnabled = view.scale < 2;
  const res = S.map.res;
  if (baseImg && layers.base) {
    ctx.globalAlpha = layers.mosaic ? 0.45 : 0.9;
    ctx.drawImage(baseImg, X(0), Y(0), baseImg.width * res * view.scale, baseImg.height * res * view.scale);
    ctx.globalAlpha = 1;
  }
  if (mosaicImg && layers.mosaic) {
    ctx.drawImage(mosaicImg, X(-res / 2), Y(-res / 2), mosaicImg.width * res * view.scale, mosaicImg.height * res * view.scale);
  }
  // spoofer reach (truth)
  if (layers.truth) {
    ctx.beginPath(); ctx.arc(X(sc.spoofer[0]), Y(sc.spoofer[1]), sc.capture_radius * view.scale, 0, 2 * Math.PI);
    ctx.strokeStyle = C("--fake") + "99"; ctx.setLineDash([6, 6]); ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = C("--fake") + "10"; ctx.fill();
  }
  if (d.orbit) {
    ctx.beginPath(); ctx.arc(X(d.orbit.x), Y(d.orbit.y), d.orbit.r * view.scale, 0, 2 * Math.PI);
    ctx.strokeStyle = C("--est") + "55"; ctx.setLineDash([3, 5]); ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]);
  }
  if (layers.gnss && S.gnss_trail.length) {
    ctx.fillStyle = C("--fake");
    for (const p of S.gnss_trail) { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 1.6, 0, 7); ctx.fill(); }
    if (d.gnss && d.spoofed) {
      ctx.strokeStyle = C("--fake"); ctx.setLineDash([2, 3]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(X(d.x), Y(d.y)); ctx.lineTo(X(d.gnss[0]), Y(d.gnss[1])); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = C("--fake"); ctx.font = "11px system-ui";
      ctx.fillText("GPS says I am here (" + d.gnss_err.toFixed(0) + " m off)", X(d.gnss[0]) + 6, Y(d.gnss[1]) - 6);
    }
  }
  if (layers.truth) path(S.truth.route, C("--truth") + "aa", 1.2, [4, 4]);
  path(d.route, C("--est"), 2);
  if (layers.loops) {
    ctx.strokeStyle = C("--loop"); ctx.lineWidth = 1.5;
    for (const [a, b] of d.loops) {
      ctx.beginPath(); ctx.moveTo(X(a[0]), Y(a[1])); ctx.lineTo(X(b[0]), Y(b[1])); ctx.stroke();
      ctx.beginPath(); ctx.arc(X(b[0]), Y(b[1]), 3, 0, 7); ctx.stroke();
    }
  }
  if (layers.bearing && d.bearing !== null) {
    const b = d.bearing * Math.PI / 180, L = Math.max(S.map.w, S.map.h);
    ctx.strokeStyle = C("--radio") + "bb"; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(X(d.x), Y(d.y)); ctx.lineTo(X(d.x + L * Math.sin(b)), Y(d.y - L * Math.cos(b))); ctx.stroke();
  }
  // safety distance around the estimate (the drone never comes closer)
  if (d.est && d.est.a < 1500) {
    ctx.beginPath(); ctx.arc(X(d.est.x), Y(d.est.y), d.safety * view.scale, 0, 2 * Math.PI);
    ctx.strokeStyle = "#ffd16688"; ctx.setLineDash([2, 6]); ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#ffd166cc"; ctx.font = "11px system-ui";
    ctx.fillText("min. " + Math.round(d.safety) + " m", X(d.est.x) + 4, Y(d.est.y - d.safety) - 4);
  }
  // measurement circles and the directions measured on each
  const L = 2 * Math.max(S.map.w, S.map.h);
  const ray = (c, b, col, w) => {
    if (b === null || b === undefined) return;
    const a = b * Math.PI / 180;
    ctx.strokeStyle = col; ctx.lineWidth = w;
    ctx.beginPath(); ctx.moveTo(X(c.x), Y(c.y)); ctx.lineTo(X(c.x + L * Math.sin(a)), Y(c.y - L * Math.cos(a))); ctx.stroke();
  };
  for (const c of d.circles.concat(d.cur_circle ? [d.cur_circle] : [])) {
    if (layers.est) ray(c, c.best, C("--clock") + "cc", 1.4);
    ctx.beginPath(); ctx.arc(X(c.x), Y(c.y), Math.max(5, c.r * view.scale), 0, 2 * Math.PI);
    ctx.strokeStyle = C("--clock"); ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.font = "700 12px system-ui";
    ctx.fillText(String(c.n), X(c.x) - 4, Y(c.y) - Math.max(5, c.r * view.scale) - 4);
  }
  if (d.hop_to) {
    ctx.strokeStyle = "#ffffffaa"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(X(d.x), Y(d.y)); ctx.lineTo(X(d.hop_to[0]), Y(d.hop_to[1])); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(X(d.hop_to[0]), Y(d.hop_to[1]), 4, 0, 7); ctx.stroke();
  }
  house(sc.home[0], sc.home[1]);
  if (layers.truth) spooferIcon(sc.spoofer[0], sc.spoofer[1]);
  if (layers.est) {
    ellipse(d.est, C("--fused"), "estimate (95 %)");
  }
  if (layers.truth) droneIcon(S.truth.x, S.truth.y, S.truth.heading, "#ffffff", 6);
  droneIcon(d.x, d.y, S.truth.heading, C("--est"), 10);
  // scale bar
  const target = 120 / view.scale, p = Math.pow(10, Math.floor(Math.log10(target)));
  const len = [1, 2, 5, 10].map((k) => k * p).filter((v) => v <= target).pop() || p;
  ctx.fillStyle = "#e3e8ee"; ctx.fillRect(r.width - 20 - len * view.scale, 14, len * view.scale, 3);
  ctx.font = "11px system-ui"; ctx.fillText(len >= 1000 ? len / 1000 + " km" : len + " m", r.width - 20 - len * view.scale, 30);
}

// ------------------------------------------------------------------ chart
function drawChart() {
  if (!S) return;
  const w = chart.getBoundingClientRect().width, h = 150;
  cctx.clearRect(0, 0, w, h);
  const ch = S.chart, n = ch.t.length;
  if (n < 2) return;
  const tmax = ch.t[n - 1];
  // log scale 0.5 m .. 5 km
  const lo = Math.log10(0.5), hi = Math.log10(5000);
  const yy = (v) => h - 16 - (Math.log10(Math.max(0.5, Math.min(5000, v))) - lo) / (hi - lo) * (h - 26);
  const xx = (t) => 34 + (t / tmax) * (w - 42);
  cctx.font = "10px system-ui"; cctx.fillStyle = "#6c7783"; cctx.strokeStyle = "#232a32"; cctx.lineWidth = 1;
  for (const v of [1, 10, 100, 1000]) {
    cctx.beginPath(); cctx.moveTo(34, yy(v)); cctx.lineTo(w - 8, yy(v)); cctx.stroke();
    cctx.fillText(v >= 1000 ? "1 km" : v + " m", 2, yy(v) + 3);
  }
  cctx.fillText(Math.round(tmax) + " s", w - 40, h - 3);
  const series = [["err_gnss", C("--fake")], ["err_pos", C("--est")], ["err_spoof", C("--fused")]];
  for (const [k, col] of series) {
    cctx.beginPath(); let on = false;
    for (let i = 0; i < n; i++) {
      const v = ch[k][i];
      if (v === null) { on = false; continue; }
      if (!on) { cctx.moveTo(xx(ch.t[i]), yy(v)); on = true; } else cctx.lineTo(xx(ch.t[i]), yy(v));
    }
    cctx.strokeStyle = col; cctx.lineWidth = 1.5; cctx.stroke();
  }
}

// ------------------------------------------------------------------ interaction
let drag = null;
canvas.addEventListener("mousedown", (e) => {
  if (placing) {
    const r = canvas.getBoundingClientRect();
    const x = (e.clientX - r.left) / view.scale + view.x0, y = (e.clientY - r.top) / view.scale + view.y0;
    const pt = [Math.round(x), Math.round(y)];
    if (placing === "home") pending.home = pt; else pending.spoofer = pt;
    setPlacing(null);
    applyScenario();
    return;
  }
  drag = { x: e.clientX, y: e.clientY, x0: view.x0, y0: view.y0 };
  canvas.style.cursor = "grabbing";
});
window.addEventListener("mouseup", () => { drag = null; canvas.style.cursor = ""; });
canvas.addEventListener("mousemove", (e) => {
  const r = canvas.getBoundingClientRect();
  if (!view) return;
  const x = (e.clientX - r.left) / view.scale + view.x0, y = (e.clientY - r.top) / view.scale + view.y0;
  let t = "x " + x.toFixed(0) + " m, y " + y.toFixed(0) + " m";
  if (S && S.map.geo) {
    const g = S.map.geo;
    t += "  |  " + (g.lat0 + (y / S.map.res) * g.dlat).toFixed(5) + "°N " + (g.lon0 + (x / S.map.res) * g.dlon).toFixed(5) + "°E";
  }
  $("coords").textContent = t;
  if (drag) {
    $("map").dispatchEvent(new Event("noop"));
    view.x0 = drag.x0 - (e.clientX - drag.x) / view.scale;
    view.y0 = drag.y0 - (e.clientY - drag.y) / view.scale;
    layers.follow = false; document.querySelector("[data-layer=follow]").checked = false;
    draw();
  }
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = canvas.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  const wx = mx / view.scale + view.x0, wy = my / view.scale + view.y0;
  view.scale *= Math.exp(-e.deltaY * 0.0015);
  view.x0 = wx - mx / view.scale; view.y0 = wy - my / view.scale;
  draw();
}, { passive: false });
canvas.addEventListener("dblclick", () => { fit(); draw(); });

function setPlacing(what) {
  placing = what;
  $("place-home").classList.toggle("on", what === "home");
  $("place-spoofer").classList.toggle("on", what === "spoofer");
  canvas.classList.toggle("placing", !!what);
  $("hint").style.display = what ? "block" : "none";
  $("hint").textContent = what ? "Click on the map to place the " + what : "";
}
$("place-home").onclick = () => setPlacing(placing === "home" ? null : "home");
$("place-spoofer").onclick = () => setPlacing(placing === "spoofer" ? null : "spoofer");
$("capture").oninput = (e) => { pending.capture_radius_m = +e.target.value; $("capture-val").textContent = (e.target.value / 1000).toFixed(2) + " km"; };
$("mindist").oninput = (e) => { pending.min_distance_m = +e.target.value; $("mindist-val").textContent = e.target.value + " m"; };
for (const id of ["opt-match", "opt-naive", "opt-confirm", "opt-radio"]) $(id).onchange = () => { pending.touched = true; };

async function applyScenario(extra) {
  const body = Object.assign({
    use_map_matching: $("opt-match").checked,
    naive_gps: $("opt-naive").checked,
    confirm_pass: $("opt-confirm").checked,
    use_radio: $("opt-radio").checked,
    seed: +$("seed").value || 1,
  }, pending, extra || {});
  delete body.touched;
  const r = await api("/api/scenario", body);
  pending = {};
  events = []; mosaicVer = -1; mosaicImg = null;
  if (!r.ok) alertBox(r.error);
}
function alertBox(msg) { const eb = $("errorbox"); eb.hidden = false; eb.textContent = msg; }
$("apply").onclick = () => applyScenario();
$("map-select").onchange = (e) => { pending = {}; applyScenario({ map_id: e.target.value }); };
$("btn-run").onclick = () => api("/api/control", { action: S && S.running ? "pause" : "start", speed: +$("speed").value });
$("btn-step").onclick = () => api("/api/control", { action: "step" });
$("btn-reset").onclick = async () => { await api("/api/control", { action: "reset" }); events = []; mosaicVer = -1; mosaicImg = null; };
$("lang").onchange = () => updatePanels();
$("speed").onchange = (e) => api("/api/control", { speed: +e.target.value });

loadMaps().then(() => { resize(); poll(); });
