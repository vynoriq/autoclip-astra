"use strict";

const $ = (id) => document.getElementById(id);
const state = { path: null, video: null, job: null, status: null, poll: null };

function fmtTime(t) {
  t = Math.max(0, t);
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = Math.floor(t % 60);
  return (h ? h + ":" + String(m).padStart(2, "0") : String(m)) + ":" + String(s).padStart(2, "0");
}
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function segValue(id) { return $(id).querySelector("button.on").dataset.v; }
function setupSeg(id, onChange) {
  $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    e.preventDefault();
    $(id).querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    onChange && onChange(b.dataset.v);
  });
}
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

/* ---------- status / settings ---------- */
async function refreshStatus() {
  state.status = await api("/api/status");
  const b = $("modeBadge");
  const hasKey = state.status.key_source !== "none";
  b.textContent = hasKey ? "Astra ready" : "Offline mode (no key)";
  b.classList.toggle("astra", hasKey);
  $("keyState").textContent = hasKey ? `Current key: ${state.status.key_masked} (from ${state.status.key_source}).` : "No key saved.";
  updateModeHint();
}
function updateModeHint() {
  const m = segValue("mode");
  const hasKey = state.status && state.status.key_source !== "none";
  const enc = state.status ? state.status.encoder : "";
  const whisper = state.status && state.status.whisper ? "local transcript on" : "no local transcript (install faster-whisper for captions)";
  let t;
  if (m === "offline" || (m === "auto" && !hasKey)) t = `Free local picks: loudness, impacts, laughter, motion, cuts; ${whisper}.`;
  else if (!hasKey) t = "Astra needs an OpenAI key. Add one in Settings.";
  else t = "GPT-6.3 Astra watches and listens. You see the cost before anything is sent.";
  $("modeHint").textContent = t + (enc ? ` Encoder: ${enc}.` : "");
}

$("openSettings").onclick = () => { $("keyInput").value = ""; $("settings").showModal(); };
$("settings").addEventListener("close", async () => {
  const v = $("settings").returnValue;
  if (v === "save" && $("keyInput").value.trim()) await api("/api/settings", { openai_api_key: $("keyInput").value.trim() });
  if (v === "remove") await api("/api/settings", { openai_api_key: "" });
  $("keyInput").value = "";
  refreshStatus();
});

/* ---------- source ---------- */
function showSource(path, video) {
  state.path = path; state.video = video;
  const el = $("sourceInfo");
  el.hidden = false;
  el.innerHTML = `<b>${esc(path.split(/[\\/]/).pop())}</b>${video.width}x${video.height} &middot; ${Math.round(video.fps)} fps &middot; ${fmtTime(video.duration)}${video.has_audio ? "" : " &middot; no audio"}`;
  $("run").disabled = false;
}
function upload(file) {
  const el = $("sourceInfo");
  el.hidden = false;
  el.textContent = `Copying ${file.name} into the workspace...`;
  $("run").disabled = true;
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload");
  xhr.setRequestHeader("X-Filename", encodeURIComponent(file.name));
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) el.textContent = `Copying ${file.name}: ${Math.round(100 * e.loaded / e.total)}%`; };
  xhr.onload = () => {
    const d = JSON.parse(xhr.responseText || "{}");
    if (xhr.status >= 300) { el.textContent = d.error || "Upload failed"; return; }
    showSource(d.path, d.video);
  };
  xhr.onerror = () => { el.textContent = "Upload failed"; };
  xhr.send(file);
}
const drop = $("drop");
drop.addEventListener("click", (e) => { if (e.target !== $("file")) { e.preventDefault(); $("file").click(); } });
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
$("file").addEventListener("change", (e) => e.target.files[0] && upload(e.target.files[0]));
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]));
$("usePath").onclick = async () => {
  const p = $("pathInput").value.trim().replace(/^"|"$/g, "");
  if (!p) return;
  try { const d = await api("/api/probe", { path: p }); showSource(d.path, d.video); }
  catch (err) { $("sourceInfo").hidden = false; $("sourceInfo").textContent = err.message; }
};

$("zoom").addEventListener("input", () => { $("zoomOut").textContent = Number($("zoom").value).toFixed(2) + "x"; });
setupSeg("style");
setupSeg("mode", updateModeHint);

/* ---------- jobs ---------- */
function setStatus(msg, frac, err) {
  const s = $("status");
  s.hidden = false;
  s.classList.toggle("err", !!err);
  $("statusMsg").textContent = msg;
  $("statusPct").textContent = err ? "" : Math.round(frac * 100) + "%";
  $("statusBar").style.width = (frac * 100).toFixed(1) + "%";
}
function jobBody(modeOverride) {
  return {
    path: state.path, clips: Number($("clips").value), length: $("length").value, style: segValue("style"),
    mode: modeOverride || segValue("mode"), captions: $("captions").checked, hook_overlay: $("hook").checked,
    zoom: Number($("zoom").value), strategy: $("strategy").value, effort: $("effort").value,
  };
}
async function startJob(modeOverride) {
  if (!state.path) return;
  $("run").disabled = true;
  $("empty").hidden = true;
  window.scrollTo({ top: 0 });
  setStatus("Starting", 0);
  try { state.job = await api("/api/jobs", jobBody(modeOverride)); pollJob(); }
  catch (err) { setStatus(err.message, 0, true); $("run").disabled = false; }
}
function pollJob() {
  clearTimeout(state.poll);
  state.poll = setTimeout(async () => {
    const j = await api(`/api/jobs/${state.job.id}`);
    state.job = j;
    if (j.state === "running" || j.state === "queued") { setStatus(j.message, j.progress); pollJob(); return; }
    $("run").disabled = false;
    if (j.state === "error") { setStatus(j.error || "Failed", 0, true); return; }
    if (j.state === "confirm") { setStatus("Waiting for your OK on the Astra cost", j.progress); askConfirm(j); return; }
    setStatus(`Done: ${j.report.clips.length} clips`, 1);
    showReport(j.report);
    loadRecent();
  }, 600);
}
function askConfirm(j) {
  const e = j.estimate;
  $("estText").textContent = e.summary;
  $("estTable").innerHTML = [
    ["Video sent", `${(e.seconds_sent / 60).toFixed(1)} min`],
    ["Requests", e.requests],
    ["Input tokens (expected)", e.input_tokens_expected.toLocaleString()],
    ["Rate", e.long_context ? "long context ($16 / $60 per M)" : "standard ($8 / $40 per M)"],
    ["Expected cost", `$${e.usd_expected.toFixed(2)}`],
    ["Range", `$${e.usd_low.toFixed(2)} to $${e.usd_high.toFixed(2)}`],
  ].map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("");
  const dlg = $("confirm");
  dlg.onclose = async () => {
    if (dlg.returnValue === "go") { $("run").disabled = true; await api(`/api/jobs/${j.id}/confirm`, {}); pollJob(); }
    else if (dlg.returnValue === "offline") startJob("offline");
    else setStatus("Cancelled. Nothing was sent.", 0);
  };
  dlg.showModal();
}
$("run").onclick = () => startJob();

/* ---------- results ---------- */
function drawTimeline(curve, clips, duration) {
  const c = $("timeline");
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = 120;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  g.clearRect(0, 0, w, h);
  const base = h - 22, top = 14;
  const x = (t) => (w * t) / Math.max(duration, 1e-6);
  const max = Math.max(...curve, 1e-6);
  clips.forEach((cl) => {
    g.fillStyle = "rgba(232,71,28,0.12)";
    g.fillRect(x(cl.start), top - 8, Math.max(2, x(cl.end) - x(cl.start)), base - top + 8);
    g.fillStyle = "#e8471c";
    g.fillRect(x(cl.start), top - 8, 1.5, base - top + 8);
    g.font = "bold 11px ui-monospace, Consolas, monospace";
    g.fillText(String(cl.rank).padStart(2, "0"), x(cl.start) + 4, top + 4);
  });
  g.beginPath();
  curve.forEach((v, i) => { const px = x(i + 0.5), py = base - (base - top) * (v / max); i ? g.lineTo(px, py) : g.moveTo(px, py); });
  g.strokeStyle = "#1d1b17"; g.lineWidth = 1.5; g.stroke();
  g.lineTo(x(curve.length), base); g.lineTo(0, base); g.closePath();
  g.fillStyle = "rgba(29,27,23,0.08)"; g.fill();
  g.fillStyle = "#1d1b17"; g.fillRect(0, base, w, 1);
  g.fillStyle = "#7a7468"; g.font = "11px ui-monospace, Consolas, monospace";
  for (let i = 0; i <= 6; i++) {
    const t = (duration * i) / 6, label = fmtTime(t);
    const tw = g.measureText(label).width;
    g.fillText(label, Math.min(w - tw, Math.max(0, x(t) - tw / 2)), base + 15);
  }
}
function showReport(rep) {
  state.current = rep;
  const rel = rep.out_rel || rep.out_dir.split(/[\\/]/).pop();
  const base = `/out/${encodeURIComponent(rel)}/`;
  $("results").hidden = false;
  $("empty").hidden = true;
  $("resTitle").textContent = rep.video.path.split(/[\\/]/).pop();
  const usage = rep.usage ? ` · Astra used ${rep.usage.input_tokens.toLocaleString()} input tokens (~$${rep.usage.usd_actual.toFixed(2)})` : "";
  $("resMeta").textContent = `${rep.mode === "astra" ? "Picked by GPT-6.3 Astra" : "Picked offline (local signals)"} · ${rep.style} · ${rep.clips.length} clips · ${rep.encoder} · ${rep.seconds_taken}s${usage}`;
  $("reportLink").href = base + "report.md";
  history.replaceState(null, "", "#r=" + encodeURIComponent(rel));
  drawTimeline(rep.interest_curve_1hz, rep.clips, rep.video.duration);
  $("grid").innerHTML = rep.clips.map((c) => `
    <article class="clip">
      <video src="${base}${c.file.split("/").map(encodeURIComponent).join("/")}" ${c.thumbnail ? `poster="${base}${c.thumbnail}"` : ""} controls preload="metadata" playsinline></video>
      <div class="body">
        <div class="top"><span class="rank">${String(c.rank).padStart(2, "0")}</span><span class="mono">${esc(c.start_ts)} to ${esc(c.end_ts)} · ${c.duration.toFixed(1)}s</span></div>
        <h3>${esc(c.title)}</h3>
        <div class="score"><span class="mono">${Math.round(c.score)}</span><span class="meter"><i style="width:${Math.min(100, c.score)}%"></i></span></div>
        <ul>${c.why.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>
        <div class="foot"><span class="src-tag">${c.source === "astra" ? "astra" : "offline"} · ${c.render.width}x${c.render.height}</span>
          <a class="ghost btn" href="${base}${c.file}" download>Download</a></div>
      </div>
    </article>`).join("");
  window.scrollTo({ top: 0, behavior: "smooth" });
}
async function loadRecent(openFromHash) {
  const items = await api("/api/recent");
  const want = openFromHash && decodeURIComponent((location.hash.match(/r=([^&]+)/) || [])[1] || "");
  const hit = want && items.find((r) => r.out_rel === want);
  if (hit) showReport(hit);
  $("recentWrap").hidden = !items.length;
  $("recent").innerHTML = items.map((r, i) => `<li data-i="${i}"><b>${esc(r.video.path.split(/[\\/]/).pop())}</b><span>${r.clips.length} clips · ${esc(r.mode)} · ${esc(r.created)}</span></li>`).join("");
  $("recent").querySelectorAll("li").forEach((li) => li.onclick = () => showReport(items[Number(li.dataset.i)]));
}
window.addEventListener("resize", () => {
  const r = state.current;
  if (r && !$("results").hidden) drawTimeline(r.interest_curve_1hz, r.clips, r.video.duration);
});

refreshStatus();
loadRecent(true);
