// GET /admin: the placement page. Plain HTML + JS, no build step; it talks
// to /admin/api/* with the admin token it keeps in localStorage.
// (No template literals or ${ inside: the page is one String.raw string.)
export default String.raw`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Text encoders · placement</title>
<style>
:root { --bg:#f6f7f9; --card:#fff; --ink:#1d2330; --mute:#667085; --line:#e4e7ec; --acc:#2f6fed;
  --ok:#14804a; --warn:#b54708; --bad:#c01048; --small:#7a5af8; --standard:#2f6fed; --large:#d92d20; }
@media (prefers-color-scheme: dark) { :root { --bg:#0f1115; --card:#171a21; --ink:#e6e8ee; --mute:#98a2b3;
  --line:#2a2f3a; } }
* { box-sizing:border-box; }
body { margin:0; font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--ink); }
header { display:flex; gap:16px; align-items:center; flex-wrap:wrap; padding:14px 24px; border-bottom:1px solid var(--line); background:var(--card); position:sticky; top:0; z-index:2; }
header h1 { font-size:17px; margin:0; margin-right:auto; }
main { max-width:1400px; margin:0 auto; padding:20px 24px 80px; }
h2 { font-size:15px; margin:28px 0 10px; }
.mute { color:var(--mute); }
.row { display:flex; gap:12px; flex-wrap:wrap; align-items:center; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(380px,1fr)); gap:14px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
.card h3 { margin:0 0 4px; font-size:15px; display:flex; gap:8px; align-items:center; }
.tag { display:inline-block; padding:1px 8px; border-radius:99px; font-size:12px; border:1px solid var(--line); white-space:nowrap; }
.tier-small { background:color-mix(in srgb,var(--small) 14%,transparent); color:var(--small); border-color:transparent; }
.tier-standard { background:color-mix(in srgb,var(--standard) 14%,transparent); color:var(--standard); border-color:transparent; }
.tier-large { background:color-mix(in srgb,var(--large) 14%,transparent); color:var(--large); border-color:transparent; }
.ok { color:var(--ok); } .warn { color:var(--warn); } .bad { color:var(--bad); }
.bar { height:8px; background:var(--line); border-radius:4px; overflow:hidden; margin:8px 0 4px; position:relative; }
.bar i { display:block; height:100%; background:var(--acc); }
.bar b { position:absolute; top:-2px; bottom:-2px; width:2px; background:var(--ink); }
table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; }
th, td { text-align:left; padding:7px 10px; border-bottom:1px solid var(--line); vertical-align:middle; }
th { font-weight:600; font-size:12px; color:var(--mute); background:color-mix(in srgb,var(--line) 35%,transparent); }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
code { font:12px ui-monospace,SFMono-Regular,Menlo,monospace; }
button { font:inherit; border:1px solid var(--line); background:var(--card); color:var(--ink); padding:6px 12px; border-radius:7px; cursor:pointer; }
button.primary { background:var(--acc); color:#fff; border-color:var(--acc); }
button:disabled { opacity:.5; cursor:default; }
select, input[type=number], input[type=password], input[type=text] { font:inherit; padding:4px 6px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--ink); }
input[type=number] { width:70px; }
.pools label { display:inline-flex; gap:4px; align-items:center; margin:2px 10px 2px 0; font-size:13px; }
ul.ids { margin:6px 0 0; padding-left:18px; } ul.ids li { margin:1px 0; }
.foot { position:fixed; left:0; right:0; bottom:0; background:var(--card); border-top:1px solid var(--line); padding:10px 24px; display:flex; gap:14px; align-items:center; flex-wrap:wrap; z-index:2; }
pre { white-space:pre-wrap; margin:6px 0 0; font:12px ui-monospace,monospace; }
#msg { margin-left:auto; }
</style>
</head>
<body>
<header>
  <h1>Text encoders · placement</h1>
  <span id="balance" class="mute"></span>
  <span id="image" class="mute"></span>
  <span class="row"><input id="token" type="password" placeholder="admin token" size="22"><button id="save-token">Use token</button></span>
</header>
<main>
  <div id="gate" class="card" hidden>Enter the admin token (the gateway's <code>ADMIN_TOKEN</code> secret) to load the placement.</div>
  <div id="app" hidden>
    <h2>Endpoints <span class="mute" id="ep-note"></span></h2>
    <div class="grid" id="endpoints"></div>
    <div id="extra"></div>
    <h2>Endpoint types</h2>
    <div class="grid" id="tiers"></div>
    <div class="card row" style="margin-top:14px">
      <label><input type="checkbox" id="spill"> spill up: move a tier's largest encoders to the next tier while that keeps them resident</label>
      <label>max workers per endpoint <input type="number" id="maxw" min="0" max="5"></label>
      <label>idle seconds before scale-down <input type="number" id="idle" min="5" max="3600"></label>
    </div>
    <h2>Encoders</h2>
    <table id="encoders"></table>
    <h2>Recent applies</h2>
    <div id="log" class="card mute">none yet</div>
  </div>
</main>
<div class="foot" id="foot" hidden>
  <span id="diff"></span>
  <label><input type="checkbox" id="retire"> delete te-* endpoints no longer placed</label>
  <button id="reset">Discard changes</button>
  <button id="save">Save draft</button>
  <button id="apply" class="primary">Apply to RunPod</button>
  <span id="msg" class="mute"></span>
</div>
<script>
var S = null, settings = null, preview = null, residency = {}, timer = null;
var $ = function (id) { return document.getElementById(id); };
var gb = function (b) { return b == null ? "–" : (b / 1e9).toFixed(1); };
var esc = function (s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); };
var usable = function (g) { return g * 0.92 - 1.5; };

function token() { return localStorage.getItem("te-admin-token") || ""; }
async function api(method, path, body) {
  var r = await fetch("/admin/api/" + path, { method: method, headers: { authorization: "Bearer " + token(), "content-type": "application/json" }, body: body ? JSON.stringify(body) : undefined });
  var j = await r.json().catch(function () { return {}; });
  if (r.status === 401) { localStorage.removeItem("te-admin-token"); show(false); throw new Error("unauthorized"); }
  if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
  return j;
}
function show(ok) { $("gate").hidden = ok; $("app").hidden = !ok; $("foot").hidden = !ok; }
function msg(t, cls) { $("msg").textContent = t || ""; $("msg").className = cls || "mute"; }

async function load() {
  if (!token()) { show(false); return; }
  msg("loading…");
  try {
    S = await api("GET", "state");
    settings = JSON.parse(JSON.stringify(S.settings));
    preview = S.preview;
    show(true); render(); msg("");
  } catch (e) { msg(e.message, "bad"); }
}

function schedule() { clearTimeout(timer); timer = setTimeout(refresh, 250); }
async function refresh() {
  try { preview = await api("POST", "preview", { settings: settings }); render(); msg(""); } catch (e) { msg(e.message, "bad"); }
}

function liveFor(name) { return (S.live || []).find(function (e) { return e.name === name; }); }
function workers(h) {
  if (!h || !h.workers) return h && h.error ? '<span class="warn">' + esc(h.error) + "</span>" : "";
  var w = h.workers, parts = [];
  ["ready", "running", "idle", "initializing", "throttled", "unhealthy"].forEach(function (k) { if (w[k]) parts.push(w[k] + " " + k); });
  return parts.length ? parts.join(", ") : '<span class="mute">scaled to zero</span>';
}

function render() {
  $("balance").textContent = S.balance ? ("RunPod $" + Number(S.balance.clientBalance).toFixed(2) + " · $" + Number(S.balance.currentSpendPerHr || 0).toFixed(2) + "/h") : "";
  $("image").innerHTML = S.image ? "worker image <code>" + esc(S.image.split(":").pop().slice(0, 18)) + "</code>" : '<span class="bad">no WORKER_IMAGE</span>';
  var applied = S.applied;
  $("ep-note").textContent = applied ? ("· applied v" + applied.version + " " + applied.applied_at.slice(0, 16).replace("T", " ") + " UTC") : "· not applied yet (routing uses the ORIGIN_* vars)";

  // Endpoints (preview), with what is live.
  var html = "";
  Object.keys(preview.endpoints).forEach(function (name) {
    var ep = preview.endpoints[name], live = liveFor(name), app = applied && applied.endpoints && applied.endpoints[name];
    var card = Math.max.apply(null, ep.pools.map(function (p) { return S.pools[p].gb; }));
    var floor = Math.min.apply(null, ep.pools.map(function (p) { return S.pools[p].gb; }));
    var cap = usable(card) * 1e9, pct = Math.min(100, ep.need_bytes / cap * 100);
    var change = preview.diff.create.indexOf(name) >= 0 ? '<span class="tag warn">new</span>' : preview.diff.update.indexOf(name) >= 0 ? '<span class="tag warn">changed</span>' : "";
    html += '<div class="card"><h3>' + esc(name) + ' <span class="tag tier-' + ep.tier + '">' + ep.tier + "</span>" + change +
      (ep.resident ? ' <span class="tag ok">all resident</span>' : ' <span class="tag warn">loads on demand</span>') + "</h3>" +
      '<div class="mute">' + ep.pools.map(function (p) { return esc(S.pools[p].label) + " (" + S.pools[p].gb + " GB)"; }).join(" · ") + "</div>" +
      '<div class="bar"><i style="width:' + pct.toFixed(1) + '%' + (ep.need_bytes > cap ? ';background:var(--warn)' : '') + '"></i></div>' +
      '<div class="mute">' + gb(ep.need_bytes) + " GB of encoders · " + gb(usable(floor) * 1e9) + "–" + gb(cap) + " GB usable per card · largest " + gb(ep.largest_bytes) + " GB · disk " + ep.disk_gb + " GB</div>" +
      '<ul class="ids">' + ep.ids.map(function (id) {
        var r = residency[id];
        var st = r ? ' <span class="tag ' + (r.state === "resident" ? "ok" : "") + '">' + r.state + "</span>" : "";
        return "<li><code>" + esc(id) + "</code> " + ep.gpu_gb[id] + " GB" + (ep.preload.indexOf(id) >= 0 ? ' <span class="mute">preload</span>' : "") + st + "</li>";
      }).join("") + "</ul>" +
      '<div class="row" style="margin-top:10px">' + (live ? "<span>RunPod <code>" + esc(live.id) + "</code> · " + workers(live.health) + (live.workers && live.workers.max === 0 ? ' · <b class="warn">stopped</b>' : "") + "</span>" : '<span class="mute">not on RunPod yet</span>') +
      (app && app.runpod_id ? '<span style="margin-left:auto"></span><button data-probe="' + name + '">Probe</button><button data-warm="' + name + '">Start a worker</button>' +
        (live && live.workers && live.workers.max === 0 ? '<button data-resume="' + name + '">Resume</button>' : '<button data-stop="' + name + '">Stop workers</button>') : "") +
      "</div></div>";
  });
  $("endpoints").innerHTML = html || '<div class="card mute">nothing placed</div>';
  var stale = (S.live || []).filter(function (e) { return !preview.endpoints[e.name]; });
  $("extra").innerHTML = stale.length ? '<div class="card" style="margin-top:14px"><b>On RunPod, not in this placement:</b> ' +
    stale.map(function (e) { return "<code>" + esc(e.name) + "</code> (" + esc(e.id) + ", " + workers(e.health) + ")"; }).join(", ") +
    '<div class="mute">Kept unless you apply with “delete te-* endpoints no longer placed”.</div></div>' : "";
  if (preview.unplaced && preview.unplaced.length) {
    $("extra").innerHTML += '<div class="card" style="margin-top:14px"><b>Not served:</b> ' + preview.unplaced.map(function (u) { return "<code>" + esc(u.id) + "</code> (" + esc(u.reason) + ")"; }).join(", ") + "</div>";
  }

  // Tiers.
  $("tiers").innerHTML = S.tiers.map(function (t) {
    var tier = settings.tiers[t];
    return '<div class="card"><h3><span class="tag tier-' + t + '">' + t + "</span> " + esc(tier.label || "") + "</h3>" +
      '<div class="pools">' + Object.keys(S.pools).map(function (p) {
        return '<label><input type="checkbox" data-tier="' + t + '" data-pool="' + p + '"' + (tier.pools.indexOf(p) >= 0 ? " checked" : "") + "> " + esc(S.pools[p].label) + " <span class=mute>" + S.pools[p].gb + "</span></label>";
      }).join("") + "</div>" +
      '<div class="row" style="margin-top:8px"><label>endpoints <input type="number" min="0" max="4" data-count="' + t + '" value="' + (settings.endpoints_per_tier[t] == null ? 1 : settings.endpoints_per_tier[t]) + '"></label></div></div>';
  }).join("");
  $("spill").checked = !!settings.spill_up;
  $("maxw").value = settings.max_workers;
  $("idle").value = settings.idle_s;

  // Encoders.
  var appliedRoutes = (applied && applied.routes) || {};
  var rows = S.encoders.map(function (e) {
    var pin = settings.pins[e.id] || {}, placed = preview.routes[e.id], was = appliedRoutes[e.id];
    var meas = S.measured[e.id], r = residency[e.id];
    return "<tr><td><code>" + esc(e.id) + '</code><div class="mute" style="font-size:12px">' + esc(e.consumers || "") + "</div></td>" +
      '<td class="num">' + gb(e.bytes) + '</td><td class="num">' + gb(e.gpu_bytes) + '</td><td class="num">' + (meas ? gb(meas) : '<span class="mute">–</span>') + "</td>" +
      "<td>" + (placed ? "<code>" + esc(placed) + "</code>" : '<span class="bad">not served</span>') + (was && was !== placed ? ' <span class="warn">(now ' + esc(was) + ")</span>" : "") + "</td>" +
      "<td>" + (r ? esc(r.state) + (r.loads ? " · " + r.loads + " loads" : "") + (r.last_load_s ? " · " + r.last_load_s.toFixed(1) + " s" : "") : '<span class="mute">–</span>') + "</td>" +
      '<td><select data-pin-tier="' + esc(e.id) + '"><option value="">auto</option>' + S.tiers.map(function (t) { return "<option" + (pin.tier === t ? " selected" : "") + ">" + t + "</option>"; }).join("") + "</select></td>" +
      '<td><input type="checkbox" data-pin-hot="' + esc(e.id) + '"' + (pin.hot ? " checked" : "") + "></td>" +
      '<td><input type="checkbox" data-pin-off="' + esc(e.id) + '"' + (pin.disabled ? " checked" : "") + "></td></tr>";
  });
  $("encoders").innerHTML = '<tr><th>encoder</th><th class="num">files GB</th><th class="num">est. GPU GB</th><th class="num">measured GB</th><th>endpoint</th><th>on the worker</th><th>tier</th><th>hot</th><th>off</th></tr>' + rows.join("");

  var d = preview.diff;
  $("diff").innerHTML = "<b>" + d.create.length + "</b> to create · <b>" + d.update.length + "</b> to update · " + d.same.length + " unchanged" + (d.retire.length ? " · <b>" + d.retire.length + "</b> no longer placed" : "");
  $("log").innerHTML = (S.log || []).length ? S.log.slice(0, 5).map(function (l) { return "<div><b>v" + l.version + "</b> " + esc(l.at) + "<pre>" + esc(l.lines.join("\n")) + "</pre></div>"; }).join("") : "none yet";
}

document.addEventListener("change", function (ev) {
  var t = ev.target, d = t.dataset;
  if (d.tier) {
    var pools = settings.tiers[d.tier].pools;
    if (t.checked) { if (pools.indexOf(d.pool) < 0) pools.push(d.pool); } else settings.tiers[d.tier].pools = pools.filter(function (p) { return p !== d.pool; });
  } else if (d.count) settings.endpoints_per_tier[d.count] = Math.max(0, parseInt(t.value || "1", 10));
  else if (d.pinTier !== undefined || d.pinHot !== undefined || d.pinOff !== undefined) {
    var id = d.pinTier || d.pinHot || d.pinOff, pin = settings.pins[id] || {};
    if (d.pinTier) { if (t.value) pin.tier = t.value; else delete pin.tier; }
    if (d.pinHot) { if (t.checked) pin.hot = true; else delete pin.hot; }
    if (d.pinOff) { if (t.checked) pin.disabled = true; else delete pin.disabled; }
    if (Object.keys(pin).length) settings.pins[id] = pin; else delete settings.pins[id];
  } else if (t.id === "spill") settings.spill_up = t.checked;
  else if (t.id === "maxw") settings.max_workers = Math.max(0, parseInt(t.value || "1", 10));
  else if (t.id === "idle") settings.idle_s = Math.max(5, parseInt(t.value || "120", 10));
  else return;
  schedule();
});
document.addEventListener("click", async function (ev) {
  var d = ev.target.dataset || {};
  if (d.probe) {
    ev.target.disabled = true; msg("probing " + d.probe + "…");
    try {
      var p = await api("POST", "probe/" + d.probe, {});
      if (p.ok) { (p.residency.encoders || []).forEach(function (e) { residency[e.encoder_id] = e; }); S = await api("GET", "state"); preview = S.preview; render(); msg(d.probe + ": " + gb(p.residency.resident_bytes) + " GB resident of " + gb(p.residency.device_total_bytes) + " GB", "ok"); }
      else msg(d.probe + ": " + p.reason, "warn");
    } catch (e) { msg(e.message, "bad"); }
    ev.target.disabled = false;
  }
  if (d.stop || d.resume) {
    var name = d.stop || d.resume, verb = d.stop ? "stop" : "resume";
    if (d.stop && !confirm("Stop every worker of " + name + "? Its encoders answer 503 until you resume it.")) return;
    ev.target.disabled = true;
    try { await api("POST", verb + "/" + name, {}); msg(name + ": " + (d.stop ? "stopped (max workers 0)" : "resumed"), "ok"); await load(); } catch (e) { msg(e.message, "bad"); }
    ev.target.disabled = false;
  }
  if (d.warm) {
    ev.target.disabled = true; msg("starting a worker on " + d.warm + " (a cold start takes minutes)…");
    try { var w = await api("POST", "warm/" + d.warm, {}); msg(d.warm + ": /ping " + w.status, w.ok ? "ok" : "warn"); } catch (e) { msg(e.message, "bad"); }
    ev.target.disabled = false;
  }
});
$("save-token").onclick = function () { localStorage.setItem("te-admin-token", $("token").value.trim()); $("token").value = ""; load(); };
$("reset").onclick = load;
$("save").onclick = async function () { try { await api("POST", "settings", { settings: settings }); msg("draft saved", "ok"); } catch (e) { msg(e.message, "bad"); } };
$("apply").onclick = async function () {
  var retire = $("retire").checked;
  if (!confirm("Apply this placement to RunPod?" + (retire ? "\nte-* endpoints no longer placed will be DELETED." : ""))) return;
  $("apply").disabled = true; msg("applying…");
  try { var r = await api("POST", "apply", { settings: settings, retire: retire }); msg("applied v" + r.applied.version, "ok"); await load(); }
  catch (e) { msg(e.message, "bad"); }
  $("apply").disabled = false;
};
load();
</script>
</body>
</html>
`;
