// Placement admin: monitor and control which RunPod endpoint serves which
// encoder (deploy/placement/policy.js decides; this applies and routes).
//
// KV (binding PLACEMENT):
//   settings  the admin's settings and pins (policy.merge's shape)
//   applied   the last applied placement: { version, applied_at, image,
//             endpoints: { name: { ...policy endpoint, runpod_id } },
//             routes: { id: name }, settings }
//   measured  { id: bytes } device memory the workers measured per encoder
//   log       the last applies' logs (newest first, 20)
//
// Routes (`Authorization: Bearer <ADMIN_TOKEN>` on /admin/api/*):
//   GET  /admin                    the page (asks for the token)
//   GET  /admin/api/state          catalog, settings, applied, preview,
//                                  RunPod endpoints (te-* only) with health,
//                                  balance
//   POST /admin/api/preview        { settings } -> placement + diff
//   POST /admin/api/settings       { settings } -> saved, not applied
//   POST /admin/api/apply          { settings, retire } -> RunPod endpoints
//                                  created / patched (/ deleted), routes live
//   POST /admin/api/probe/<name>   a running worker's /v1/residency; its
//                                  measured bytes are kept (never wakes one)
//   POST /admin/api/warm/<name>    /ping through the endpoint (starts one)
//   POST /admin/api/stop/<name>    max workers 0 (ends its workers; the
//                                  gateway answers 503 for its encoders)
//   POST /admin/api/resume/<name>  max workers back to the placement's
//
// Only RunPod endpoints named te-* are ever changed or deleted, and a
// delete happens only on an apply with `retire: true`. Worker env carries
// WEIGHTS_TOKEN; it is never returned to the page.

import { place, diff, merge, fingerprint, workerEnv, POOLS, TIER_ORDER, GB } from "../placement/policy.js";
import PAGE from "./admin_page.js";

const MANAGED = /^te-/;
let cached = { at: 0, applied: null };

export async function applied(env) {
  if (!env.PLACEMENT) return null;
  if (Date.now() - cached.at < 15000) return cached.applied;
  const value = await env.PLACEMENT.get("applied", "json");
  cached = { at: Date.now(), applied: value };
  return value;
}

export function forget() {
  cached = { at: 0, applied: null };
}

// The origin for an encoder: the applied placement's endpoint, else the
// ORIGIN_* var (deployments before the placement).
export async function originFor(env, id, originVar) {
  const a = await applied(env);
  if (a?.routes) {
    const name = a.routes[id];
    const rid = name && a.endpoints?.[name]?.runpod_id;
    return rid ? `https://${rid}.api.runpod.ai` : null;
  }
  return env[originVar(id)] || null;
}

function json(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", "cache-control": "no-store" },
  });
}

function same(got, want) {
  if (got.length !== want.length) return false;
  let diff = 0;
  for (let i = 0; i < want.length; i++) diff |= got.charCodeAt(i) ^ want.charCodeAt(i);
  return diff === 0;
}

async function rp(env, method, path, body) {
  const base = env.RUNPOD_API_BASE || "https://api.runpod.io/v2";
  const res = await fetch(base + path, {
    method,
    headers: { authorization: `Bearer ${env.RUNPOD_API_KEY || ""}`, "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  if (!res.ok) throw new Error(`RunPod ${method} ${path}: ${res.status} ${scrub(text).slice(0, 300)}`);
  return text ? JSON.parse(text) : {};
}

function scrub(text) {
  return String(text).replace(/("WEIGHTS_TOKEN"\s*:\s*")[^"]*/g, "$1<redacted>");
}

function publicEndpoint(e) {
  const env = { ...(e.env || {}) };
  delete env.WEIGHTS_TOKEN;
  return {
    id: e.id, name: e.name, image: e.image, gpu: e.gpu, workers: e.workers, disk: e.disk,
    version: e.version, env,
  };
}

async function health(env, rid) {
  try {
    const base = env.RUNPOD_HEALTH_BASE || "https://api.runpod.ai/v2";
    const res = await fetch(`${base}/${rid}/health`, {
      headers: { authorization: `Bearer ${env.RUNPOD_API_KEY || ""}` },
    });
    return res.ok ? await res.json() : { error: `health ${res.status}` };
  } catch (e) {
    return { error: String(e.message || e) };
  }
}

async function balance(env) {
  try {
    const res = await fetch(env.RUNPOD_GRAPHQL || "https://api.runpod.io/graphql", {
      method: "POST",
      headers: { authorization: `Bearer ${env.RUNPOD_API_KEY || ""}`, "content-type": "application/json" },
      body: JSON.stringify({ query: "query { myself { clientBalance currentSpendPerHr } }" }),
    });
    const body = await res.json();
    return body?.data?.myself ?? null;
  } catch {
    return null;
  }
}

function encodersOf(catalog, registry) {
  const byId = Object.fromEntries(registry.map((r) => [r.encoder_id, r]));
  return Object.entries(catalog.encoders).map(([id, e]) => ({
    id,
    bytes: e.bytes,
    gpu_bytes: e.gpu_bytes,
    dim: byId[id]?.dim,
    max_tokens: byId[id]?.max_tokens,
    consumers: byId[id]?.models?.join(", "),
  }));
}

async function liveEndpoints(env) {
  const list = (await rp(env, "GET", "/serverless")).endpoints ?? [];
  return list.filter((e) => MANAGED.test(e.name || ""));
}

export async function admin(request, env, url, { catalog, registry, gateway }) {
  if (url.pathname === "/admin" || url.pathname === "/admin/") {
    return new Response(PAGE, {
      headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" },
    });
  }
  if (!env.ADMIN_TOKEN || !same(request.headers.get("authorization") || "", `Bearer ${env.ADMIN_TOKEN}`)) {
    return json({ error: "unauthorized" }, 401);
  }
  if (!env.PLACEMENT) return json({ error: "no PLACEMENT KV binding" }, 500);
  const route = url.pathname.slice("/admin/api/".length);
  const encoders = encodersOf(catalog, registry);
  const measured = (await env.PLACEMENT.get("measured", "json")) ?? {};
  const saved = (await env.PLACEMENT.get("settings", "json")) ?? null;
  const current = (await env.PLACEMENT.get("applied", "json")) ?? null;
  const body = request.method === "POST" ? await request.json().catch(() => ({})) : {};
  const image = env.WORKER_IMAGE || current?.image || "";

  try {
    if (route === "state" && request.method === "GET") {
      const settings = merge(saved ?? current?.settings);
      const preview = place(encoders, settings, measured);
      let live = [];
      let liveError = null;
      try {
        live = await liveEndpoints(env);
      } catch (e) {
        liveError = String(e.message || e);
      }
      const healths = await Promise.all(live.map((e) => health(env, e.id)));
      return json({
        gateway,
        image,
        pools: POOLS,
        tiers: TIER_ORDER,
        encoders,
        measured,
        settings,
        saved: !!saved,
        applied: current,
        preview: { ...preview, diff: diff({ ...preview, image }, current) },
        live: live.map((e, i) => ({ ...publicEndpoint(e), health: healths[i] })),
        live_error: liveError,
        balance: await balance(env),
        log: (await env.PLACEMENT.get("log", "json")) ?? [],
      });
    }
    if (route === "preview" && request.method === "POST") {
      const p = place(encoders, body.settings, measured);
      return json({ ...p, diff: diff(withImage(p, image), current) });
    }
    if (route === "settings" && request.method === "POST") {
      const settings = merge(body.settings);
      await env.PLACEMENT.put("settings", JSON.stringify(settings));
      return json({ ok: true, settings });
    }
    if (route === "apply" && request.method === "POST") {
      if (!image) return json({ error: "no WORKER_IMAGE" }, 500);
      if (!env.WEIGHTS_TOKEN) return json({ error: "no WEIGHTS_TOKEN" }, 500);
      const settings = merge(body.settings ?? saved ?? current?.settings);
      const desired = withImage(place(encoders, settings, measured), image);
      const log = [];
      const result = await reconcile(env, desired, current, {
        gateway, retire: !!body.retire, log,
      });
      const record = {
        version: (current?.version ?? 0) + 1,
        applied_at: new Date().toISOString(),
        image,
        settings,
        endpoints: result.endpoints,
        routes: result.routes,
        unplaced: desired.unplaced,
      };
      await env.PLACEMENT.put("settings", JSON.stringify(settings));
      await env.PLACEMENT.put("applied", JSON.stringify(record));
      const logs = (await env.PLACEMENT.get("log", "json")) ?? [];
      logs.unshift({ at: record.applied_at, version: record.version, lines: log });
      await env.PLACEMENT.put("log", JSON.stringify(logs.slice(0, 20)));
      forget();
      return json({ ok: true, applied: record, log });
    }
    const probe = route.match(/^probe\/([\w-]+)$/);
    if (probe && request.method === "POST") {
      const ep = current?.endpoints?.[probe[1]];
      if (!ep?.runpod_id) return json({ error: "not an applied endpoint" }, 404);
      const h = await health(env, ep.runpod_id);
      const ready = (h?.workers?.ready ?? 0) + (h?.workers?.running ?? 0) + (h?.workers?.idle ?? 0);
      if (!ready && !body.wake) return json({ ok: false, reason: "no worker running (probe never wakes one)", health: h });
      const res = await fetch(`https://${ep.runpod_id}.api.runpod.ai/v1/residency`, {
        headers: { authorization: `Bearer ${env.RUNPOD_API_KEY || ""}` },
      });
      if (!res.ok) return json({ ok: false, reason: `residency ${res.status}`, health: h });
      const residency = await res.json();
      const next = { ...measured };
      const gpu = Object.fromEntries(encoders.map((e) => [e.id, e.gpu_bytes]));
      // Kept only when plausible: 60 % of the header estimate or more (a
      // load that overlapped an eviction's frees reads low).
      for (const e of residency.encoders ?? []) {
        if (e.measured_bytes && e.measured_bytes >= (gpu[e.encoder_id] ?? 0) * 0.6) next[e.encoder_id] = e.measured_bytes;
      }
      await env.PLACEMENT.put("measured", JSON.stringify(next));
      return json({ ok: true, residency, health: h });
    }
    const scale = route.match(/^(stop|resume)\/([\w-]+)$/);
    if (scale && request.method === "POST") {
      const ep = current?.endpoints?.[scale[2]];
      if (!ep?.runpod_id) return json({ error: "not an applied endpoint" }, 404);
      const max = scale[1] === "stop" ? 0 : ep.max_workers;
      await rp(env, "PATCH", `/serverless/${ep.runpod_id}`, {
        workers: { min: 0, max, idleTimeout: ep.idle_s, initTimeout: 1800 },
      });
      return json({ ok: true, max_workers: max });
    }
    const warm = route.match(/^warm\/([\w-]+)$/);
    if (warm && request.method === "POST") {
      const ep = current?.endpoints?.[warm[1]];
      if (!ep?.runpod_id) return json({ error: "not an applied endpoint" }, 404);
      const res = await fetch(`https://${ep.runpod_id}.api.runpod.ai/ping`, {
        headers: { authorization: `Bearer ${env.RUNPOD_API_KEY || ""}` },
      });
      return json({ ok: res.ok, status: res.status });
    }
    return json({ error: "not found" }, 404);
  } catch (e) {
    return json({ error: String(e.message || e) }, 502);
  }
}

function withImage(p, image) {
  for (const ep of Object.values(p.endpoints)) ep.image = image;
  return p;
}

// Make RunPod match `desired`: create or patch each endpoint (one named
// like it is adopted), and with `retire` delete te-* endpoints it no longer
// names. Returns the endpoints with their RunPod ids and the routes.
export async function reconcile(env, desired, current, { gateway, retire, log }) {
  const live = await liveEndpoints(env);
  const byName = Object.fromEntries(live.map((e) => [e.name, e]));
  const out = {};
  for (const [name, ep] of Object.entries(desired.endpoints)) {
    const old = current?.endpoints?.[name];
    const envVars = workerEnv(name, ep, { gateway, weightsToken: env.WEIGHTS_TOKEN });
    const spec = {
      env: envVars,
      image: ep.image,
      disk: ep.disk_gb,
      gpu: { pools: ep.pools, count: 1, minCudaVersion: "13.0" },
      workers: { min: 0, max: ep.max_workers, idleTimeout: ep.idle_s, initTimeout: 1800 },
    };
    const existing = byName[name];
    if (existing) {
      if (old?.runpod_id === existing.id && fingerprint(old) === fingerprint(ep)) {
        log.push(`${name}: unchanged (${existing.id})`);
      } else {
        await rp(env, "PATCH", `/serverless/${existing.id}`, spec);
        log.push(`${name}: updated ${existing.id} (${ep.ids.length} encoders, ${ep.pools.join(" ")}); new workers pick it up`);
      }
      out[name] = { ...ep, runpod_id: existing.id };
      continue;
    }
    const tpl = await rp(env, "POST", "/templates", {
      name: `${name}-${Date.now().toString(36)}`,
      image: ep.image,
      serverless: true,
      disk: ep.disk_gb,
      ports: ["8790/http"],
      env: envVars,
    });
    const created = await rp(env, "POST", "/serverless", {
      name,
      type: "LOAD_BALANCER",
      templateId: tpl.id,
      gpu: spec.gpu,
      workers: spec.workers,
      scaling: { type: "REQUEST_COUNT", requestCount: 4 },
      flashboot: "FLASHBOOT",
    });
    log.push(`${name}: created ${created.id} (${ep.ids.length} encoders, ${ep.pools.join(" ")})`);
    out[name] = { ...ep, runpod_id: created.id };
  }
  for (const e of live) {
    if (desired.endpoints[e.name]) continue;
    if (!retire) {
      log.push(`${e.name}: no longer placed; kept (${e.id}); apply with retire to delete it`);
      continue;
    }
    await rp(env, "DELETE", `/serverless/${e.id}`);
    log.push(`${e.name}: deleted ${e.id}`);
  }
  return { endpoints: out, routes: desired.routes };
}

export { GB };
