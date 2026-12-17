// text-encoding.media.gia.sh gateway.
//
// The encoder id is the path (encoder_core::naming):
//   POST /v1/{model}/{recipe}@vN/encode | prefetch | checkin
//   GET  /v1/{model}/{recipe}@vN/health
//   GET  /v1/encoders, GET /health
// Legacy paths (/{alias}/v1/..., ids before the convention) are rewritten
// to the current id.
//
// An id's origin is its endpoint in the applied placement (KV PLACEMENT,
// set from /admin: deploy/cloudflare/admin.js, deploy/placement/policy.js);
// before any placement was applied, the Worker var named by rule: ORIGIN_ +
// the id upper-cased with / . - @ as _ (origin_var below;
// ORIGIN_QWEN2_5_VL_7B_KANDINSKY5_V1). The origin gets the canonical path
// unchanged.
//
// Auth: callers send `Authorization: Bearer <AUTH_TOKEN>` (Worker secret), or a
// token of `AUTH_TOKENS_EXTRA` (one per caller of its own, revocable alone).
// For a RunPod load-balancing origin (*.api.runpod.ai) the gateway swaps
// in RUNPOD_API_KEY (Worker secret), so the RunPod key never leaves the
// Worker; other origins get the caller's header unchanged and enforce
// their own AUTH_TOKEN. A scale-to-zero origin answers "no workers
// available" while a worker starts: the gateway retries for up to
// COLD_START_S (default 90) seconds, then answers 503 with Retry-After.
// Check-ins are answered here from the registry, so they never wake a GPU.
//
// Weights for the workers (deploy/runpod/catalog.json): a worker's
// entrypoint reads GET /_weights/plan/<id> and fetches the listed files with
// weights-rs. With WEIGHTS_CACHE_URL (var) and WEIGHTS_CACHE_SIGN_KEY (the
// cache's SIGN_KEY, secret) each line is weights-rs's cache Worker
// (`weights-cache`: 16 MiB pieces in sharded Durable Objects, R2 behind
// them) with a `fallback=` that weights-rs switches to when the cache fails:
// a presigned R2 GET when the R2 S3 credentials are set (secrets
// R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY, var R2_ACCOUNT_ID), else
// /_weights/obj/<R2 key> here. Without the cache, the line is
// /_weights/obj/<R2 key> alone (Range GETs through the WEIGHTS binding to R2
// fv-weights). The plan and /_weights/obj need `x-weights-token:
// <WEIGHTS_TOKEN>` (Worker secret); only catalog keys are listed or served.
// A plan holds credentials until its URLs expire: never logged.

import catalog from "../runpod/catalog.json" with { type: "json" };
import { admin, originFor } from "./admin.js";
import { cacheUrl, r2Presigner } from "./presign.js";

const CATALOG_KEYS = new Set(
  Object.values(catalog.encoders).flatMap((e) => e.files.map((f) => f.key)),
);

// Ids before the naming convention, by their old path alias.
const LEGACY = {
  "umt5-xxl": "umt5-xxl/wan@v1",
  "t5-xxl": "t5-v1.1-xxl/default@v1",
  "t5-11b": "t5-11b/cosmos@v1",
  "t5-base": "t5-base/stable-audio@v1",
  "gemma-4": "gemma-4-12b/ltx2.5@v1",
  "gemma-3-12b": "gemma-3-12b/ltx2@v1",
  "gemma-2-2b-sana": "gemma-2-2b/sana@v1",
  "qwen3-vl-32b": "qwen3-vl-32b/h3@v1",
  "qwen3-vl-8b-h3": "qwen3-vl-8b/h3-recovered@v1",
  "qwen3-vl-4b-lingbot": "qwen3-vl-4b/lingbot@v1",
  "qwen2.5-vl-7b-hunyuan15": "qwen2.5-vl-7b/hunyuan1.5@v1",
  "qwen2.5-vl-7b-kandinsky5": "qwen2.5-vl-7b/kandinsky5@v1",
  "qwen3-4b-zimage": "qwen3-4b/z-image@v1",
  "qwen3-4b-flux2": "qwen3-4b/flux2-klein@v1",
  "qwen3-8b-flux2": "qwen3-8b/flux2-klein@v1",
  "mistral3-24b-flux2": "mistral-small-3.1-24b/flux2-dev@v1",
  "byt5-small": "byt5-small/default@v1",
  "byt5-small-glyph": "byt5-small/glyph@v1",
  "clip-l": "clip-vit-l-14/default@v1",
  "clip-l-pooled": "clip-vit-l-14/pooled@v1",
  "clip-l-sd3": "clip-vit-l-14/sd3@v1",
  "clip-g-sd3": "clip-vit-bigg-14/sd3@v1",
  "openclip-h14": "clip-vit-h-14-dfn5b/mmaudio@v1",
};

// Kept in step with encoder_cuda::PRESETS (a test there checks it).
const REGISTRY = [
  { encoder_id: "umt5-xxl/wan@v1", dim: 4096, max_tokens: 512,
    models: ["fastwan", "longlive", "fastvideo-rs (Wan", "LongCat)"] },
  { encoder_id: "t5-v1.1-xxl/default@v1", dim: 4096, max_tokens: 512,
    models: ["fastvideo-rs (Flux", "SD3.5", "LTX-1)"] },
  { encoder_id: "t5-11b/cosmos@v1", dim: 1024, max_tokens: 512,
    models: ["fastvideo-rs (Cosmos)"] },
  { encoder_id: "qwen3-vl-32b/h3@v1", dim: 5120, max_tokens: 1024,
    models: ["h3-rs", "fastvideo-rs (H3)"] },
  { encoder_id: "gemma-4-12b/ltx2.5@v1", dim: 49 * 3840, max_tokens: 1024,
    models: ["ltx-rs", "fastvideo-rs (LTX-2.5)"] },
  { encoder_id: "gemma-3-12b/ltx2@v1", dim: 49 * 3840, max_tokens: 1024,
    models: ["fastvideo-rs (LTX-2 / 2.3)"] },
  { encoder_id: "qwen3-vl-8b/h3-recovered@v1", dim: 5120, max_tokens: 1024,
    models: ["fastvideo-rs (H3 recovered 8B)"] },
  { encoder_id: "qwen3-vl-4b/lingbot@v1", dim: 2560, max_tokens: 37698,
    models: ["fastvideo-rs (Lingbot)"] },
  { encoder_id: "qwen2.5-vl-7b/hunyuan1.5@v1", dim: 3584, max_tokens: 1108,
    models: ["fastvideo-rs (HunyuanVideo 1.5)"] },
  { encoder_id: "qwen2.5-vl-7b/kandinsky5@v1", dim: 3584, max_tokens: 641,
    models: ["fastvideo-rs (Kandinsky 5)"] },
  { encoder_id: "qwen3-4b/z-image@v1", dim: 2560, max_tokens: 512,
    models: ["fastvideo-rs (Z-Image)"] },
  { encoder_id: "qwen3-4b/flux2-klein@v1", dim: 3 * 2560, max_tokens: 512,
    models: ["fastvideo-rs (Flux2 klein 4B)"] },
  { encoder_id: "qwen3-8b/flux2-klein@v1", dim: 3 * 4096, max_tokens: 512,
    models: ["fastvideo-rs (Flux2 klein 9B)"] },
  { encoder_id: "mistral-small-3.1-24b/flux2-dev@v1", dim: 3 * 5120, max_tokens: 512,
    models: ["fastvideo-rs (Flux2 dev)"] },
  { encoder_id: "gemma-2-2b/sana@v1", dim: 2304, max_tokens: 600,
    models: ["fastvideo-rs (SANA-Video)"] },
  { encoder_id: "byt5-small/default@v1", dim: 1472, max_tokens: 256,
    models: ["fastvideo-rs (GLM-Image)"] },
  { encoder_id: "byt5-small/glyph@v1", dim: 1472, max_tokens: 256,
    models: ["fastvideo-rs (HunyuanVideo 1.5)"] },
  { encoder_id: "clip-vit-l-14/default@v1", dim: 768, max_tokens: 77,
    models: ["fastvideo-rs (Stable Audio fallback)"] },
  { encoder_id: "clip-vit-l-14/pooled@v1", dim: 768, max_tokens: 77,
    models: ["fastvideo-rs (Flux", "Kandinsky 5)"] },
  { encoder_id: "clip-vit-l-14/sd3@v1", dim: 768, max_tokens: 77,
    models: ["fastvideo-rs (SD3.5)"] },
  { encoder_id: "clip-vit-bigg-14/sd3@v1", dim: 1280, max_tokens: 77,
    models: ["fastvideo-rs (SD3.5)"] },
  { encoder_id: "clip-vit-h-14-dfn5b/mmaudio@v1", dim: 1024, max_tokens: 77,
    models: ["fastvideo-rs (MMAudio)"] },
  { encoder_id: "t5-base/stable-audio@v1", dim: 768, max_tokens: 128,
    models: ["fastvideo-rs (Stable Audio Open)"] },
];

const BY_ID = Object.fromEntries(REGISTRY.map((e) => [e.encoder_id, e]));

// encoder_core::naming::dir_name: a multi-encoder worker's directory per id.
export function dirName(id) {
  return id.replace(/[/@]/g, "_");
}

export function originVar(id) {
  return "ORIGIN_" + id.toUpperCase().replace(/[/.\-@]/g, "_");
}

// Path -> { id, action } (action: encode | prefetch | checkin | health),
// or null when the path names no encoder.
export function splitPath(pathname) {
  const path = pathname.replace(/%40/gi, "@");
  let m = path.match(/^\/v1\/([^/]+)\/([^/]+@[^/]+)\/([a-z]+)$/);
  if (m) return { id: `${m[1]}/${m[2]}`, action: m[3] };
  m = path.match(/^\/([^/]+)\/(?:v1\/([a-z]+)|(health))$/);
  if (m && m[1] !== "v1") {
    const alias = m[1].split("@")[0];
    const id = LEGACY[alias];
    if (id) return { id, action: m[2] || m[3] };
    return { id: m[1], action: m[2] || m[3] };
  }
  return null;
}

function json(body, status = 200, headers = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", ...headers },
  });
}

function listing() {
  return REGISTRY.map((e) => ({ ...e, path: `/v1/${e.encoder_id}` }));
}

function same(got, want) {
  if (got.length !== want.length) return false;
  let diff = 0;
  for (let i = 0; i < want.length; i++) diff |= got.charCodeAt(i) ^ want.charCodeAt(i);
  return diff === 0;
}

// AUTH_TOKEN, or one of AUTH_TOKENS_EXTRA (a secret, tokens separated by
// spaces or commas): a caller of its own (a benchmark pod) gets a token that
// can be revoked without rotating everyone's. Extra tokens under 24
// characters are ignored.
function authorized(request, env) {
  const got = request.headers.get("authorization") || "";
  const extra = String(env.AUTH_TOKENS_EXTRA || "").split(/[\s,]+/).filter((t) => t.length >= 24);
  let ok = false;
  for (const t of [env.AUTH_TOKEN, ...extra]) if (t && same(got, `Bearer ${t}`)) ok = true;
  return ok;
}

const cacheOn = (env) => !!(env.WEIGHTS_CACHE_URL && env.WEIGHTS_CACHE_SIGN_KEY);

// R2 is add-only, so an object's etag is read once per isolate.
const ETAGS = new Map();
export const forgetEtags = () => ETAGS.clear();
async function etagOf(env, key) {
  if (!ETAGS.has(key)) {
    const head = await env.WEIGHTS.head(key);
    if (!head) throw new Error(`R2 has no ${key}`);
    ETAGS.set(key, { etag: head.etag, size: head.size });
  }
  return ETAGS.get(key);
}

// One weights-rs plan line: `SOURCE SIZE DEST [sha256=HEX] [fallback=SOURCE]`.
async function planLine(env, url, f, prefix) {
  const gateway = `${url.origin}/_weights/obj/${f.key}`;
  const tail = [f.sha256 ? `sha256=${f.sha256}` : ""];
  let src = gateway;
  if (cacheOn(env)) {
    const { etag, size } = await etagOf(env, f.key);
    if (size !== f.size) throw new Error(`${f.key}: R2 has ${size} bytes, the catalog ${f.size}`);
    const hours = Number(env.WEIGHTS_CACHE_HOURS) || 12;
    const exp = Math.floor(Date.now() / 1000) + Math.round(hours * 3600);
    src = await cacheUrl({ base: env.WEIGHTS_CACHE_URL, key: f.key, exp, size, etag, secret: env.WEIGHTS_CACHE_SIGN_KEY });
    const presign = r2Presigner(env);
    tail.push(`fallback=${presign ? await presign(f.key) : gateway}`);
  }
  return [src, f.size, prefix + f.dest, ...tail].filter(Boolean).join(" ");
}

// GET /_weights/plan/<worker | id>: weights-rs plan lines for its files.
// GET|HEAD /_weights/obj/<key>: one catalog object, Range honoured.
export async function weights(request, env, url) {
  if (!env.WEIGHTS_TOKEN || !same(request.headers.get("x-weights-token") || "", env.WEIGHTS_TOKEN)) {
    return json({ error: "unauthorized" }, 401);
  }
  const rest = decodeURIComponent(url.pathname.slice("/_weights/".length));
  if (rest.startsWith("plan/")) {
    // A worker (several ids, each under <dir_name(id)>/) or one id (flat).
    const name = rest.slice("plan/".length);
    const worker = catalog.workers[name];
    const parts = worker
      ? worker.ids.map((id) => [catalog.encoders[id], `${dirName(id)}/`])
      : [[catalog.encoders[name], ""]];
    if (!parts[0][0]) return json({ error: "no weights for that worker or encoder" }, 404);
    const files = parts.flatMap(([entry, prefix]) => entry.files.map((f) => [f, prefix]));
    let lines;
    try {
      lines = await Promise.all(files.map(([f, prefix]) => planLine(env, url, f, prefix)));
    } catch (e) {
      return json({ error: String(e.message || e) }, 502);
    }
    return new Response(lines.join("\n") + "\n", {
      headers: {
        "content-type": "text/plain",
        "cache-control": "no-store",
        "x-weights-source": cacheOn(env) ? (r2Presigner(env) ? "cache+r2" : "cache+gateway") : "gateway",
      },
    });
  }
  if (rest.startsWith("obj/")) {
    const key = rest.slice("obj/".length);
    if (!CATALOG_KEYS.has(key)) return json({ error: "not in the catalog" }, 404);
    if (request.method === "HEAD") {
      const head = await env.WEIGHTS.head(key);
      if (!head) return json({ error: "missing" }, 404);
      return new Response(null, { headers: { "content-length": String(head.size), "accept-ranges": "bytes" } });
    }
    const ranged = request.headers.has("range");
    const obj = await env.WEIGHTS.get(key, ranged ? { range: request.headers } : {});
    if (!obj) return json({ error: "missing" }, 404);
    const headers = { "accept-ranges": "bytes", "content-type": "application/octet-stream" };
    if (ranged && obj.range) {
      const offset = obj.range.offset ?? 0;
      const length = obj.range.length ?? obj.size - offset;
      headers["content-range"] = `bytes ${offset}-${offset + length - 1}/${obj.size}`;
      headers["content-length"] = String(length);
      return new Response(obj.body, { status: 206, headers });
    }
    headers["content-length"] = String(obj.size);
    return new Response(obj.body, { headers });
  }
  return json({ error: "not found" }, 404);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function cold(res) {
  if (![502, 503, 504, 400, 429].includes(res.status)) return false;
  const text = await res.clone().text();
  return res.status !== 400 || /no workers/i.test(text);
}

async function proxy(request, env, id, action, origin) {
  const target = new URL(origin);
  target.pathname = `/v1/${id}/${action}`;
  const headers = new Headers(request.headers);
  if (target.hostname.endsWith(".api.runpod.ai")) {
    headers.set("authorization", `Bearer ${env.RUNPOD_API_KEY || ""}`);
  }
  const body = request.method === "GET" ? null : await request.arrayBuffer();
  const deadline = Date.now() + 1000 * Number(env.COLD_START_S || 90);
  for (let attempt = 0; ; attempt++) {
    const res = await fetch(target, { method: request.method, headers, body });
    if (!(await cold(res))) return res;
    if (Date.now() + 5000 > deadline) {
      return json(
        { error: `encoder ${id} is starting (scaled to zero); retry shortly`, cold_start: true },
        503,
        { "retry-after": "15" },
      );
    }
    await sleep(Math.min(2000 * (attempt + 1), 8000));
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/" || url.pathname === "/health") {
      return json({ status: "ok", service: "text-encoding", encoders: listing() });
    }
    if (url.pathname === "/admin" || url.pathname.startsWith("/admin/")) {
      return admin(request, env, url, { catalog, registry: REGISTRY, gateway: url.origin });
    }
    if (url.pathname.startsWith("/_weights/")) {
      return weights(request, env, url);
    }
    if (url.pathname === "/v1/encoders") {
      return json({ encoders: listing() });
    }
    const hit = splitPath(url.pathname);
    if (!hit) return json({ error: "not found", encoders: listing() }, 404);
    const { id, action } = hit;
    const entry = BY_ID[id];
    if (!entry) return json({ error: `unknown encoder ${id}`, encoders: listing() }, 404);
    if (!["encode", "prefetch", "checkin", "health"].includes(action)) {
      return json({ error: `unknown action ${action}` }, 404);
    }
    const origin = await originFor(env, id, originVar);
    if (action === "health") {
      return json({ status: origin ? "ok" : "not_deployed", encoder_id: id, deployed: !!origin });
    }
    if (!authorized(request, env)) return json({ error: "unauthorized" }, 401);
    if (!origin) {
      return json({ error: `encoder ${id} is registered but not deployed yet`, use_by_default: false }, 501);
    }
    if (action === "checkin") {
      let client = "unknown";
      try {
        client = (await request.json()).client || client;
      } catch {}
      return json({
        status: "ok", client, encoder_id: id, path: `/v1/${id}`, dim: entry.dim,
        max_tokens: entry.max_tokens, backend: "cuda", use_by_default: true,
      });
    }
    return proxy(request, env, id, action, origin);
  },
};
