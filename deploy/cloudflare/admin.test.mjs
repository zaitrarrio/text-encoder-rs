// node --test deploy/cloudflare/admin.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import gateway from "./gateway.js";
import { forget } from "./admin.js";

const RP = "https://rp.test/v2";

function kv() {
  const m = new Map();
  return {
    m,
    async get(k, type) {
      const v = m.get(k);
      return v === undefined ? null : type === "json" ? JSON.parse(v) : v;
    },
    async put(k, v) {
      m.set(k, v);
    },
  };
}

// A fake RunPod (v2 serverless + templates, health, LB origins) and R2.
function runpod(initial = []) {
  const state = { endpoints: initial.map((e) => ({ ...e })), calls: [], n: 0 };
  globalThis.fetch = async (input, init = {}) => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    const method = init.method || "GET";
    const body = typeof init.body === "string" ? JSON.parse(init.body) : undefined;
    const reply = (b, status = 200) => new Response(JSON.stringify(b), { status });
    if (url.href.startsWith(RP)) {
      const path = url.href.slice(RP.length);
      state.calls.push(`${method} ${path}`);
      if (method === "GET" && path === "/serverless") return reply({ endpoints: state.endpoints });
      if (method === "POST" && path === "/templates") return reply({ id: `tpl${++state.n}`, ...body });
      if (method === "POST" && path === "/serverless") {
        const e = { id: `ep${++state.n}`, ...body, env: {} };
        state.endpoints.push(e);
        return reply(e);
      }
      const m = path.match(/^\/serverless\/(\w+)$/);
      if (m && method === "PATCH") {
        const e = state.endpoints.find((x) => x.id === m[1]);
        Object.assign(e, body);
        return reply(e);
      }
      if (m && method === "DELETE") {
        state.endpoints = state.endpoints.filter((x) => x.id !== m[1]);
        return reply({});
      }
      return reply({ error: "unexpected" }, 400);
    }
    if (url.hostname === "health.test") return reply({ workers: { idle: 0, running: 0 } });
    if (url.hostname === "graphql.test") return reply({ data: { myself: { clientBalance: 33.6, currentSpendPerHr: 0.3 } } });
    if (url.hostname.endsWith(".api.runpod.ai")) {
      state.calls.push(`ORIGIN ${url.hostname} ${url.pathname} ${init.headers?.get?.("authorization") ?? ""}`);
      return new Response(new Uint8Array([1, 2, 3]), { status: 200 });
    }
    return reply({ error: `no route ${url.href}` }, 404);
  };
  return state;
}

function environment(extra = {}) {
  return {
    PLACEMENT: kv(),
    ADMIN_TOKEN: "admin-token-123",
    AUTH_TOKEN: "caller",
    WEIGHTS_TOKEN: "weights-secret-xyz",
    RUNPOD_API_KEY: "rp-key",
    RUNPOD_API_BASE: RP,
    RUNPOD_HEALTH_BASE: "https://health.test/v2",
    RUNPOD_GRAPHQL: "https://graphql.test/",
    WORKER_IMAGE: "ghcr.io/x/text-encoder-rs:cuda-abc",
    ORIGIN_UMT5_XXL_WAN_V1: "https://legacy.api.runpod.ai",
    ...extra,
  };
}

const call = (env, method, path, body, token = "admin-token-123") =>
  gateway.fetch(
    new Request(`https://gw.test${path}`, {
      method,
      headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: body ? JSON.stringify(body) : undefined,
    }),
    env,
  );

test("the page is public; the API needs the admin token", async () => {
  runpod();
  const env = environment();
  const page = await gateway.fetch(new Request("https://gw.test/admin"), env);
  assert.equal(page.status, 200);
  assert.match(await page.text(), /Text encoders · placement/);
  assert.equal((await call(env, "GET", "/admin/api/state", null, "nope")).status, 401);
  assert.equal((await call(env, "GET", "/admin/api/state", null, "caller")).status, 401);
  const res = await call(env, "GET", "/admin/api/state");
  assert.equal(res.status, 200);
  const state = await res.json();
  assert.equal(state.balance.clientBalance, 33.6);
  assert.deepEqual(Object.keys(state.preview.endpoints).sort(), ["te-large", "te-small", "te-standard"]);
  assert.deepEqual(state.preview.diff.create.sort(), ["te-large", "te-small", "te-standard"]);
});

test("apply creates the endpoints, routes move to them, a second apply changes nothing", async () => {
  forget();
  const rp = runpod([
    { id: "old1", name: "te-t5", env: { WEIGHTS_TOKEN: "weights-secret-xyz" } },
    { id: "keep", name: "studio" },
  ]);
  const env = environment();
  // Before any apply, the ORIGIN_* var routes.
  await call(env, "POST", "/v1/umt5-xxl/wan@v1/encode", { prompt: "x" }, "caller");
  assert.ok(rp.calls.some((c) => c.startsWith("ORIGIN legacy.api.runpod.ai /v1/umt5-xxl/wan@v1/encode Bearer rp-key")));

  const res = await call(env, "POST", "/admin/api/apply", { settings: {} });
  assert.equal(res.status, 200);
  const { applied, log } = await res.json();
  assert.equal(applied.version, 1);
  assert.equal(rp.calls.filter((c) => c === "POST /serverless").length, 3);
  assert.ok(log.some((l) => l.includes("te-t5: no longer placed; kept")));
  assert.ok(rp.endpoints.find((e) => e.id === "old1"), "not deleted without retire");
  const small = applied.endpoints["te-small"];
  const created = rp.endpoints.find((e) => e.name === "te-small");
  assert.equal(small.runpod_id, created.id);
  assert.deepEqual(created.gpu.pools, small.pools);

  forget();
  rp.calls.length = 0;
  await call(env, "POST", "/v1/umt5-xxl/wan@v1/encode", { prompt: "x" }, "caller");
  const route = applied.routes["umt5-xxl/wan@v1"];
  assert.ok(rp.calls.some((c) => c.startsWith(`ORIGIN ${applied.endpoints[route].runpod_id}.api.runpod.ai`)));

  rp.calls.length = 0;
  const again = await (await call(env, "POST", "/admin/api/apply", {})).json();
  assert.equal(again.applied.version, 2);
  assert.ok(!rp.calls.some((c) => c.startsWith("POST") || c.startsWith("PATCH")), rp.calls.join("\n"));
});

test("a pin patches the endpoint; retire deletes only te-* endpoints no longer placed", async () => {
  forget();
  const rp = runpod([{ id: "old1", name: "te-t5" }, { id: "keep", name: "studio" }]);
  const env = environment();
  await call(env, "POST", "/admin/api/apply", { settings: {} });
  rp.calls.length = 0;
  const res = await call(env, "POST", "/admin/api/apply", {
    settings: { pins: { "t5-base/stable-audio@v1": { tier: "standard" } } },
    retire: true,
  });
  const { applied, log } = await res.json();
  assert.equal(applied.routes["t5-base/stable-audio@v1"], "te-standard");
  assert.ok(rp.calls.some((c) => c.startsWith("PATCH /serverless/")));
  assert.ok(rp.calls.includes("DELETE /serverless/old1"));
  assert.ok(!rp.calls.includes("DELETE /serverless/keep"));
  assert.ok(log.includes("te-t5: deleted old1"));
  const std = rp.endpoints.find((e) => e.name === "te-standard");
  assert.ok(std.env.ENCODER_IDS.includes("t5-base/stable-audio@v1"));
});

test("the worker's WEIGHTS_TOKEN never reaches the page", async () => {
  forget();
  runpod([{ id: "e1", name: "te-small", env: { WEIGHTS_TOKEN: "weights-secret-xyz", ENCODER_IDS: "a" } }]);
  const env = environment();
  const text = await (await call(env, "GET", "/admin/api/state")).text();
  assert.ok(!text.includes("weights-secret-xyz"));
  assert.ok(text.includes("ENCODER_IDS"));
  const applied = await (await call(env, "POST", "/admin/api/apply", {})).text();
  assert.ok(!applied.includes("weights-secret-xyz"));
});

test("probe never wakes a scaled-to-zero worker", async () => {
  forget();
  const rp = runpod();
  const env = environment();
  await call(env, "POST", "/admin/api/apply", {});
  rp.calls.length = 0;
  const res = await (await call(env, "POST", "/admin/api/probe/te-small", {})).json();
  assert.equal(res.ok, false);
  assert.match(res.reason, /never wakes/);
  assert.ok(!rp.calls.some((c) => c.startsWith("ORIGIN")));
});

test("stop and resume set an endpoint's max workers", async () => {
  forget();
  const rp = runpod();
  const env = environment();
  await call(env, "POST", "/admin/api/apply", {});
  const id = rp.endpoints.find((e) => e.name === "te-large").id;
  assert.equal((await (await call(env, "POST", "/admin/api/stop/te-large", {})).json()).max_workers, 0);
  assert.equal(rp.endpoints.find((e) => e.id === id).workers.max, 0);
  assert.equal((await (await call(env, "POST", "/admin/api/resume/te-large", {})).json()).max_workers, 1);
  assert.equal(rp.endpoints.find((e) => e.id === id).workers.max, 1);
  assert.equal((await call(env, "POST", "/admin/api/stop/te-nope", {})).status, 404);
});
