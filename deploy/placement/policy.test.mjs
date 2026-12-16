// node --test deploy/placement/policy.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { place, diff, need, usable, workerEnv, POOLS, GB, DEFAULT_SETTINGS } from "./policy.js";

const catalog = JSON.parse(readFileSync(new URL("../runpod/catalog.json", import.meta.url)));
const encoders = Object.entries(catalog.encoders).map(([id, e]) => ({ id, bytes: e.bytes, gpu_bytes: e.gpu_bytes }));
const enc = (id, gpuGb) => ({ id, bytes: gpuGb * GB, gpu_bytes: gpuGb * GB });

test("the catalog's encoders all carry a GPU estimate", () => {
  for (const e of encoders) assert.ok(e.gpu_bytes > 0, e.id);
});

test("by default: three endpoint types, every encoder served once", () => {
  const p = place(encoders, {});
  assert.deepEqual(Object.keys(p.endpoints).sort(), ["te-large", "te-small", "te-standard"]);
  assert.deepEqual(p.unplaced, []);
  const served = Object.values(p.endpoints).flatMap((e) => e.ids).sort();
  assert.deepEqual(served, encoders.map((e) => e.id).sort());
  for (const [id, name] of Object.entries(p.routes)) assert.ok(p.endpoints[name].ids.includes(id));
});

test("an endpoint asks only for its tier's cards that hold its largest encoder", () => {
  const p = place(encoders, {});
  for (const ep of Object.values(p.endpoints)) {
    for (const pool of ep.pools) {
      assert.ok(DEFAULT_SETTINGS.tiers[ep.tier].pools.includes(pool), `${pool} in ${ep.tier}`);
      assert.ok(usable(POOLS[pool].gb) * GB >= ep.largest_bytes, `${pool} holds the largest`);
    }
  }
  // small is cards up to an RTX 4090; large an RTX PRO 6000 or greater.
  assert.ok(p.endpoints["te-small"].pools.every((x) => POOLS[x].gb <= 24));
  assert.ok(p.endpoints["te-large"].pools.every((x) => POOLS[x].gb >= 96));
  // The 32B H3 encoder gets the large card to itself (spill up), and the
  // preload of every endpoint fits its smallest card.
  assert.deepEqual(p.endpoints["te-large"].ids, ["qwen3-vl-32b/h3@v1"]);
  for (const ep of Object.values(p.endpoints)) {
    const floor = Math.min(...ep.pools.map((x) => usable(POOLS[x].gb))) * GB;
    const pre = ep.preload.reduce((a, id) => a + ep.gpu_gb[id] * GB, 0);
    assert.ok(pre <= floor + 1e6, `${ep.tier} preload fits`);
  }
});

test("an encoder goes to the smallest tier that holds it; spill_up off keeps it there", () => {
  const encs = [enc("a/x@v1", 2), enc("b/x@v1", 30), enc("c/x@v1", 60)];
  const p = place(encs, { spill_up: false });
  assert.equal(p.routes["a/x@v1"], "te-small");
  assert.equal(p.routes["b/x@v1"], "te-standard");
  assert.equal(p.routes["c/x@v1"], "te-standard");
  assert.equal(p.endpoints["te-standard"].resident, false); // 30 + 60 > an 80 GB card
  assert.equal(place([enc("d/x@v1", 100)], {}).routes["d/x@v1"], "te-large");
  const q = place(encs, {});
  assert.equal(q.routes["c/x@v1"], "te-large"); // spilled: standard is now resident
  assert.equal(q.endpoints["te-standard"].resident, true);
  // No spill when the tier above would no longer hold its encoders at once.
  const r = place([...encs, enc("d/x@v1", 80)], {});
  assert.equal(r.routes["c/x@v1"], "te-standard");
});

test("pins: tier, endpoint, hot, disabled", () => {
  const encs = [enc("a/x@v1", 2), enc("b/x@v1", 3), enc("c/x@v1", 30)];
  const p = place(encs, {
    pins: {
      "a/x@v1": { tier: "large" },
      "b/x@v1": { disabled: true },
      "c/x@v1": { endpoint: "te-h3" },
    },
  });
  assert.equal(p.routes["a/x@v1"], "te-large");
  assert.equal(p.routes["b/x@v1"], undefined);
  assert.deepEqual(p.unplaced, [{ id: "b/x@v1", reason: "disabled" }]);
  assert.equal(p.routes["c/x@v1"], "te-h3");
  assert.equal(p.endpoints["te-h3"].tier, "standard");
  const tooBig = place([enc("z/x@v1", 60)], { pins: { "z/x@v1": { tier: "small" } } });
  assert.match(tooBig.unplaced[0].reason, /cannot hold it/);
  const huge = place([enc("z/x@v1", 300)], {});
  assert.match(huge.unplaced[0].reason, /more than any tier/);
  // A hot encoder is preloaded before smaller ones.
  const hot = place([enc("a/x@v1", 1), enc("b/x@v1", 2), enc("c/x@v1", 15)], { pins: { "c/x@v1": { hot: true } }, spill_up: false });
  assert.ok(hot.endpoints["te-small"].preload.includes("c/x@v1"));
});

test("endpoints_per_tier splits a tier first-fit decreasing", () => {
  const encs = Array.from({ length: 6 }, (_, i) => enc(`e${i}/x@v1`, 12));
  const p = place(encs, { endpoints_per_tier: { small: 3 }, spill_up: false });
  assert.deepEqual(Object.keys(p.endpoints).sort(), ["te-small", "te-small-2", "te-small-3"]);
  for (const ep of Object.values(p.endpoints)) assert.equal(ep.ids.length, 2);
});

test("measured bytes replace the estimate", () => {
  const e = enc("a/x@v1", 10);
  assert.ok(Math.abs(need(e, {}) - (10 * 1.1 + 0.3) * GB) < 1);
  assert.ok(Math.abs(need(e, { "a/x@v1": 30 * GB }) - 33 * GB) < 1);
  assert.equal(place([e], {}, { "a/x@v1": 30 * GB }).routes["a/x@v1"], "te-standard");
});

test("diff and the worker's environment", () => {
  const p = place([enc("a/x@v1", 2), enc("b/x@v1", 30)], {});
  const d0 = diff(p, null);
  assert.deepEqual(d0.create.sort(), ["te-small", "te-standard"]);
  const applied = { endpoints: { "te-small": { ...p.endpoints["te-small"], runpod_id: "r1" }, "te-old": { runpod_id: "r9" } } };
  const d1 = diff(p, applied);
  assert.deepEqual(d1, { create: ["te-standard"], update: [], retire: ["te-old"], same: ["te-small"] });
  const env = workerEnv("te-small", p.endpoints["te-small"], { gateway: "https://g", weightsToken: "t" });
  assert.equal(env.ENCODER_IDS, "a/x@v1");
  assert.equal(env.ENCODER_GPU_GB, "a/x@v1=2.5");
  assert.equal(env.WEIGHTS_PLAN_BASE, "https://g/_weights/plan/");
  assert.equal(env.ENCODER_PRELOAD, "a/x@v1");
});
