// node --test deploy/cloudflare/gateway.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import gateway, { dirName, originVar, splitPath } from "./gateway.js";
import catalog from "../runpod/catalog.json" with { type: "json" };

const BYTES = new Uint8Array(1000).map((_, i) => i % 251);
const KEY = catalog.encoders["t5-base/stable-audio@v1"].files[0].key;
const env = {
  AUTH_TOKEN: "caller-token-xxxxxxxxxxxxxxxx",
  WEIGHTS_TOKEN: "weights-token-xxxxxxxxxxxxxx",
  WEIGHTS: {
    async head(key) { return key === KEY ? { size: BYTES.length } : null; },
    async get(key, opts = {}) {
      if (key !== KEY) return null;
      let offset = 0, length = BYTES.length;
      const r = opts.range && opts.range.get("range");
      if (r) {
        const m = r.match(/bytes=(\d+)-(\d+)/);
        offset = +m[1];
        length = +m[2] - offset + 1;
      }
      return { size: BYTES.length, range: r ? { offset, length } : undefined, body: BYTES.slice(offset, offset + length) };
    },
  },
};
const call = (path, headers = {}, method = "GET") =>
  gateway.fetch(new Request(`https://text-encoding.media.gia.sh${path}`, { method, headers }), env);
const W = { "x-weights-token": env.WEIGHTS_TOKEN };

test("weights routes need the weights token", async () => {
  assert.equal((await call("/_weights/plan/t5-base/stable-audio@v1")).status, 401);
  assert.equal((await call("/_weights/plan/t5-base/stable-audio@v1", { "x-weights-token": "nope" })).status, 401);
});

test("a plan lists every catalog file as a weights-rs line", async () => {
  const res = await call("/_weights/plan/t5-base/stable-audio%40v1", W);
  assert.equal(res.status, 200);
  const lines = (await res.text()).trim().split("\n");
  const files = catalog.encoders["t5-base/stable-audio@v1"].files;
  assert.equal(lines.length, files.length);
  for (const [i, f] of files.entries()) {
    const [src, size, dest] = lines[i].split(" ");
    assert.equal(src, `https://text-encoding.media.gia.sh/_weights/obj/${f.key}`);
    assert.equal(+size, f.size);
    assert.equal(dest, f.dest);
    if (f.sha256) assert.ok(lines[i].endsWith(`sha256=${f.sha256}`));
  }
  assert.equal((await call("/_weights/plan/nope/x@v1", W)).status, 404);
});

test("a worker's plan puts each id under its directory", async () => {
  const res = await call("/_weights/plan/te-small", W);
  assert.equal(res.status, 200);
  const dests = (await res.text()).trim().split("\n").map((l) => l.split(" ")[2]);
  const w = catalog.workers["te-small"];
  const want = w.ids.flatMap((id) => catalog.encoders[id].files.map((f) => `${dirName(id)}/${f.dest}`));
  assert.deepEqual(dests, want);
  assert.equal(dirName("umt5-xxl/wan@v1"), "umt5-xxl_wan_v1");
});

test("every id is in exactly one worker", () => {
  const ids = Object.values(catalog.workers).flatMap((w) => w.ids).sort();
  assert.deepEqual(ids, Object.keys(catalog.encoders).sort());
});

test("objects are served by range, and only catalog keys", async () => {
  const res = await call(`/_weights/obj/${KEY}`, { ...W, range: "bytes=10-19" });
  assert.equal(res.status, 206);
  assert.equal(res.headers.get("content-range"), "bytes 10-19/1000");
  assert.deepEqual(new Uint8Array(await res.arrayBuffer()), BYTES.slice(10, 20));
  const whole = await call(`/_weights/obj/${KEY}`, W);
  assert.equal(whole.status, 200);
  assert.equal(whole.headers.get("content-length"), "1000");
  assert.equal((await call("/_weights/obj/weights/h3-base/secret.bin", W)).status, 404);
});

test("ids route by path and origins are named by rule", () => {
  assert.deepEqual(splitPath("/v1/umt5-xxl/wan%40v1/encode"), { id: "umt5-xxl/wan@v1", action: "encode" });
  assert.deepEqual(splitPath("/umt5-xxl/v1/encode"), { id: "umt5-xxl/wan@v1", action: "encode" });
  assert.equal(originVar("qwen2.5-vl-7b/kandinsky5@v1"), "ORIGIN_QWEN2_5_VL_7B_KANDINSKY5_V1");
});

test("every catalog id is a registered encoder", async () => {
  const listed = (await (await call("/v1/encoders")).json()).encoders.map((e) => e.encoder_id);
  for (const id of Object.keys(catalog.encoders)) assert.ok(listed.includes(id), id);
});

test("check-ins take AUTH_TOKEN or a token of AUTH_TOKENS_EXTRA, nothing else", async () => {
  const extra = "extra-token-yyyyyyyyyyyyyyyy";
  const deployed = { ORIGIN_T5_BASE_STABLE_AUDIO_V1: "https://origin.example" };
  const e = { ...env, ...deployed, AUTH_TOKENS_EXTRA: `short, ${extra}` };
  const checkin = (token) =>
    gateway.fetch(new Request("https://text-encoding.media.gia.sh/v1/t5-base/stable-audio@v1/checkin", {
      method: "POST",
      headers: { "content-type": "application/json", ...(token ? { authorization: `Bearer ${token}` } : {}) },
      body: JSON.stringify({ client: "test" }),
    }), e);
  assert.equal((await checkin(env.AUTH_TOKEN)).status, 200);
  assert.equal((await checkin(extra)).status, 200);
  assert.equal((await checkin("short")).status, 401);
  assert.equal((await checkin("")).status, 401);
  assert.equal((await checkin(extra + "x")).status, 401);
  const plain = (token) =>
    gateway.fetch(new Request("https://text-encoding.media.gia.sh/v1/t5-base/stable-audio@v1/checkin", {
      method: "POST", headers: { "content-type": "application/json", authorization: `Bearer ${token}` },
      body: JSON.stringify({ client: "test" }),
    }), { ...env, ...deployed });
  assert.equal((await plain(extra)).status, 401);
});
