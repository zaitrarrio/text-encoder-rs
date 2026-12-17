// node --test deploy/cloudflare/blockcache.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { MIB, parseRange, serveCached } from "./blockcache.js";

// A fake Cache API (caches.default) and R2 binding that count their calls.
function world(size) {
  const bytes = new Uint8Array(size).map((_, i) => (i * 7 + (i >> 9)) % 256);
  const store = new Map();
  const stats = { r2: [], puts: 0 };
  globalThis.caches = {
    default: {
      async match(req) {
        const b = store.get(req.url);
        return b ? new Response(b) : undefined;
      },
      async put(req, res) {
        assert.equal(req.method, "GET");
        assert.match(res.headers.get("cache-control"), /max-age=/);
        store.set(req.url, new Uint8Array(await res.arrayBuffer()));
        stats.puts++;
      },
    },
  };
  const waits = [];
  const ctx = { waitUntil: (p) => waits.push(p) };
  const env = {
    WEIGHTS_CACHE_BLOCK_MB: "1",
    WEIGHTS: {
      async get(key, { range }) {
        stats.r2.push([range.offset, range.length]);
        return { body: new Blob([bytes.slice(range.offset, range.offset + range.length)]).stream() };
      },
    },
  };
  const file = { key: "weights/x/model.safetensors", size, sha256: "ab".repeat(32) };
  const get = async (range, method = "GET") => {
    const headers = range ? { range } : {};
    const res = await serveCached(new Request("https://gw/_weights/obj/k", { method, headers }), env, ctx, "https://gw", file);
    const body = method === "HEAD" ? null : new Uint8Array(await res.arrayBuffer());
    await Promise.all(waits.splice(0));
    return { res, body };
  };
  return { bytes, stats, get, store };
}

test("ranges are parsed like HTTP's single byte ranges", () => {
  assert.equal(parseRange(null, 10), null);
  assert.deepEqual(parseRange("bytes=0-0", 10), [0, 0]);
  assert.deepEqual(parseRange("bytes=3-", 10), [3, 9]);
  assert.deepEqual(parseRange("bytes=-4", 10), [6, 9]);
  assert.deepEqual(parseRange("bytes=5-99", 10), [5, 9]);
  assert.equal(parseRange("bytes=10-12", 10), "invalid");
  assert.equal(parseRange("bytes=4-2", 10), "invalid");
  assert.equal(parseRange("items=0-1", 10), "invalid");
});

test("a range across blocks is served exactly, then from the cache alone", async () => {
  const w = world(3 * MIB + 12345);
  const a = MIB - 100, b = 2 * MIB + 50;
  const first = await w.get(`bytes=${a}-${b}`);
  assert.equal(first.res.status, 206);
  assert.equal(first.res.headers.get("content-range"), `bytes ${a}-${b}/${3 * MIB + 12345}`);
  assert.equal(first.res.headers.get("x-weights-cache"), "miss");
  assert.deepEqual(first.body, w.bytes.slice(a, b + 1));
  assert.deepEqual(w.stats.r2, [[0, MIB], [MIB, MIB], [2 * MIB, MIB]]);
  assert.equal(w.stats.puts, 3);

  const again = await w.get(`bytes=${a + 7}-${b - 7}`);
  assert.equal(again.res.headers.get("x-weights-cache"), "hit");
  assert.deepEqual(again.body, w.bytes.slice(a + 7, b - 6));
  assert.equal(w.stats.r2.length, 3);

  const tail = await w.get(`bytes=${2 * MIB + 1}-`);
  assert.equal(tail.res.headers.get("x-weights-cache"), "partial");
  assert.deepEqual(tail.body, w.bytes.slice(2 * MIB + 1));
  assert.deepEqual(w.stats.r2.at(-1), [3 * MIB, 12345]);
});

test("whole files, probes, HEAD and unsatisfiable ranges", async () => {
  const w = world(2 * MIB + 3);
  const whole = await w.get(null);
  assert.equal(whole.res.status, 200);
  assert.equal(whole.res.headers.get("content-length"), String(2 * MIB + 3));
  assert.deepEqual(whole.body, w.bytes);
  const probe = await w.get("bytes=0-0");
  assert.equal(probe.res.headers.get("content-range"), `bytes 0-0/${2 * MIB + 3}`);
  assert.deepEqual(probe.body, w.bytes.slice(0, 1));
  const head = await w.get(null, "HEAD");
  assert.equal(head.res.headers.get("content-length"), String(2 * MIB + 3));
  const bad = await w.get(`bytes=${2 * MIB + 3}-`);
  assert.equal(bad.res.status, 416);
  assert.equal(bad.res.headers.get("content-range"), `bytes */${2 * MIB + 3}`);
});

test("cache keys carry the file's version and block size", async () => {
  const w = world(MIB + 1);
  await w.get(null);
  const keys = [...w.store.keys()];
  assert.equal(keys.length, 2);
  for (const k of keys) assert.match(k, /^https:\/\/gw\/_weights\/cache\/abababababababab\/1048576\/[01]\/weights\/x\/model\.safetensors$/);
});
