// node --test deploy/cloudflare/presign.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import gateway, { forgetEtags } from "./gateway.js";
import { cacheUrl, presignGet, r2Presigner, uriEncode } from "./presign.js";
import catalog from "../runpod/catalog.json" with { type: "json" };

// AWS's published query-string example (S3 SigV4 docs, "Authenticating
// Requests: Using Query Parameters"): GET examplebucket/test.txt.
test("presignGet reproduces AWS's SigV4 query example", async () => {
  const url = await presignGet({
    accessKeyId: "AKIAIOSFODNN7EXAMPLE",
    secretAccessKey: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    host: "examplebucket.s3.amazonaws.com",
    path: "/test.txt",
    region: "us-east-1",
    expires: 86400,
    now: new Date("2013-05-24T00:00:00Z"),
  });
  assert.equal(
    url,
    "https://examplebucket.s3.amazonaws.com/test.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256" +
      "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20130524%2Fus-east-1%2Fs3%2Faws4_request" +
      "&X-Amz-Date=20130524T000000Z&X-Amz-Expires=86400&X-Amz-SignedHeaders=host" +
      "&X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404",
  );
});

test("keys are encoded per segment, slashes kept", () => {
  assert.equal(uriEncode("weights/a b/c+d@1.safetensors", true), "weights/a%20b/c%2Bd%401.safetensors");
  assert.equal(uriEncode("a/b"), "a%2Fb");
});

test("the presigner is off without every R2 setting, and clamps the expiry", async () => {
  assert.equal(r2Presigner({}), null);
  assert.equal(r2Presigner({ R2_ACCESS_KEY_ID: "a", R2_SECRET_ACCESS_KEY: "b" }), null);
  const p = r2Presigner({ R2_ACCESS_KEY_ID: "a", R2_SECRET_ACCESS_KEY: "b", R2_ACCOUNT_ID: "acc", R2_PRESIGN_EXPIRES: "99999999" });
  const u = new URL(await p("weights/x/y.bin"));
  assert.equal(u.host, "acc.r2.cloudflarestorage.com");
  assert.equal(u.pathname, "/fv-weights/weights/x/y.bin");
  assert.equal(u.searchParams.get("X-Amz-Expires"), "604800");
  assert.match(u.searchParams.get("X-Amz-Credential"), /^a\/\d{8}\/auto\/s3\/aws4_request$/);
});

// The same message and key through Python's hmac, as weights-rs's
// scripts/cache/plan.py signs it.
test("cacheUrl signs as weights-cache verifies", async () => {
  const url = await cacheUrl({
    base: "https://weights-cache.example.workers.dev/",
    key: "weights/a b/model.safetensors",
    exp: 1800000000,
    size: 1234,
    etag: "abc123",
    secret: "test-secret",
  });
  assert.equal(
    url,
    "https://weights-cache.example.workers.dev/o/weights/a%20b/model.safetensors" +
      "?exp=1800000000&size=1234&etag=abc123" +
      "&sig=1274b4ea2da1d9be1d0837c5986c087bd0a0d5a2afb7b819f208717e4bb33eec",
  );
});

function planEnv(extra = {}) {
  return {
    WEIGHTS_TOKEN: "weights-token-xxxxxxxxxxxxxx",
    WEIGHTS_CACHE_URL: "https://weights-cache.example.workers.dev",
    WEIGHTS_CACHE_SIGN_KEY: "cache-key-very-secret",
    WEIGHTS: {
      heads: 0,
      async head(key) {
        this.heads++;
        const f = Object.values(catalog.encoders).flatMap((e) => e.files).find((f) => f.key === key);
        return f ? { size: f.size, etag: `etag-${f.size}` } : null;
      },
    },
    ...extra,
  };
}
const plan = (env, name = "te-small") =>
  gateway.fetch(
    new Request(`https://text-encoding.media.gia.sh/_weights/plan/${name}`, {
      headers: { "x-weights-token": env.WEIGHTS_TOKEN },
    }),
    env,
  );
const files = catalog.workers["te-small"].ids.flatMap((id) => catalog.encoders[id].files);

test("with the cache, each line is a signed cache GET with the gateway as fallback", async () => {
  const env = planEnv();
  const res = await plan(env);
  assert.equal(res.status, 200);
  assert.equal(res.headers.get("x-weights-source"), "cache+gateway");
  assert.equal(res.headers.get("cache-control"), "no-store");
  const body = await res.text();
  assert.ok(!body.includes("cache-key-very-secret"));
  const lines = body.trim().split("\n");
  assert.equal(lines.length, files.length);
  for (const [i, f] of files.entries()) {
    const t = lines[i].split(" ");
    const u = new URL(t[0]);
    assert.equal(u.host, "weights-cache.example.workers.dev");
    assert.equal(decodeURIComponent(u.pathname), `/o/${f.key}`);
    assert.equal(u.searchParams.get("size"), String(f.size));
    assert.equal(u.searchParams.get("etag"), `etag-${f.size}`);
    assert.ok(+u.searchParams.get("exp") > Date.now() / 1000 + 11 * 3600);
    assert.match(u.searchParams.get("sig"), /^[0-9a-f]{64}$/);
    assert.equal(+t[1], f.size);
    if (f.sha256) assert.ok(t.includes(`sha256=${f.sha256}`));
    assert.equal(t.at(-1), `fallback=https://text-encoding.media.gia.sh/_weights/obj/${f.key}`);
  }
  // etags are read once per isolate (R2 is add-only)
  const heads = env.WEIGHTS.heads;
  await (await plan(env)).text();
  assert.equal(env.WEIGHTS.heads, heads);
});

test("with R2 credentials too, the fallback is a presigned R2 GET", async () => {
  const env = planEnv({ R2_ACCESS_KEY_ID: "ak-test", R2_SECRET_ACCESS_KEY: "sk-test-very-secret", R2_ACCOUNT_ID: "acc" });
  const res = await plan(env);
  assert.equal(res.headers.get("x-weights-source"), "cache+r2");
  const body = await res.text();
  assert.ok(!body.includes("sk-test-very-secret"));
  for (const [i, line] of body.trim().split("\n").entries()) {
    const fb = new URL(line.split(" ").at(-1).slice("fallback=".length));
    assert.equal(fb.host, "acc.r2.cloudflarestorage.com");
    assert.equal(decodeURIComponent(fb.pathname), `/fv-weights/${files[i].key}`);
  }
});

test("a catalog size R2 does not have fails the plan", async () => {
  const env = planEnv();
  env.WEIGHTS.head = async () => ({ size: 1, etag: "x" });
  forgetEtags();
  const res = await plan(env, "t5-base/stable-audio%40v1");
  assert.equal(res.status, 502);
});
