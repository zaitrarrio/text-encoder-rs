// node --test deploy/cloudflare/presign.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import gateway from "./gateway.js";
import { presignGet, r2Presigner, uriEncode } from "./presign.js";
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

test("with R2 credentials a plan lists presigned R2 URLs, never the secret", async () => {
  const env = {
    WEIGHTS_TOKEN: "weights-token-xxxxxxxxxxxxxx",
    R2_ACCESS_KEY_ID: "ak-test",
    R2_SECRET_ACCESS_KEY: "sk-test-very-secret",
    R2_ACCOUNT_ID: "acc",
  };
  const res = await gateway.fetch(
    new Request("https://text-encoding.media.gia.sh/_weights/plan/te-small", {
      headers: { "x-weights-token": env.WEIGHTS_TOKEN },
    }),
    env,
  );
  assert.equal(res.status, 200);
  assert.equal(res.headers.get("x-weights-source"), "r2-presigned");
  assert.equal(res.headers.get("cache-control"), "no-store");
  const body = await res.text();
  assert.ok(!body.includes("sk-test-very-secret"));
  const lines = body.trim().split("\n");
  const files = catalog.workers["te-small"].ids.flatMap((id) => catalog.encoders[id].files);
  assert.equal(lines.length, files.length);
  for (const [i, f] of files.entries()) {
    const u = new URL(lines[i].split(" ")[0]);
    assert.equal(u.host, "acc.r2.cloudflarestorage.com");
    assert.equal(decodeURIComponent(u.pathname), `/fv-weights/${f.key}`);
    assert.match(u.searchParams.get("X-Amz-Signature"), /^[0-9a-f]{64}$/);
    assert.equal(+lines[i].split(" ")[1], f.size);
  }
});
