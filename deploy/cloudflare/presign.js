// AWS Signature V4 query presigning for R2's S3 API (GET only), with
// WebCrypto: no dependencies. A presigned URL is its own authorization:
// the worker sends no Authorization header with it, and the URL is a
// credential until it expires, so it is never logged.

const enc = new TextEncoder();

async function hmac(key, data) {
  const k = await crypto.subtle.importKey(
    "raw",
    typeof key === "string" ? enc.encode(key) : key,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  return new Uint8Array(await crypto.subtle.sign("HMAC", k, enc.encode(data)));
}

const hex = (bytes) => [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");

async function sha256Hex(s) {
  return hex(new Uint8Array(await crypto.subtle.digest("SHA-256", enc.encode(s))));
}

// RFC 3986 percent-encoding as SigV4 wants it (unreserved kept).
export function uriEncode(s, keepSlash = false) {
  return [...enc.encode(s)]
    .map((b) => {
      const c = String.fromCharCode(b);
      if (/[A-Za-z0-9\-._~]/.test(c) || (keepSlash && c === "/")) return c;
      return "%" + b.toString(16).toUpperCase().padStart(2, "0");
    })
    .join("");
}

function amzDate(now) {
  return now.toISOString().replace(/[-:]/g, "").replace(/\.\d{3}/, "");
}

// presignGet({accessKeyId, secretAccessKey, host, path, region, expires, now})
// → "https://host/path?X-Amz-…&X-Amz-Signature=…". `path` starts with "/"
// and is not yet encoded.
export async function presignGet({
  accessKeyId,
  secretAccessKey,
  host,
  path,
  region = "auto",
  expires = 21600,
  now = new Date(),
}) {
  const date = amzDate(now);
  const day = date.slice(0, 8);
  const scope = `${day}/${region}/s3/aws4_request`;
  const query = {
    "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
    "X-Amz-Credential": `${accessKeyId}/${scope}`,
    "X-Amz-Date": date,
    "X-Amz-Expires": String(expires),
    "X-Amz-SignedHeaders": "host",
  };
  const qs = Object.keys(query)
    .sort()
    .map((k) => `${uriEncode(k)}=${uriEncode(query[k])}`)
    .join("&");
  const canonicalPath = uriEncode(path, true);
  const canonical = ["GET", canonicalPath, qs, `host:${host}`, "", "host", "UNSIGNED-PAYLOAD"].join("\n");
  const toSign = ["AWS4-HMAC-SHA256", date, scope, await sha256Hex(canonical)].join("\n");
  let key = await hmac(`AWS4${secretAccessKey}`, day);
  for (const part of [region, "s3", "aws4_request"]) key = await hmac(key, part);
  const signature = hex(await hmac(key, toSign));
  return `https://${host}${canonicalPath}?${qs}&X-Amz-Signature=${signature}`;
}

// The R2 settings from the Worker's env, or null when presigning is off:
// secrets R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY, vars R2_ACCOUNT_ID and
// R2_BUCKET (default fv-weights), R2_PRESIGN_EXPIRES (seconds, default 12 h,
// at most 7 days as S3 allows).
export function r2Presigner(env) {
  if (!env.R2_ACCESS_KEY_ID || !env.R2_SECRET_ACCESS_KEY || !env.R2_ACCOUNT_ID) return null;
  const bucket = env.R2_BUCKET || "fv-weights";
  const host = `${env.R2_ACCOUNT_ID}.r2.cloudflarestorage.com`;
  const expires = Math.min(Math.max(Number(env.R2_PRESIGN_EXPIRES) || 43200, 60), 604800);
  return (key, now) =>
    presignGet({
      accessKeyId: env.R2_ACCESS_KEY_ID,
      secretAccessKey: env.R2_SECRET_ACCESS_KEY,
      host,
      path: `/${bucket}/${key}`,
      expires,
      now,
    });
}

// A signed GET on weights-rs's cache Worker (`weights-cache`, its
// `cache/src/logic.rs` `sign`): HMAC-SHA256(SIGN_KEY,
// "GET\n<key>\n<exp>\n<size>\n<etag>") in hex. Size and etag name the
// object's version, so the cache reads no R2 head and keys its pieces by it.
export async function cacheUrl({ base, key, exp, size, etag, secret }) {
  const msg = `GET\n${key}\n${exp}\n${size}\n${etag}`;
  const sig = hex(await hmac(secret, msg));
  return `${base.replace(/\/+$/, "")}/o/${uriEncode(key, true)}?exp=${exp}&size=${size}&etag=${uriEncode(etag)}&sig=${sig}`;
}
