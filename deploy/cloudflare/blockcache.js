// Weights through the Worker with Cloudflare's cache in front of R2.
//
// An object is cached as fixed, aligned blocks (WEIGHTS_CACHE_BLOCK_MB,
// default 64 MiB; one Cache API entry each, far under its per-object cap),
// so any byte range a downloader asks for (weights-rs splits files into
// ranges and steals tails at arbitrary offsets) is served from the blocks
// that cover it: cached blocks from the data centre's cache, missing ones
// read from R2 once and put in the cache while they stream to the caller.
// The cache is per data centre: workers that start near each other share
// it. R2 is add-only and the catalog pins each key's size (and SHA-256
// where it has one), which go into the cache key, so a block never goes
// stale.

export const MIB = 1024 * 1024;

export function blockSize(env) {
  const mb = Number(env.WEIGHTS_CACHE_BLOCK_MB) || 64;
  return Math.min(Math.max(Math.round(mb), 1), 256) * MIB;
}

// Parse a single "bytes=a-b" / "bytes=a-" / "bytes=-n" range against size.
// Returns [first, last] inclusive, null for no Range, "invalid" when it
// cannot be satisfied (416).
export function parseRange(header, size) {
  if (!header) return null;
  const m = /^bytes=(\d*)-(\d*)$/.exec(header.trim());
  if (!m || (m[1] === "" && m[2] === "")) return "invalid";
  let first, last;
  if (m[1] === "") {
    const n = Number(m[2]);
    if (n === 0) return "invalid";
    first = Math.max(size - n, 0);
    last = size - 1;
  } else {
    first = Number(m[1]);
    last = m[2] === "" ? size - 1 : Math.min(Number(m[2]), size - 1);
  }
  if (first > last || first >= size) return "invalid";
  return [first, last];
}

function cacheKey(origin, file, i, block) {
  const v = file.sha256 ? file.sha256.slice(0, 16) : `s${file.size}`;
  return new Request(`${origin}/_weights/cache/${v}/${block}/${i}/${file.key}`);
}

// Skip `skip` bytes of a stream, then pass `take` bytes and stop.
function slice(stream, skip, take) {
  const reader = stream.getReader();
  return new ReadableStream({
    async pull(controller) {
      while (take > 0) {
        const { value, done } = await reader.read();
        if (done) throw new Error("block ended early");
        let chunk = value;
        if (skip > 0) {
          if (chunk.byteLength <= skip) {
            skip -= chunk.byteLength;
            continue;
          }
          chunk = chunk.subarray(skip);
          skip = 0;
        }
        if (chunk.byteLength > take) chunk = chunk.subarray(0, take);
        take -= chunk.byteLength;
        controller.enqueue(chunk);
        if (take === 0) {
          reader.cancel().catch(() => {});
          controller.close();
        }
        return;
      }
      controller.close();
    },
    cancel(reason) {
      return reader.cancel(reason);
    },
  });
}

// GET|HEAD one catalog file through the block cache.
// file: {key, size, sha256?}; ctx: the fetch handler's ExecutionContext.
export async function serveCached(request, env, ctx, origin, file) {
  const base = {
    "accept-ranges": "bytes",
    "content-type": "application/octet-stream",
    "cache-control": "no-store",
  };
  const range = parseRange(request.headers.get("range"), file.size);
  if (range === "invalid") {
    return new Response(null, { status: 416, headers: { ...base, "content-range": `bytes */${file.size}` } });
  }
  const [first, last] = range || [0, file.size - 1];
  const length = last - first + 1;
  const headers = { ...base, "content-length": String(length) };
  if (range) headers["content-range"] = `bytes ${first}-${last}/${file.size}`;
  const status = range ? 206 : 200;
  if (request.method === "HEAD") return new Response(null, { status, headers });

  const block = blockSize(env);
  const cache = globalThis.caches && caches.default;
  const firstBlock = Math.floor(first / block);
  const lastBlock = Math.floor(last / block);
  const ids = [];
  for (let i = firstBlock; i <= lastBlock; i++) ids.push(i);
  // Look every covering block up first (a request spans one or two), so
  // the response can say whether it came from the cache.
  const cached = cache ? await Promise.all(ids.map((i) => cache.match(cacheKey(origin, file, i, block)))) : ids.map(() => undefined);
  const hits = cached.filter(Boolean).length;
  headers["x-weights-cache"] = hits === ids.length ? "hit" : hits === 0 ? "miss" : "partial";

  // The bytes of block i, from the cache or from R2 (then put in the cache).
  async function blockBody(n) {
    const i = ids[n];
    if (cached[n]) return cached[n].body;
    const start = i * block;
    const len = Math.min(block, file.size - start);
    const obj = await env.WEIGHTS.get(file.key, { range: { offset: start, length: len } });
    if (!obj || !obj.body) throw new Error(`R2 has no ${file.key}`);
    if (!cache) return obj.body;
    const [mine, theirs] = obj.body.tee();
    const put = cache.put(
      cacheKey(origin, file, i, block),
      new Response(theirs, {
        headers: {
          "content-type": "application/octet-stream",
          "content-length": String(len),
          "cache-control": "public, max-age=2592000, immutable",
        },
      }),
    );
    if (ctx && ctx.waitUntil) ctx.waitUntil(put.catch(() => {}));
    else put.catch(() => {});
    return mine;
  }

  let n = 0;
  let current = null;
  const body = new ReadableStream({
    async pull(controller) {
      for (;;) {
        if (!current) {
          if (n >= ids.length) {
            controller.close();
            return;
          }
          const start = ids[n] * block;
          const end = Math.min(start + block, file.size) - 1;
          const skip = Math.max(first, start) - start;
          const take = Math.min(last, end) - Math.max(first, start) + 1;
          current = slice(await blockBody(n), skip, take).getReader();
          n++;
        }
        const { value, done } = await current.read();
        if (done) {
          current = null;
          continue;
        }
        controller.enqueue(value);
        return;
      }
    },
    cancel(reason) {
      if (current) return current.cancel(reason);
    },
  });
  return new Response(body, { status, headers });
}
