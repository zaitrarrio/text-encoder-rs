// text-encoding.media.gia.sh gateway: path-based routing to one encoder
// deployment per model family. The path prefix is stripped before
// proxying, so origins see plain /v1/encode etc. (they also accept the
// prefixed form, so the gateway is optional for internal callers).
//
// Origins are Worker vars (wrangler.toml [vars] or dashboard):
//   ORIGIN_UMT5_XXL   e.g. https://umt5-encoder-xxxx.run.app
//   ORIGIN_T5_XXL     e.g. https://t5-encoder-xxxx.run.app
//   ORIGIN_QWEN3_VL   H3 Qwen3-VL deployment
//   ORIGIN_GEMMA_4    LTX-2.5 Gemma 4 deployment
//   ORIGIN_CLIP_L     optional
//
// Auth passes through untouched: origins enforce AUTH_TOKEN.

const ROUTES = {
  "umt5-xxl": "ORIGIN_UMT5_XXL",
  "t5-xxl": "ORIGIN_T5_XXL",
  "qwen3-vl-32b": "ORIGIN_QWEN3_VL",
  "gemma-4": "ORIGIN_GEMMA_4",
  "clip-l": "ORIGIN_CLIP_L",
};

const REGISTRY = [
  { encoder_id: "umt5-xxl@v1", path: "/umt5-xxl", dim: 4096, max_tokens: 512,
    models: ["wan", "fastwan", "strobe", "fastvideo-rs (wan)"] },
  { encoder_id: "t5-xxl@v1", path: "/t5-xxl", dim: 4096, max_tokens: 512,
    models: ["ltx-rs (LTX-1)", "fastvideo-rs (ltx-1)"] },
  { encoder_id: "gemma-4@v1", path: "/gemma-4", dim: 49 * 3840, max_tokens: 1024,
    models: ["ltx-rs (LTX-2.5)", "fastvideo-rs (ltx)"] },
  { encoder_id: "qwen3-vl-32b@v1", path: "/qwen3-vl-32b", dim: 5120, max_tokens: 1024,
    models: ["h3-rs", "fastvideo-rs (h3)"] },
];

function json(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const [, first, ...rest] = url.pathname.split("/");

    if (url.pathname === "/" || url.pathname === "/health") {
      return json({ status: "ok", service: "text-encoding", encoders: REGISTRY });
    }
    if (url.pathname === "/v1/encoders") {
      return json({ encoders: REGISTRY });
    }

    const varName = ROUTES[first];
    if (!varName) {
      return json({ error: `unknown encoder path /${first}`, encoders: REGISTRY }, 404);
    }
    const origin = env[varName];
    if (!origin) {
      return json(
        { error: `encoder /${first} is registered but not deployed yet`, use_by_default: false },
        501,
      );
    }
    const target = new URL(origin);
    target.pathname = "/" + rest.join("/");
    target.search = url.search;
    return fetch(new Request(target, request));
  },
};
