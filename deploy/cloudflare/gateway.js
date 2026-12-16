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
//   ORIGIN_<PATH>     every other path: the alias upper-cased, `-` / `.`
//                     as `_` (ORIGIN_GEMMA_3_12B, ORIGIN_QWEN2_5_VL_7B_HUNYUAN15, …)
//
// Auth passes through untouched: origins enforce AUTH_TOKEN.

const ROUTES = {
  "umt5-xxl": "ORIGIN_UMT5_XXL",
  "t5-xxl": "ORIGIN_T5_XXL",
  "t5-11b": "ORIGIN_T5_11B",
  "qwen3-vl-32b": "ORIGIN_QWEN3_VL",
  "gemma-4": "ORIGIN_GEMMA_4",
  "gemma-3-12b": "ORIGIN_GEMMA_3_12B",
  "qwen3-vl-8b-h3": "ORIGIN_QWEN3_VL_8B_H3",
  "qwen3-vl-4b-lingbot": "ORIGIN_QWEN3_VL_4B_LINGBOT",
  "qwen2.5-vl-7b-hunyuan15": "ORIGIN_QWEN2_5_VL_7B_HUNYUAN15",
  "qwen2.5-vl-7b-kandinsky5": "ORIGIN_QWEN2_5_VL_7B_KANDINSKY5",
  "qwen3-4b-zimage": "ORIGIN_QWEN3_4B_ZIMAGE",
  "qwen3-4b-flux2": "ORIGIN_QWEN3_4B_FLUX2",
  "qwen3-8b-flux2": "ORIGIN_QWEN3_8B_FLUX2",
  "mistral3-24b-flux2": "ORIGIN_MISTRAL3_24B_FLUX2",
  "gemma-2-2b-sana": "ORIGIN_GEMMA_2_2B_SANA",
  "byt5-small": "ORIGIN_BYT5_SMALL",
  "byt5-small-glyph": "ORIGIN_BYT5_SMALL_GLYPH",
  "clip-l": "ORIGIN_CLIP_L",
  "clip-l-pooled": "ORIGIN_CLIP_L_POOLED",
  "clip-l-sd3": "ORIGIN_CLIP_L_SD3",
  "clip-g-sd3": "ORIGIN_CLIP_G_SD3",
  "openclip-h14": "ORIGIN_OPENCLIP_H14",
  "t5-base": "ORIGIN_T5_BASE",
};

// Kept in step with encoder_cuda::PRESETS (a test there checks it).
const REGISTRY = [
  { encoder_id: "umt5-xxl@v1", path: "/umt5-xxl", dim: 4096, max_tokens: 512,
    models: ["fastwan", "longlive", "fastvideo-rs (Wan", "LongCat)"] },
  { encoder_id: "t5-xxl@v1", path: "/t5-xxl", dim: 4096, max_tokens: 512,
    models: ["fastvideo-rs (Flux", "SD3.5", "LTX-1)"] },
  { encoder_id: "t5-11b@v1", path: "/t5-11b", dim: 1024, max_tokens: 512,
    models: ["fastvideo-rs (Cosmos)"] },
  { encoder_id: "qwen3-vl-32b@v1", path: "/qwen3-vl-32b", dim: 5120, max_tokens: 1024,
    models: ["h3-rs", "fastvideo-rs (H3)"] },
  { encoder_id: "gemma-4@v1", path: "/gemma-4", dim: 49 * 3840, max_tokens: 1024,
    models: ["ltx-rs", "fastvideo-rs (LTX-2.5)"] },
  { encoder_id: "gemma-3-12b@v1", path: "/gemma-3-12b", dim: 49 * 3840, max_tokens: 1024,
    models: ["fastvideo-rs (LTX-2 / 2.3)"] },
  { encoder_id: "qwen3-vl-8b-h3@v1", path: "/qwen3-vl-8b-h3", dim: 5120, max_tokens: 1024,
    models: ["fastvideo-rs (H3 recovered 8B)"] },
  { encoder_id: "qwen3-vl-4b-lingbot@v1", path: "/qwen3-vl-4b-lingbot", dim: 2560, max_tokens: 37698,
    models: ["fastvideo-rs (Lingbot)"] },
  { encoder_id: "qwen2.5-vl-7b-hunyuan15@v1", path: "/qwen2.5-vl-7b-hunyuan15", dim: 3584, max_tokens: 1108,
    models: ["fastvideo-rs (HunyuanVideo 1.5)"] },
  { encoder_id: "qwen2.5-vl-7b-kandinsky5@v1", path: "/qwen2.5-vl-7b-kandinsky5", dim: 3584, max_tokens: 641,
    models: ["fastvideo-rs (Kandinsky 5)"] },
  { encoder_id: "qwen3-4b-zimage@v1", path: "/qwen3-4b-zimage", dim: 2560, max_tokens: 512,
    models: ["fastvideo-rs (Z-Image)"] },
  { encoder_id: "qwen3-4b-flux2@v1", path: "/qwen3-4b-flux2", dim: 3 * 2560, max_tokens: 512,
    models: ["fastvideo-rs (Flux2 klein 4B)"] },
  { encoder_id: "qwen3-8b-flux2@v1", path: "/qwen3-8b-flux2", dim: 3 * 4096, max_tokens: 512,
    models: ["fastvideo-rs (Flux2 klein 9B)"] },
  { encoder_id: "mistral3-24b-flux2@v1", path: "/mistral3-24b-flux2", dim: 3 * 5120, max_tokens: 512,
    models: ["fastvideo-rs (Flux2 dev)"] },
  { encoder_id: "gemma-2-2b-sana@v1", path: "/gemma-2-2b-sana", dim: 2304, max_tokens: 600,
    models: ["fastvideo-rs (SANA-Video)"] },
  { encoder_id: "byt5-small@v1", path: "/byt5-small", dim: 1472, max_tokens: 256,
    models: ["fastvideo-rs (GLM-Image)"] },
  { encoder_id: "byt5-small-glyph@v1", path: "/byt5-small-glyph", dim: 1472, max_tokens: 256,
    models: ["fastvideo-rs (HunyuanVideo 1.5)"] },
  { encoder_id: "clip-l@v1", path: "/clip-l", dim: 768, max_tokens: 77,
    models: ["fastvideo-rs (Stable Audio fallback)"] },
  { encoder_id: "clip-l-pooled@v1", path: "/clip-l-pooled", dim: 768, max_tokens: 77,
    models: ["fastvideo-rs (Flux", "Kandinsky 5)"] },
  { encoder_id: "clip-l-sd3@v1", path: "/clip-l-sd3", dim: 768, max_tokens: 77,
    models: ["fastvideo-rs (SD3.5)"] },
  { encoder_id: "clip-g-sd3@v1", path: "/clip-g-sd3", dim: 1280, max_tokens: 77,
    models: ["fastvideo-rs (SD3.5)"] },
  { encoder_id: "openclip-h14@v1", path: "/openclip-h14", dim: 1024, max_tokens: 77,
    models: ["fastvideo-rs (MMAudio)"] },
  { encoder_id: "t5-base@v1", path: "/t5-base", dim: 768, max_tokens: 128,
    models: ["fastvideo-rs (Stable Audio Open)"] },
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
