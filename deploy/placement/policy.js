// Placement policy: which RunPod serverless endpoint serves which encoder.
//
// Three endpoint types (tiers) by default, each a list of RunPod GPU pools:
//   small     cards up to an RTX 4090 (16–24 GB)
//   standard  an RTX 4090 up to 80 GB
//   large     an RTX PRO 6000 (96 GB) or greater
// An encoder goes to the smallest tier whose largest card holds it alone
// (its need: the measured device bytes when a worker has reported them,
// else the estimate from the weights' headers, `gpu_bytes`, ×1.1 for
// activations, + 0.3 GB). Every encoder of a tier shares that tier's one
// endpoint (`te-<tier>`): a worker loads encoders on demand and evicts the
// least recently used within its card (encoder-server `residency`), so a
// tier holds more encoders than fit at once. With `spill_up` (default),
// while a tier's encoders cannot all be resident on its largest card, its
// largest encoder moves up a tier if every card there still holds all it
// then serves at once. An endpoint asks only for the
// tier's cards that hold its largest encoder; when one of its cards holds
// every encoder at once it asks only for those (`resident`). With
// `endpoints_per_tier[t] > 1` a tier's encoders are split first-fit
// decreasing into that many endpoints (`te-<tier>-2`, …) by the tier's
// largest card. Pins move an encoder to a tier or an endpoint, mark it hot
// (preloaded at boot, before the others) or take it out of service.
//
// Pure: no I/O. The gateway (deploy/cloudflare/gateway.js) runs it for the
// admin page and stores its result in KV; deploy/placement/policy.test.mjs
// holds it.

export const GB = 1e9;

// RunPod serverless GPU pools: device memory and what they are.
export const POOLS = {
  AMPERE_16: { gb: 16, label: "RTX A4000 / A4500" },
  AMPERE_24: { gb: 24, label: "RTX 3090 / A5000" },
  ADA_24: { gb: 24, label: "RTX 4090" },
  ADA_32_PRO: { gb: 32, label: "RTX 5090" },
  AMPERE_48: { gb: 48, label: "RTX A6000 / A40" },
  ADA_48_PRO: { gb: 48, label: "L40 / L40S / RTX 6000 Ada" },
  AMPERE_80: { gb: 80, label: "A100 80 GB" },
  ADA_80_PRO: { gb: 80, label: "H100 80 GB" },
  BLACKWELL_96: { gb: 96, label: "RTX PRO 6000" },
  HOPPER_141: { gb: 141, label: "H200" },
};

export const TIER_ORDER = ["small", "standard", "large"];

export const DEFAULT_SETTINGS = {
  tiers: {
    small: { label: "up to an RTX 4090", pools: ["AMPERE_16", "AMPERE_24", "ADA_24"] },
    standard: {
      label: "RTX 4090 up to 80 GB",
      pools: ["ADA_24", "ADA_32_PRO", "AMPERE_48", "ADA_48_PRO", "AMPERE_80", "ADA_80_PRO"],
    },
    large: { label: "RTX PRO 6000 or greater", pools: ["BLACKWELL_96", "HOPPER_141"] },
  },
  endpoints_per_tier: { small: 1, standard: 1, large: 1 },
  spill_up: true,
  max_workers: 1,
  idle_s: 120,
  // Per encoder: { tier?, endpoint?, hot?, disabled? }.
  pins: {},
};

// What a card leaves for resident encoders: encoder-server's default
// GPU_BUDGET_GB (92 % of the device less 1.5 GB).
export function usable(gb) {
  return gb * 0.92 - 1.5;
}

export function need(enc, measured) {
  const m = measured?.[enc.id];
  if (m) return m * 1.1;
  return (enc.gpu_bytes ?? enc.bytes) * 1.1 + 0.3 * GB;
}

function tierCap(settings, tier) {
  const gbs = (settings.tiers[tier]?.pools ?? []).map((p) => POOLS[p]?.gb ?? 0);
  return gbs.length ? usable(Math.max(...gbs)) * GB : 0;
}

function tierFloor(settings, tier) {
  const gbs = (settings.tiers[tier]?.pools ?? []).map((p) => POOLS[p]?.gb ?? 0);
  return gbs.length ? usable(Math.min(...gbs)) * GB : 0;
}

export function merge(settings) {
  const s = structuredClone(DEFAULT_SETTINGS);
  if (!settings) return s;
  for (const [k, v] of Object.entries(settings)) {
    if (k === "tiers" || k === "endpoints_per_tier") s[k] = { ...s[k], ...v };
    else s[k] = v;
  }
  return s;
}

// encoders: [{ id, bytes, gpu_bytes }] (catalog order); measured: { id:
// bytes }. Returns { endpoints: { name: {...} }, routes: { id: name },
// unplaced: [{ id, reason }] }.
export function place(encoders, settings, measured = {}) {
  const s = merge(settings);
  const pins = s.pins ?? {};
  const unplaced = [];
  const byTier = Object.fromEntries(TIER_ORDER.map((t) => [t, []]));
  const pinnedTo = {};
  for (const enc of encoders) {
    const pin = pins[enc.id] ?? {};
    if (pin.disabled) {
      unplaced.push({ id: enc.id, reason: "disabled" });
      continue;
    }
    const n = need(enc, measured);
    let tier = pin.tier;
    if (tier && !TIER_ORDER.includes(tier)) tier = undefined;
    if (!tier) tier = TIER_ORDER.find((t) => n <= tierCap(s, t));
    if (!tier) {
      unplaced.push({ id: enc.id, reason: `needs ${(n / GB).toFixed(1)} GB, more than any tier's card` });
      continue;
    }
    if (n > tierCap(s, tier)) {
      unplaced.push({ id: enc.id, reason: `pinned to ${tier}, whose largest card cannot hold it` });
      continue;
    }
    const item = { enc, need: n, hot: !!pin.hot };
    if (pin.endpoint) (pinnedTo[pin.endpoint] ??= { tier, items: [] }).items.push(item);
    else byTier[tier].push(item);
  }

  // Spill up: while a tier's encoders cannot all be resident on its
  // largest card, move its largest encoder (not pinned to the tier) up a
  // tier, if every card of that tier still holds what it then serves.
  if (s.spill_up) {
    const sum = (items) => items.reduce((a, i) => a + i.need, 0);
    for (let t = TIER_ORDER.length - 2; t >= 0; t--) {
      const here = byTier[TIER_ORDER[t]];
      const up = TIER_ORDER[t + 1];
      const upFloor = tierFloor(s, up);
      while (sum(here) > tierCap(s, TIER_ORDER[t])) {
        const movable = here
          .filter((i) => !pins[i.enc.id]?.tier)
          .sort((a, b) => b.need - a.need || a.enc.id.localeCompare(b.enc.id));
        const it = movable[0];
        if (!it || sum(byTier[up]) + it.need > upFloor) break;
        here.splice(here.indexOf(it), 1);
        byTier[up].push(it);
      }
    }
  }

  const groups = {};
  for (const tier of TIER_ORDER) {
    const items = byTier[tier];
    if (!items.length) continue;
    const k = Math.max(1, Math.floor(s.endpoints_per_tier[tier] ?? 1));
    const names = Array.from({ length: k }, (_, i) => (i ? `te-${tier}-${i + 1}` : `te-${tier}`));
    if (k === 1) {
      groups[names[0]] = { tier, items };
      continue;
    }
    // First-fit decreasing into k endpoints by the tier's largest card;
    // whatever does not fit goes to the emptiest endpoint.
    const cap = tierCap(s, tier);
    const bins = names.map((name) => ({ name, items: [], load: 0 }));
    for (const it of [...items].sort((a, b) => b.need - a.need || a.enc.id.localeCompare(b.enc.id))) {
      const bin =
        bins.find((b) => b.load + it.need <= cap) ?? bins.reduce((a, b) => (b.load < a.load ? b : a));
      bin.items.push(it);
      bin.load += it.need;
    }
    for (const b of bins) if (b.items.length) groups[b.name] = { tier, items: b.items };
  }
  for (const [name, g] of Object.entries(pinnedTo)) {
    if (groups[name]) groups[name].items.push(...g.items);
    else groups[name] = g;
  }

  const endpoints = {};
  const routes = {};
  const order = new Map(encoders.map((e, i) => [e.id, i]));
  for (const [name, { tier, items }] of Object.entries(groups)) {
    items.sort((a, b) => order.get(a.enc.id) - order.get(b.enc.id));
    const largest = Math.max(...items.map((i) => i.need));
    const total = items.reduce((a, i) => a + i.need, 0);
    const pools = (s.tiers[tier]?.pools ?? []).filter((p) => usable(POOLS[p].gb) * GB >= largest);
    const whole = pools.filter((p) => usable(POOLS[p].gb) * GB >= total);
    const chosen = whole.length ? whole : pools;
    const floor = Math.min(...chosen.map((p) => usable(POOLS[p].gb) * GB));
    // Preload: hot ones first, then the smallest, while they fit the
    // smallest card the endpoint may get.
    const preload = [];
    let used = 0;
    for (const it of [...items].sort((a, b) => b.hot - a.hot || a.need - b.need)) {
      if (used + it.need > floor) continue;
      preload.push(it.enc.id);
      used += it.need;
    }
    const fileBytes = items.reduce((a, i) => a + i.enc.bytes, 0);
    endpoints[name] = {
      tier,
      ids: items.map((i) => i.enc.id),
      pools: chosen,
      resident: whole.length > 0,
      preload: items.map((i) => i.enc.id).filter((id) => preload.includes(id)),
      need_bytes: Math.round(total),
      largest_bytes: Math.round(largest),
      gpu_gb: Object.fromEntries(items.map((i) => [i.enc.id, +(i.need / GB).toFixed(2)])),
      disk_gb: Math.ceil((fileBytes * 1.1) / GB) + 20,
      max_workers: s.max_workers,
      idle_s: s.idle_s,
    };
    for (const i of items) routes[i.enc.id] = name;
  }
  return { endpoints, routes, unplaced, settings: s };
}

// What an apply would change: endpoints to create, update or retire.
export function diff(desired, applied) {
  const out = { create: [], update: [], retire: [], same: [] };
  const was = applied?.endpoints ?? {};
  for (const [name, ep] of Object.entries(desired.endpoints)) {
    const old = was[name];
    if (!old?.runpod_id) out.create.push(name);
    else if (fingerprint(ep) !== fingerprint(old)) out.update.push(name);
    else out.same.push(name);
  }
  for (const name of Object.keys(was)) if (!desired.endpoints[name]) out.retire.push(name);
  return out;
}

export function fingerprint(ep) {
  return JSON.stringify([ep.ids, ep.pools, ep.preload, ep.gpu_gb, ep.disk_gb, ep.max_workers, ep.idle_s, ep.image]);
}

// The worker's environment for an endpoint.
export function workerEnv(name, ep, { gateway, weightsToken }) {
  return {
    ENCODER_IDS: ep.ids.join(","),
    ENCODER_PRELOAD: ep.preload.length ? ep.preload.join(",") : "none",
    ENCODER_GPU_GB: Object.entries(ep.gpu_gb).map(([id, gb]) => `${id}=${gb}`).join(","),
    BACKEND: "cuda",
    MODEL_DIR: "/models",
    CACHE: "memory",
    PORT: "8790",
    PORT_HEALTH: "8790",
    WEIGHTS_PLAN_BASE: `${gateway}/_weights/plan/`,
    WEIGHTS_TOKEN: weightsToken,
    ENDPOINT_NAME: name,
  };
}
