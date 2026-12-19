# Gia video requests

Sign in through Gia Auth on https://video.gialabs.sh. Send same-origin JSON to
`/fastwan`, `/ltx`, `/h3`, or `/longlive`. The old encoders host still handles LongLive text jobs. Service bindings use the same POST paths under the video origin. No credentials belong in the JSON.

Use GET /capabilities for routing constraints. Each job takes a nonempty prompt, an optional unsigned 32-bit seed, and a mode. The gateway accepts mode names in any case. Omitting the mode selects T2V. The task alias accepts fl2v, fl2va and ref2v as well. Use either task or mode.

| Mode | Required media | Purpose |
| --- | --- | --- |
| T2V | none | Preserve existing generation, model variants and frame limits |
| I2V | first_image | Start from one image |
| FL2AV | first_image and last_image | Generate video and audio between two keyframes |
| Ref2VA | references | Generate video and audio guided by an ordered array of one to four images |

Use an inline data URI or an object with just mime and b64. Only JPEG and PNG images are accepted. The limits are 1 MiB per image, 3 MiB in total, 4096 pixels per side and 4,300,000 bytes per JSON request. Conditioned prompts have limits of 2000 characters and 4096 UTF-8 bytes. Never include remote URLs, local paths or storage keys. Images and prompts go to the private Studio queue or a dedicated GPU worker. Generated queue outputs are stored in the Studio bucket.

## Rendering paths

| Requested family | Conditioned renderer | Frames |
| --- | --- | --- |
| H3 | h3-plug4, all three image modes | 124 |
| LTX | ltx25-distill-sol for one or two keyframes, ltx25-ref2v for a single reference | 9–121, step 8 |
| FastWan | fastwan22-ti2v-5b for I2V | 9–161, step 4 |
| LongLive | dedicated text generation only | 1–120 for T2V |

Conditioned shots support landscape (default) and portrait. Resolution is 832×480 or 480×832, except for LTX reference shots at 1280×720 or 720×1280. The Studio queue maps H3 I2V to FL2VA with the first image only. To permit H3 Plug4 for unsupported modes (including multiple LTX references), send allow_fallback set to true and omit model and frames. Otherwise the gateway returns 422 before billing. An incompatible model pin or frame count returns 400. There is no automatic retry across providers.

```js
// first and last are data URIs prepared from the user's keyframes.
async function shot(first, last) {
  const body = {mode:'FL2AV', prompt:'The snowfall slows. Hold on the warm window.',
    first_image:first, last_image:last, orientation:'portrait', seed:1101};
  let r=await fetch('/h3',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(body)});
  const deadline=Date.now()+20*60_000;
  while(r.status===202){
    const {poll}=await r.json();
    if(!/^\/h3\/jobs\/[\w-]{4,120}\/[0-9a-f]{64}$/.test(poll))throw Error('Invalid poll path');
    if(Date.now()>deadline)throw Object.assign(Error('Resume with GET only'),{poll});
    await new Promise(resolve=>setTimeout(resolve,4000));
    r=await fetch(poll,{cache:'no-store'});
  }
  if(!r.ok||r.headers.get('Content-Type')?.split(';')[0]!=='video/mp4')throw Error('Review job before retrying');
  return r.blob();
}
```

HTTP 202 supplies a signed poll path bound to the requesting principal, family and queue. Keep it private. Follow it on the same origin with the original identity. Never repeat the submission on a timeout or transport failure. A completed job returns video/mp4. X-Gia-Renderer identifies the actual model. No queued request uses the FastWan T2V streaming protocol. Legacy LongLive jobs retain their signed poll path.

POST the same body to /{family}/prepare to learn the transport and actual model. Queued conditioning validates configuration without launching a job. Dedicated prepare can warm a paid worker. The flags GIA_H3_CONDITIONING and GIA_LTX_CONDITIONING default to off. Set them to 1 only after deploying compatible dedicated images and confirming mounted weights. LTX portrait and reference shots continue through Studio. On the current release, GIA_LTX_CONDITIONING is set to 1 for the digest-pinned 94b6ebcd runtime; H3 conditioning remains disabled pending mounted reference-weight and live GPU validation. Setting GIA_LTX_CONDITIONING to 0 returns landscape I2V/FL2AV to the Studio queue. T2V behavior is independent of these flags.

Run `node --test media.test.mjs conditioning.test.mjs` from this directory. Tests use synthetic media and mocked transports.
