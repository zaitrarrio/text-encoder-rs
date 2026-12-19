import {test} from 'node:test';
import assert from 'node:assert/strict';
import {media,serviceMedia} from './media.mjs';
test('private service identity cannot be spoofed through the public router',async t=>{
 const allow={limit:async()=>({success:true})},secret=crypto.randomUUID();
 const e={GIA_SESSION_SECRET:secret,GIA_MODEL_SECRET:secret,RUNPOD_API_KEY:secret,GIA_FASTWAN_ID:'fastwan1',GIA_LONGLIVE_ID:'longlive1',GIA_VIDEO_LIMIT:allow,GIA_TOTAL_LIMIT:allow,GIA_POLL_LIMIT:allow};
 const host='https://encoders.gialabs.sh',p='mcp:'+'a'.repeat(64),q='mcp:'+'b'.repeat(64);
 const emb=new Uint8Array(14+8192);emb.set([69,77,66,49,1,1]);const v=new DataView(emb.buffer);v.setUint32(6,1);v.setUint32(10,4096);
 let calls=0;
 t.mock.method(globalThis,'fetch',async(url)=>{calls++;if(url.endsWith('/ping'))return new Response(null);if(url.endsWith('/embeddings'))return new Response(emb);if(url.endsWith('/run'))return Response.json({status:'IN_QUEUE',id:'job-123'});if(url.endsWith('/status/job-123'))return Response.json({status:'IN_PROGRESS'});throw Error('unexpected')});
 const req=(path,body)=>new Request(host+path,{method:body?'POST':'GET',headers:{'Content-Type':'application/json','X-Gia-Media-Tenant':'a'.repeat(64)},...(body?{body:JSON.stringify(body)}:{})});
 assert.equal((await media(req('/longlive',{prompt:'x'}),e)).status,401);
 assert.equal((await serviceMedia(req('/auth/me'),e,p)).status,404);
 assert.equal((await serviceMedia(req('/internal/weights/x'),e,p)).status,404);
 assert.equal(calls,0);
 const r=await serviceMedia(req('/longlive',{prompt:'x',frames:1}),e,p);
 assert.equal(r.status,202);
 const {poll}=await r.json(),before=calls;
 assert.equal((await serviceMedia(req(poll),e,q)).status,404);
 assert.equal((await serviceMedia(req(poll),e,'studio')).status,404);
 assert.equal((await media(req(poll),e)).status,401);
 assert.equal(calls,before);
 assert.equal((await serviceMedia(req(poll),e,p)).status,202);
});

// Header fixtures exercise the bounded transport contract, not full image decoding
// or GPU generation. Native runtime independently validates/decodes the reference.
const ltxJpegHeader=Buffer.from('ffd8ffc000110801e0034003011100021101031101ffd9','hex');
function ltxPngHeader(width=832,height=480){
 const bytes=Buffer.alloc(33);
 bytes.set([137,80,78,71,13,10,26,10]);bytes.writeUInt32BE(13,8);bytes.write('IHDR',12);
 bytes.writeUInt32BE(width,16);bytes.writeUInt32BE(height,20);bytes[24]=8;bytes[25]=2;
 return bytes;
}
test('only LTX accepts canonical bounded reference bytes, preserves auth and never auto-falls back',async t=>{
 const allow={limit:async()=>({success:true})},secret=crypto.randomUUID();
 const e={GIA_SESSION_SECRET:secret,GIA_MODEL_SECRET:secret,RUNPOD_API_KEY:secret,GIA_LTX_ID:'ltx001',GIA_FASTWAN_ID:'fastwan1',GIA_LONGLIVE_ID:'longlive1',GIA_H3_ID:'h30001',GIA_VIDEO_LIMIT:allow,GIA_TOTAL_LIMIT:allow,GIA_POLL_LIMIT:allow,GIA_TEXT_LIMIT:allow};
 const host='https://video.gialabs.sh',calls=[];
 let generatedError=false;
 t.mock.method(globalThis,'fetch',async(url,init)=>{
  calls.push({url,init});
  if(url.endsWith('/ping'))return new Response(null);
  if(url==='https://ltx001.api.runpod.ai/generate')return generatedError?new Response('provider private detail',{status:503}):new Response('fixture',{headers:{'Content-Type':'video/mp4'}});
  throw Error('unexpected');
 });
 const make=(path,body)=>new Request(host+path,{method:'POST',headers:{'Content-Type':'application/json','Authorization':'Bearer browser-secret','Cookie':'private'},body:typeof body==='string'?body:JSON.stringify(body)});
 const posted=(path,body)=>serviceMedia(make(path,body),e,'studio');
 const input={prompt:'continue the shot',frames:121,seed:7};
 const jpeg=ltxJpegHeader.toString('base64'),png=ltxPngHeader().toString('base64');
 // Image input must be canonical base64, exact reference dimensions, and exclusive to LTX.
 const wrongJpeg=Buffer.from(ltxJpegHeader);wrongJpeg.writeUInt16BE(831,9);
 const invalid=[
  {first_image_b64:null},{first_image_b64:''},{first_image_b64:'!!!!'},{first_image_b64:jpeg+'\n'},
  {first_image_b64:jpeg.slice(0,-2)+'l='},{first_image_b64:'data:image/jpeg;base64,'+jpeg},{first_image_b64:'https://example.org/x.jpg'},
  {first_image_b64:Buffer.from('not an image').toString('base64')},
  {first_image_b64:wrongJpeg.toString('base64')},{first_image_b64:ltxPngHeader(480,832).toString('base64')},
  {first_image_b64:Buffer.concat([ltxPngHeader(),Buffer.alloc(1048576-33+1)]).toString('base64')},
  {first_image_b64:'A'.repeat(1398108)},{first_image_b64:jpeg,cond:{path:'/etc/passwd'}},
  {first_image_url:'https://example.org/image.png'},{path:'/etc/passwd'},{first_image_b64:jpeg.slice(0,-1)},
 ];
 for(const x of invalid)assert.equal((await posted('/ltx',{...input,...x})).status,400,JSON.stringify(x).slice(0,100));
 // Large JSON stays prohibited on other families and prepare; no backend calls.
 for(const k of ['fastwan','h3','fastwan/embeddings'])assert.equal((await posted('/'+k,{prompt:'x',first_image_b64:jpeg})).status,400);
 assert.equal((await posted('/ltx/prepare',{prompt:'x',first_image_b64:jpeg})).status,400);
 assert.equal((await posted('/h3',' '.repeat(26000)+JSON.stringify({prompt:'x'}))).status,400);
 assert.equal((await posted('/ltx',' '.repeat(1425000)+JSON.stringify(input))).status,400);
 assert.equal((await media(make('/ltx',{...input,first_image_b64:jpeg}),e)).status,401);
 assert.equal(calls.length,0);
 for(const first_image_b64 of [jpeg,png,Buffer.concat([ltxPngHeader(),Buffer.alloc(1048576-33)]).toString('base64')]){
  const res=await posted('/ltx',{...input,first_image_b64});
  assert.equal(res.status,200);assert.equal(res.headers.get('content-type'),'video/mp4');assert.equal(await res.text(),'fixture');
  const call=calls.at(-1);
  assert.deepEqual(JSON.parse(call.init.body),{...input,first_image_b64});
  assert.equal(call.init.redirect,'manual');
  assert.equal(new Headers(call.init.headers).get('authorization'),'Bearer '+secret);
  assert.ok(new Headers(call.init.headers).get('x-gia-token'));
  assert.equal(new Headers(call.init.headers).has('cookie'),false);
 }
 generatedError=true;
 const before=calls.length;
 assert.equal((await posted('/ltx',{...input,first_image_b64:jpeg})).status,503);
 assert.deepEqual(calls.slice(before).map(c=>c.url),['https://ltx001.api.runpod.ai/ping','https://ltx001.api.runpod.ai/generate']);
 assert.equal((await posted('/ltx/prepare',input)).status,200); // small prepare is still supported
});
