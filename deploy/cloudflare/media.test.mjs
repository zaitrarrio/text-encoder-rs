import {media,tensor,embedding,parseJob,mac,streamVideo} from './media.mjs';
import {spec} from './endpoint-spec.mjs';
import {test} from 'node:test';
import assert from 'node:assert/strict';
const hosts=['https://encoders.gialabs.sh','https://video.gialabs.sh'], allow={limit:async()=>({success:true})};
const env={GIA_ORIGIN:hosts.join(','),GIA_CLIENT_ID:'id',GIA_SESSION_SECRET:crypto.randomUUID(),GIA_MODEL_SECRET:crypto.randomUUID(),RUNPOD_API_KEY:'test',AUTH_TOKEN:'test',ORIGIN_UMT5_XXL_WAN_V1:'test',GIA_LOGIN_LIMIT:allow,GIA_TOTAL_LIMIT:allow,GIA_TEXT_LIMIT:allow,GIA_VIDEO_LIMIT:allow,GIA_POLL_LIMIT:allow,GIA_LTX_ID:'ltxtest',GIA_LONGLIVE_ID:'longtest'};
const bytes=new Uint8Array(14+8192);bytes.set([69,77,66,49,1,1,0,0,0,1,0,0,16,0]);
const api=(p,method='GET',obj,extra={},v=false)=>new Request(hosts[+v]+p,{method,body:obj&&JSON.stringify(obj),headers:{'Content-Type':'application/json',Origin:hosts[+v],...extra}});
test('fail closed, cross-host routing, signed weight ranges',async()=>{
 for(const [url,v] of [['/fastwan/embeddings',true],['/longlive',false],['/ltx',true]]){
  assert.equal((await media(api(url,'POST',{prompt:'a'},{},v),env)).status,401);
  assert.equal((await media(api(url,'GET',undefined,{},!v),env)).status,404);
  const resp=await media(api(url,'GET',undefined,{},v),env);
  assert.equal(resp.status,200);assert.ok(!(await resp.text()).includes('__CSP_NONCE__'));
 }
 const path='/internal/weights/taew2_2.safetensors';
 assert.equal((await media(api(path),env)).status,404);
 const authorization='Bearer '+await mac(env.GIA_MODEL_SECRET,'longlive');
 const r=await media(api(path,'GET',undefined,{authorization,range:'bytes=0-15'}),{...env,WEIGHTS:{get:async()=>({size:22848048,body:new Uint8Array(16)})}});
 assert.equal(r.status,206);assert.equal(r.headers.get('content-range'),'bytes 0-15/22848048');
});
test('BF16 wire shape, strict inputs and allowlisted runtime settings',async()=>{
 assert.equal(embedding(bytes),1);assert.throws(()=>embedding(bytes.slice(0,-2)));
 const bad=bytes.slice();bad.set([128,127],14);assert.throws(()=>embedding(bad));
 const t=tensor(bytes,'你好',1);assert.equal(t.length-8-Number(new DataView(t.buffer).getBigUint64(0,true)),8192);
 for(const b of [{prompt:' '},{prompt:'a',seed:-1},{prompt:'a',frames:120},{prompt:'a',url:'https://example.org'}])assert.equal(parseJob(b,'ltx'),undefined);
 for(const k of ['ltx','longlive']){
 const c=await spec(env,k,'a'.repeat(64));assert.equal(c.workers.min,0);assert.equal(c.workers.max,1);assert.equal(c.flashboot,'FLASHBOOT');assert.ok(!c.env.RUNPOD_API_KEY);
 }
});
test('every allowed model is constrained by its native frame limits',async()=>{
 for(const model of ['self-forcing','self-forcing-int4','self-forcing-int8','fastwan','fastwan-int4','fastwan-int8']){
  const frames=model.startsWith('self')?960:81;
  assert.equal(parseJob({prompt:'a',model,frames},'fastwan').frames,frames);
  assert.equal(parseJob({prompt:'a',model,frames:frames+1},'fastwan'),undefined);
 }
 for(const model of ['fasth3-v2','fasth3-qad-v2','fasth3-trim-fp8','h3-plug4']){
  assert.equal(parseJob({prompt:'a',model},'h3').frames,124);
  assert.equal(parseJob({prompt:'a',model,frames:125},'h3'),undefined);
 }
 for(const kind of ['h3','fastwan']){
  const cfg=await spec(env,kind,'a'.repeat(64));
  assert.equal(cfg.workers.min,0);assert.equal(cfg.flashboot,'FLASHBOOT');
  assert.equal(parseJob({prompt:'a',model:'../'},kind),undefined);
  assert.equal((await media(api('/'+kind+'/prepare','POST',{prompt:'a'},{},true),env)).status,401);
 }
});
test('all four deployments keep existing regional weights and zero minimum workers', async()=>{
 const configs=Object.fromEntries(await Promise.all(['fastwan','longlive','ltx','h3'].map(async kind=>[kind,await spec(env,kind,'b'.repeat(64))])));
 for(const [kind,cfg] of Object.entries(configs)){
  assert.deepEqual(cfg.dataCenterIds,['EU-RO-1']);
  assert.equal(cfg.mounts.network.length,1);
  assert.equal(cfg.mounts.network[0].volumeId,'bz0ofkfx45');
  assert.equal(cfg.flashboot,'FLASHBOOT');
  assert.deepEqual(cfg.workers,{min:0,max:1,idleTimeout:5,initTimeout:1200});
  assert(!('RUNPOD_API_KEY' in cfg.env));
  assert(!('GIA_MODEL_SECRET' in cfg.env));
  assert(cfg.image.endsWith('@sha256:'+'b'.repeat(64)));
 }
 assert.equal(configs.fastwan.env.FASTWAN_UMT5_DIR,'/runpod-volume/weights/gia-text/umt5-xxl_wan_v1');
 assert.equal(configs.ltx.env.LTX_TEXT_RESIDENT,'1');
 assert.equal(configs.h3.env.H3_VOLUME,'/runpod-volume');
 assert(!configs.fastwan.gpu.pools.includes('AMPERE_24'));
 assert.deepEqual(configs.longlive.gpu.pools,['BLACKWELL_96']);
});
test('a longer render sends progress while waiting, framing every byte without a second request',async()=>{
 let calls=0;
 const bytes=Uint8Array.from({length:222222},(_,i)=>i%255);
 const generate=async()=>{calls++;await new Promise(resolve=>setTimeout(resolve,40));
   return new Response(bytes,{headers:{'Content-Type':'video/mp4'}})};
 const r=streamVideo(generate,5);
 assert.equal(r.headers.get('content-type'),'application/x-ndjson');
 const rows=(await r.text()).trim().split('\n').map(row=>JSON.parse(row));
 assert.equal(calls,1);
 assert.equal(rows[0].status,'rendering');
 assert(rows.filter(x=>x.status==='rendering').length>1);
 assert.equal(rows.at(-1).status,'complete');
 assert.deepEqual(Buffer.concat(rows.filter(x=>x.chunk).map(x=>Buffer.from(x.chunk,'base64'))),Buffer.from(bytes));
 for(const generate of [async()=>{throw Error('private')},async()=>new Response('private',{status:429}),async()=>new Response('bad type')]){
   const t=await streamVideo(generate).text();
   assert(!t.includes('private'));assert(!t.includes('complete'));
   const last=JSON.parse(t.trim().split('\n').at(-1));assert.equal(last.status,'failed');assert([502,503].includes(last.code));
 }
});

test('all media sign-in entry points share login rate limits',async()=>{
 const settings={...env,GIA_LOGIN_LIMIT:{limit:async()=>({success:false})}};
 for(const action of ['login','switch','google','password']){
  const result=await media(api('/auth/'+action,action==='password'?'POST':'GET'),settings);
  assert.equal(result.status,429);
  assert.equal(result.headers.has('set-cookie'),false);
 }
 assert.equal((await media(api('/auth/me'),settings)).status,200);
});
