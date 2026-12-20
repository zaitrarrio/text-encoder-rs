import {test} from 'node:test';
import assert from 'node:assert/strict';
import {parseJob,serviceMedia,media} from './media.mjs';
import {studioInput} from './conditioning.mjs';
const a={mime:'image/png',b64:'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='};
const inline='data:image/png;base64,'+a.b64;
const allow={limit:async()=>({success:true})};
const origin='https://video.gialabs.sh';
const env={GIA_SESSION_SECRET:crypto.randomUUID(),GIA_MODEL_SECRET:crypto.randomUUID(),RUNPOD_API_KEY:'test',GIA_FASTWAN_ID:'wansvc',GIA_H3_ID:'h3service',GIA_LTX_ID:'ltxsvc',GIA_LONGLIVE_ID:'longtest',GIA_STUDIO_ID:'studio123',GIA_VIDEO_LIMIT:allow,GIA_TOTAL_LIMIT:allow,GIA_POLL_LIMIT:allow,GIA_VIDEO_OUTPUT:{get:async k=>{assert.equal(k,'jobs/job-123/video.mp4');return {body:'mock video content',size:18}}}};
const modes={i2v:{first_image:inline},fl2av:{first_image:inline,last_image:a},ref2va:{references:[a]}};
const request=(path,job)=>new Request(origin+path,job?{method:'POST',body:JSON.stringify(job),headers:{'Content-Type':'application/json'}}:{});
const send=(path,job,principal='studio',e=env)=>serviceMedia(request(path,job),e,principal);
for(const kind of ['fastwan','h3','ltx','longlive']){
 test(kind+' T2V and three conditioned modes preserve their inputs',async()=>{
  const orig={prompt:'test'};
  assert.deepEqual(parseJob({...orig,mode:'T2V'},kind),parseJob(orig,kind));
  for(const [mode,fields] of Object.entries(modes)){
   const job={...orig,mode:mode.toUpperCase(),...fields,orientation:'portrait'};
   const fallback=kind==='longlive'||kind==='fastwan'&&mode!=='i2v';
   if(fallback)assert.equal((await send('/'+kind,job)).status,422);
   job.allow_fallback=fallback;
   const p=parseJob(job,kind);
   const j=studioInput(p);
   assert.equal(j.engine,kind==='h3'||fallback?'h3':'fastvideo');
   assert.equal(j.task,mode==='ref2va'?'ref2v':mode==='i2v'&&j.engine==='fastvideo'?'i2v':'fl2v');
   assert(j.width<j.height);
   assert.deepEqual(j.inputs,mode==='ref2va'?{references:[a]}:mode==='i2v'?{first_image:a}:{first_image:a,last_image:a});
   const prepared=await send('/'+kind+'/prepare',job);
   assert.equal(prepared.status,200);
   assert.equal((await prepared.json()).renderer,j.model);
  }
 });
}
test('reject invalid modes, mismatched or oversized media and arbitrary URLs before dispatch',async()=>{
 const job={prompt:'x',mode:'i2v',first_image:a};
 for(const change of [{mode:'ref2va'},{mode:'T2v'},{mode:'bad'},{mode:1},{task:'i2v'},{orientation:null},{allow_fallback:'yes'},{first_image:'https://host/i.png'},{first_image:{...a,url:'x'}},{first_image:{...a,mime:'image/jpeg'}},{first_image:{...a,b64:'a'.repeat(1500000)}},{references:[a]},{first_image:null},{last_image:a},{model:'fasth3-v2'},{frames:125},{prompt:'x'.repeat(2001)}]){
  assert.equal((await send('/h3',{...job,...change})).status,400);
 }
 for(const references of [[],null,[a,a,a,a,a],['foo']])assert.equal(parseJob({mode:'ref2va',references,prompt:'x'},'h3'),undefined);
 assert.equal(parseJob(job,'embeddings'),undefined);
 assert.equal((await media(request('/h3',job),env)).status,401);
 assert.equal((await send('/h3',job,'other')).status,404);
 assert.equal((await send('/ltx',{mode:'ref2va',references:[a,a],prompt:'x'})).status,422);
 assert.equal((await send('/h3',job,'studio',{...env,GIA_VIDEO_LIMIT:{limit:async()=>({success:false})}})).status,429);
});
test('queue dispatch once, private polling, model metadata, bound result and no replay',async t=>{
 const calls=[];
 t.mock.method(globalThis,'fetch',async (url,opts)=>{
  calls.push([url,opts]);
  assert.equal(opts.headers.authorization,'Bearer test');
  if(calls.length===1){
   assert.equal(url,'https://api.runpod.ai/v2/studio123/run');
   assert.deepEqual(JSON.parse(opts.body).input.inputs,{first_image:a});
   return Response.json({id:'job-123',status:'IN_QUEUE'});
  }
  assert.equal(url,'https://api.runpod.ai/v2/studio123/status/job-123');
  return Response.json({id:'job-123',status:'COMPLETED',output:{model:'h3-plug4',video_url:'not-followed'}});
 });
 const res=await send('/longlive',{prompt:'ok',first_image:inline,mode:'i2v',allow_fallback:true});
 assert.equal(res.status,202);
 const {poll,renderer}=await res.json();
 assert.equal(renderer,'h3-plug4');
 assert.equal((await send(poll,null,'mcp:'+'a'.repeat(64))).status,404);
 assert.equal((await send(poll.replace('longlive','h3'))).status,404);
 const file=await send(poll);
 assert.equal(file.headers.get('Content-Type'),'video/mp4');
 assert.equal(await file.text(),'mock video content');
 assert.equal(calls.length,2);
});
test('dedicated route sends images exactly once and never replays on failure',async t=>{
 let count=0;
 t.mock.method(globalThis,'fetch',async (url,opts)=>{
  if(url.endsWith('/ping'))return new Response();
  count++;
  assert.deepEqual(JSON.parse(opts.body).references,[a]);
  assert(url.endsWith('/generate'));
  return new Response('secret error',{status:500});
 });
 const res=await send('/h3',{prompt:'scene',mode:'Ref2VA',references:[a]},'studio',{...env,GIA_H3_CONDITIONING:'1'});
 assert.equal(count,1);
 assert.equal(res.status,502);
 assert(!(await res.text()).includes('secret'));
});
test('explicit size: default unchanged, 768 portrait passes through, invalid rejected',async()=>{
 const job={prompt:'x',mode:'ref2va',references:[a],orientation:'portrait'};
 const d=studioInput(parseJob(job,'h3'));
 assert.deepEqual([d.width,d.height],[480,832]);
 const p=parseJob({...job,width:768,height:1344},'h3');
 assert.deepEqual([p.width,p.height],[768,1344]);
 const s=studioInput(p);
 assert.deepEqual([s.width,s.height],[768,1344]);
 const l=studioInput(parseJob({prompt:'x',mode:'ref2va',references:[a],width:1344,height:768},'h3'));
 assert.deepEqual([l.width,l.height],[1344,768]);
 for(const change of [{width:768},{height:1344},{width:512,height:896},{width:768,height:1345},
   {width:'768',height:1344},{width:1344,height:768},{width:768,height:1344,orientation:'landscape'},
   {width:768,height:1344,unknown_key:1}]){
  assert.equal((await send('/h3',{...job,...change})).status,400,JSON.stringify(change));
 }
 // Size on T2V is rejected rather than silently ignored.
 assert.equal((await send('/h3',{prompt:'x',mode:'t2v',width:1344,height:768})).status,400);
});
