import {plan,studioInput,runtimeInput,BODY_LIMIT,modes} from './conditioning.mjs';
import {handleAuth,getUser} from './auth.mjs';
import {page} from './ui.mjs';
const encoder = new TextEncoder(), noStore={'Cache-Control':'private, no-store','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer'};
const json=(body,status=200)=>Response.json(body,{status,headers:noStore});
const error=(status,code)=>json({error:code},status);
const wan='umt5-xxl/wan@v1';
const idOk=x=>typeof x==='string' && /^[a-z0-9]{6,32}$/.test(x);
const validJob=x=>typeof x==='string' && /^[a-zA-Z0-9_-]{4,150}$/.test(x);
const hosts=['https://encoders.gialabs.sh','https://video.gialabs.sh'];
const assetSizes={'longlive2-5b.safetensors':9999660192,'taew2_2.safetensors':22848048};
export const assetPrefix='weights/longlive-rs/564d3ef-20261206/';
function equal(a,b){
 if(typeof b!=='string'||a.length!==b.length)return false;
 let d=0;for(let i=0;i<a.length;i++)d|=a.charCodeAt(i)^b.charCodeAt(i);return d===0;
}
export async function mac(k,s){
 const key=await crypto.subtle.importKey('raw',encoder.encode(k),{name:'HMAC',hash:'SHA-256'},false,['sign']);
 return Array.from(new Uint8Array(await crypto.subtle.sign('HMAC',key,encoder.encode(s))),n=>n.toString(16).padStart(2,'0')).join('');
}
async function weight(r,e,file){
 if(!Object.hasOwn(assetSizes,file)||r.method!=='GET'||!e.GIA_MODEL_SECRET||
   !equal('Bearer '+await mac(e.GIA_MODEL_SECRET,'longlive'),r.headers.get('authorization')))return error(404,'not_found');
 const bounds=/^bytes=(\d{1,11})-(\d{1,11})$/.exec(r.headers.get('range')||'');
 if(!bounds)return error(416,'range');
 const start=+bounds[1],end=+bounds[2],length=end-start+1;
 if(length<1||length>67108864||end>=assetSizes[file])return error(416,'range');
 const obj=await e.WEIGHTS.get(assetPrefix+file,{range:{offset:start,length}});
 if(!obj || obj.size!==assetSizes[file])return error(503,'model_unavailable');
 return new Response(obj.body,{status:206,headers:{...noStore,'Content-Type':'application/octet-stream',
  'Accept-Ranges':'bytes','Content-Range':'bytes '+start+'-'+end+'/'+obj.size,'Content-Length':String(length)}});
}
async function bounded(r,limit){
 if(!r.body||Number(r.headers.get('content-length'))>limit)throw Error('size');
 const chunks=[],reader=r.body.getReader();let size=0;
 for(;;){const {value,done}=await reader.read();if(done)break;size+=value.byteLength;if(size>limit){await reader.cancel();throw Error('size')}chunks.push(value)}
 const out=new Uint8Array(size);let pos=0;for(const chunk of chunks){out.set(chunk,pos);pos+=chunk.length}return out;
}
export const options={fastwan:['self-forcing-int4','self-forcing','self-forcing-int8','fastwan','fastwan-int4','fastwan-int8'],h3:['fasth3-v2','fasth3-qad-v2','fasth3-trim-fp8','h3-plug4']};
export function parseJob(body,kind) {
 try{return plan(body,kind,legacyJob)}catch{return undefined}
}
function legacyJob(body,kind) {
 if(!body||typeof body.prompt!=='string'||!body.prompt.trim()||encoder.encode(body.prompt).length>4096||body.prompt.includes('\0'))return;
 const text=kind==='embeddings';
 if(Object.keys(body).some(k=>!(text?['prompt','format']:(options[kind]?['prompt','frames','seed','model']:['prompt','frames','seed'])).includes(k)))return;
 if(text){
   const {format='safetensors',prompt}=body;
   if(['safetensors','emb1'].includes(format))return {format,prompt};
   return;
 }
 const {prompt,seed=1,frames=({ltx:121,h3:124,fastwan:81,longlive:120})[kind]}=body;
 if(!Number.isSafeInteger(seed)||seed<0||seed>4294967295||!Number.isInteger(frames))return;
 if(options[kind]){
   const {model=options[kind][0]}=body;
   if(!options[kind].includes(model)||frames<1)return;
   if(kind==='h3'?frames!==124:frames>(model.startsWith('self-forcing')?960:81))return;
   return {prompt,seed,frames,model};
 }
 if(kind==='ltx'?(frames<9||frames>121||frames%8!==1):(frames<1||frames>120))return;
 return {prompt,seed,frames};
}
export function embedding(bytes){
 if(bytes.length<14||![69,77,66,49,1,1].every((n,i)=>bytes[i]===n))throw Error('invalid EMB1');
 const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.length),tokens=view.getUint32(6);
 if(tokens<1||tokens>512||view.getUint32(10)!==4096||bytes.length!==14+tokens*8192)throw Error('bad shape');
 for(let i=14;i<bytes.length;i+=2)if((view.getUint16(i,true)&0x7f80)===0x7f80)throw Error('nonfinite');
 return tokens;
}
export function tensor(bytes,prompt,tokens){
 const meta={__metadata__:{prompt,tokens:String(tokens),encoder_id:wan},prompt_embeds:{dtype:'BF16',shape:[tokens,4096],data_offsets:[0,bytes.length-14]}};
 const header=encoder.encode(JSON.stringify(meta)),prefix=8+Math.ceil(header.length/8)*8;
 const out=new Uint8Array(prefix+bytes.length-14).fill(32,0,prefix);
 new DataView(out.buffer).setBigUint64(0,BigInt(prefix-8),true);out.set(header,8);out.set(bytes.subarray(14),prefix);return out;
}
function base64(bytes){
 const arr=[];for(let i=0;i<bytes.length;i+=24576)arr.push(btoa(String.fromCharCode(...bytes.subarray(i,i+24576))));
 return arr.join('');
}
// The browser opts into NDJSON so that intermediaries receive data during a
// longer render. A transport error never starts another paid request.
export function streamVideo(generate,period=8000){
 const {readable,writable}=new TransformStream();
 const writer=writable.getWriter();
 const send=data=>writer.write(encoder.encode(JSON.stringify(data)+'\n'));
 async function pump(){
  let interval,reader;
  try{
   await send({status:'rendering'});
   let flushing=false;
   interval=setInterval(()=>{
    if(flushing)return;
    flushing=true;
    send({status:'rendering'}).then(()=>{flushing=false},()=>clearInterval(interval));
   },period);
   const result=await generate();
   clearInterval(interval);
   if(!result.ok||result.headers.get('content-type')?.split(';')[0]!=='video/mp4'||!result.body){
    await result.body?.cancel();
    await send({status:'failed',code:result.ok?502:upstream(result).status});return;
   }
   reader=result.body.getReader();
   let count=0;
   for(;;){
    const {done,value}=await reader.read();if(done)break;
    count+=value.byteLength;
    if(count>30000000)throw Error('limit');
    for(let i=0;i<value.length;i+=49152)await send({chunk:base64(value.subarray(i,i+49152))});
   }
   if(!count)throw Error('empty');
   await send({status:'complete'});
  }catch{
   if(reader)await reader.cancel().catch(()=>{});
   await send({status:'failed',code:502}).catch(()=>{});
  }finally{
   clearInterval(interval);
   await writer.close().catch(()=>{});
  }
 }
 void pump();
 return new Response(readable,{headers:{...noStore,'Cache-Control':'private, no-store, no-transform','Content-Type':'application/x-ndjson','X-Accel-Buffering':'no'}});
}
function call(e,url,body,extra={}){
 return fetch(url,{method:body?'POST':'GET',headers:{authorization:'Bearer '+e.RUNPOD_API_KEY,'Content-Type':'application/json',...extra},
   body:body?JSON.stringify(body):undefined,redirect:'manual',signal:AbortSignal.timeout(880000)});
}
async function probe(e,id) {
 if(!idOk(id))return false;
 try {
  const res=await fetch('https://'+id+'.api.runpod.ai/ping',{headers:{authorization:'Bearer '+e.RUNPOD_API_KEY},signal:AbortSignal.timeout(11000),redirect:'manual'});
  await res.body?.cancel();
  return res.status===200;
 }catch{return false;}
}
function requiredIds(e,kind){
 return [kind==='ltx'?e.GIA_LTX_ID:kind==='h3'?e.GIA_H3_ID:e.GIA_FASTWAN_ID];
}
async function ready(e,kind,once=false) {
 const ids=requiredIds(e,kind),until=Date.now()+380000;
 do{
   if((await Promise.all(ids.map(id=>probe(e,id)))).every(Boolean))return true;
   if(once)break;
   await new Promise(r=>setTimeout(r,3000));
 }while(Date.now()<until);
 return false;
}
function upstream(r){
 const status=[429,502,503,504,400].includes(r.status)?503:502;
 return error(status,status===503?'starting_or_unavailable':'provider_error');
}
const movie=body=>new Response(body,{headers:{...noStore,'Content-Type':'video/mp4','Content-Disposition':'inline; filename="clip.mp4"'}});
async function longJob(e,endpoint,tenant,job,input){
 const url='https://api.runpod.ai/v2/'+endpoint+'/';
 const r=await call(e,url+(job?'status/'+job:'run'),job?undefined:{input});
 if(job&&r.status===404)return error(404,'unknown_job');
 if(!r.ok)return upstream(r);
 const data=JSON.parse(new TextDecoder().decode(await bounded(r,6500000)));
 if(['IN_QUEUE','IN_PROGRESS'].includes(data.status)){
   const id=job||data.id;
   if(!validJob(id))throw Error('invalid job');
   return json({poll:'/longlive/jobs/'+id+'/'+await mac(e.GIA_SESSION_SECRET,JSON.stringify([tenant,endpoint,id]))},202);
 }
 if(data.status!=='COMPLETED'||data.output?.mime!=='video/mp4'||typeof data.output.video_b64!=='string')return error(502,'render_failed');
 const decoded=atob(data.output.video_b64);
 if(decoded.slice(4,8)!=='ftyp'||decoded.length>4500000)throw Error('invalid video');
 const video=new Uint8Array(decoded.length);for(let i=0;i<video.length;i++)video[i]=decoded.charCodeAt(i);
 return movie(video);
}
// Signature binds the result to the submitting user, service, route and queue.
// A poll always reads a known object key. Provider URLs never reach callers.
const queuePath=/^\/(fastwan|h3|ltx|longlive)\/jobs\/([\w-]{4,120})\/([a-f0-9]{64})$/;
function signature(e,tenant,kind,id){
 return mac(e.GIA_SESSION_SECRET,JSON.stringify(['studio-v1',tenant,e.GIA_STUDIO_ID,kind,id]));
}
function identified(res,kind,job){
 res.headers.set('X-Gia-Requested',kind);
 res.headers.set('X-Gia-Renderer',job.variant);
 res.headers.set('X-Gia-Mode',job.mode);
 return res;
}
async function queued(e,tenant,kind,job,id){
 const endpoint=e.GIA_STUDIO_ID;
 if(!idOk(endpoint)||!e.GIA_VIDEO_OUTPUT)return error(503,'queue_not_configured');
 const base='https://api.runpod.ai/v2/'+endpoint+'/';
 const res=await call(e,base+(id?'status/'+id:'run'),id?undefined:{input:studioInput(job)});
 if(id&&res.status===404)return error(404,'unknown_job');
 if(!res.ok)return upstream(res);
 const r=JSON.parse(new TextDecoder().decode(await bounded(res,131072)));
 if(!id)id=r.id;
 if(!validJob(id)||id.length>120||(r.id&&id!==r.id))return error(502,'invalid_job');
 if(r.status==='IN_QUEUE'||r.status==='IN_PROGRESS'){
  const poll='/'+kind+'/jobs/'+id+'/'+await signature(e,tenant,kind,id);
  const reply=json({poll,...(job?{mode:job.mode,renderer:job.variant,requested:kind}:{})},202);
  reply.headers.set('Retry-After','4');
  return reply;
 }
 if(r.status!=='COMPLETED'||!r.output?.video_url||r.output.error)return error(502,'render_failed');
 const obj=await e.GIA_VIDEO_OUTPUT.get('jobs/'+id+'/video.mp4');
 if(!obj||obj.size<12||obj.size>30000000)return error(502,'invalid_video');
 const reply=movie(obj.body);
 if(typeof r.output.model==='string'&&/^[a-zA-Z0-9_.-]{1,80}$/.test(r.output.model))
   reply.headers.set('X-Gia-Renderer',r.output.model);
 return reply;
}
async function conditioned(req,e,tenant,kind,job,prepare){
 if(job.unsupported)return json({error:'explicit_fallback_required',mode:job.mode,requested:kind,
    renderer:job.variant,allow_fallback:true,frames:124},422);
 const {target,mode,variant}=job;
 // Opt in only after the corresponding dedicated image is rolled out.
 const dedicated=target==='h3'?e.GIA_H3_CONDITIONING==='1':
    target==='ltx'&&e.GIA_LTX_CONDITIONING==='1'&&job.orientation==='landscape'&&mode!=='ref2va';
 if(!dedicated&&(!idOk(e.GIA_STUDIO_ID)||!e.GIA_VIDEO_OUTPUT))return error(503,'queue_not_configured');
 if(dedicated&&!idOk(requiredIds(e,target)[0]))return error(503,'not_configured');
 if(prepare){
  if(!(await e.GIA_POLL_LIMIT.limit({key:'warm:'+tenant})).success)return error(429,'rate_limited');
  const ok=!dedicated||await ready(e,target,true);
  return identified(json({ready:ok,transport:dedicated?'sync':'poll',renderer:variant,
    requested:kind,mode,frames:job.frames,orientation:job.orientation},ok?200:202),kind,job);
 }
 if(!(await e.GIA_VIDEO_LIMIT.limit({key:tenant})).success||
   !(await e.GIA_TOTAL_LIMIT.limit({key:target})).success)return error(429,'rate_limited');
 if(!dedicated)return identified(await queued(e,tenant,kind,job),kind,job);
 if(!await ready(e,target))return error(503,'worker_not_ready');
 const res=await call(e,'https://'+requiredIds(e,target)[0]+'.api.runpod.ai/generate',
   runtimeInput(job),{'X-Gia-Token':await mac(e.GIA_MODEL_SECRET,target)});
 if(!res.ok)return upstream(res);
 if(res.headers.get('content-type')?.split(';')[0]!=='video/mp4')return error(502,'invalid_video');
 return identified(movie(res.body),kind,job);
}
export async function media(req,e){return mediaImpl(req,e)}
// Private named entrypoints only; never read this identity from the public router.
export async function serviceMedia(req,e,principal){
 const {origin,pathname,search}=new URL(req.url);
 const valid=(origin===hosts[1]&&(queuePath.test(pathname)||/^\/(longlive|fastwan(?:\/embeddings)?|ltx|h3)(?:\/prepare)?$/.test(pathname)))||(origin===hosts[0]&&/^\/longlive(?:\/prepare|\/jobs\/[\w-]{4,150}\/[a-f0-9]{64})?$/.test(pathname));
 if(search||!valid||!(/^studio$|^mcp:[a-f0-9]{64}$/.test(principal))||!(req.method==='POST'&&!pathname.includes('/jobs/')||req.method==='GET'&&pathname.includes('/jobs/')))return error(404,'not_found');
 return mediaImpl(req,e,principal);
}
async function mediaImpl(req,e,principal=null){
 const {origin,pathname:path}=new URL(req.url);
 const video=origin===hosts[1];
 if(!hosts.includes(origin))return error(404,'unknown_origin');
 if(!video&&path.startsWith('/internal/weights/'))return weight(req,e,path.slice('/internal/weights/'.length));
 if(path.startsWith('/auth/')){
   if(['/auth/login','/auth/switch','/auth/password','/auth/google'].includes(path)&&!(await e.GIA_LOGIN_LIMIT.limit({key:req.headers.get('cf-connecting-ip')||'unknown'})).success)return error(429,'rate_limited');
   return handleAuth(req,e);
 }
 const canUse=id=>!!e.RUNPOD_API_KEY&&!!e.GIA_MODEL_SECRET&&idOk(id);
 const wanReady=canUse(e.GIA_FASTWAN_ID);
 const endpoints=video?{longlive:wanReady&&idOk(e.GIA_LONGLIVE_ID),ltx:canUse(e.GIA_LTX_ID),fastwan:wanReady,embeddings:wanReady,h3:canUse(e.GIA_H3_ID)}:
   {longlive:wanReady&&idOk(e.GIA_LONGLIVE_ID)};
 if(video&&path==='/capabilities'&&req.method==='GET')return json({
  modes,conditioned:{fastwan:['i2v'],ltx:['i2v','fl2av','ref2va'],h3:['i2v','fl2av','ref2va'],longlive:[]},
  fallback:{renderer:'h3-plug4',requires:'allow_fallback',frames:124},
  image:{mime:['image/png','image/jpeg'],max_bytes:1048576,total_bytes:3145728,max_edge:4096,max_references:4,ltx_native_references:1},
  transports:['video/mp4','poll'],queue_configured:!!e.GIA_VIDEO_OUTPUT&&idOk(e.GIA_STUDIO_ID)
 });
 if(path==='/health'&&req.method==='GET')return json({endpoints,scope:'configuration',auth:'Gia',embeddingProvider:'fastwan'});
 const prepare=req.method==='POST'&&path.endsWith('/prepare');
 const route=prepare?path.slice(1,-8):path.slice(1);
 const kind=route==='fastwan/embeddings'?'embeddings':route==='embeddings'?null:route;
 if(req.method==='GET'&&!(video&&kind==='longlive')&&(path==='/'||Object.hasOwn(endpoints,kind))){
   const nonce=crypto.randomUUID().replaceAll('-','');
   return new Response(page(video).replaceAll('__CSP_NONCE__',nonce),{headers:{...noStore,'Content-Type':'text/html;charset=UTF-8',
    'Content-Security-Policy':"default-src 'none'; script-src 'nonce-"+nonce+"'; style-src 'unsafe-inline'; connect-src 'self'; media-src blob:; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"}});
 }
 const ticket=video&&req.method==='GET'&&queuePath.exec(path);
 const poll=req.method==='GET'&&/^\/longlive\/jobs\/([\w-]{4,150})\/([a-f0-9]{64})$/.exec(path);
 if(!ticket&&!poll&&!(req.method==='POST'&&Object.hasOwn(endpoints,kind)))return error(404,'not_found');
 const user=principal?{sub:principal}:await getUser(req,e);
 if(!user)return error(401,'login_required');
 // A second tab may switch accounts during warm-up. This precondition can
 // only reject a request. The session remains the source of user identity.
 const expected=req.headers.get('X-Gia-Expected-Subject');
 if(!principal&&expected!==null&&expected!==encodeURIComponent(user.sub))return error(409,'account_changed');
 const tenant=await mac(e.GIA_SESSION_SECRET,JSON.stringify([principal?'gia:service-tenant':'gia:tenant',user.sub]));
 if(ticket&&equal(await signature(e,tenant,ticket[1],ticket[2]),ticket[3])){
   if(!(await e.GIA_POLL_LIMIT.limit({key:tenant})).success)return error(429,'rate_limited');
   return queued(e,tenant,ticket[1],null,ticket[2]);
 }
 if(ticket&&!poll)return error(404,'unknown_job');
 if(poll){
   if(!endpoints.longlive||!equal(await mac(e.GIA_SESSION_SECRET,JSON.stringify([tenant,e.GIA_LONGLIVE_ID,poll[1]])),poll[2]))return error(404,'unknown_job');
   if(!(await e.GIA_POLL_LIMIT.limit({key:tenant})).success)return error(429,'rate_limited');
   return longJob(e,e.GIA_LONGLIVE_ID,tenant,poll[1]);
 }
 if(!endpoints[kind])return error(503,'not_configured');
 if(req.headers.get('content-type')?.split(';')[0].toLowerCase()!=='application/json')return error(415,'json_required');
 let job;try{job=parseJob(JSON.parse(new TextDecoder('utf8',{fatal:true}).decode(await bounded(req,kind==='embeddings'?26000:BODY_LIMIT))),kind)}catch{}
 if(!job)return error(400,'invalid_request');
 if(job.mode){
   if(!video)return error(400,'use_video_origin_for_conditioning');
   return conditioned(req,e,tenant,kind,job,prepare);
 }
 if(prepare){
   if(!(await e.GIA_POLL_LIMIT.limit({key:'warm:'+tenant})).success)return error(429,'rate_limited');
   const ok=await ready(e,kind,true);return json({ready:ok},ok?200:202);
 }
 const limiter=kind==='embeddings'?e.GIA_TEXT_LIMIT:e.GIA_VIDEO_LIMIT;
 if(!(await limiter.limit({key:tenant})).success||!(await e.GIA_TOTAL_LIMIT.limit({key:kind})).success)return error(429,'rate_limited');
 if(!await ready(e,kind))return error(503,'worker_not_ready');
 if(kind==='ltx'||kind==='h3'){
  const res=await call(e,'https://'+(kind==='ltx'?e.GIA_LTX_ID:e.GIA_H3_ID)+'.api.runpod.ai/generate',job,{'X-Gia-Token':await mac(e.GIA_MODEL_SECRET,kind)});
  if(!res.ok)return upstream(res);
  if(res.headers.get('content-type')?.split(';')[0]!=='video/mp4')return error(502,'invalid_video');
  return movie(res.body);
 }
 const res=await call(e,'https://'+e.GIA_FASTWAN_ID+'.api.runpod.ai/embeddings',{prompt:job.prompt},
   {'X-Gia-Token':await mac(e.GIA_MODEL_SECRET,'fastwan')});
 if(!res.ok)return upstream(res);
 const bytes=await bounded(res,4194318),tokens=embedding(bytes);
 if(kind==='fastwan'){
   const generate=async()=>call(e,'https://'+e.GIA_FASTWAN_ID+'.api.runpod.ai/generate',{emb1_b64:base64(bytes),model:job.model,frames:job.frames,seed:job.seed},{'X-Gia-Token':await mac(e.GIA_MODEL_SECRET,'fastwan')});
   if(req.headers.get('accept')==='application/x-ndjson')return streamVideo(generate);
   const take=await generate();
   if(!take.ok)return upstream(take);
   if(take.headers.get('content-type')?.split(';')[0]!=='video/mp4')return error(502,'invalid_video');
   return movie(take.body);
 }
 if(kind==='longlive')return longJob(e,e.GIA_LONGLIVE_ID,tenant,null,{emb1_b64:base64(bytes),width:1280,height:704,seed:job.seed,frames:job.frames});
 return new Response(job.format==='emb1'?bytes:tensor(bytes,job.prompt,tokens),{headers:{...noStore,'Content-Type':'application/octet-stream',
  'Content-Disposition':'attachment; filename="wan-embedding.'+job.format+'"','X-Tokens':String(tokens),'X-Dim':'4096','X-Dtype':'BF16'}});
}

