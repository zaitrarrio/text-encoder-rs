// No runtime dependencies. Each host keeps its own Gia Auth session.
function waves(video) {
  const paths = Array.from({ length: 27 }, (_, i) => {
    const y = 40 + i * 3.1;
    return '<path d="M-1 ' + y + ' C95 ' + (110 - i * 3) + ' 95 ' +
      (115 + i * 3) + ' 185 ' + (64 + i * 2.6) +
      ' S285 ' + (-25 + i * 6.1) + ' 375 ' + (80 + i * .3) +
      ' S505 ' + (40 - i) + ' 580 ' + (28 + 4 * i) + '"/>';
  });
  return '<svg viewBox="0 0 580 180" fill="none" stroke="' +
    (video ? '#b1bcfe' : '#c2ee9c') + '" aria-hidden="true">' + paths.join('') + '</svg>';
}

export function page(isVideo) {
  const encoder = 'https://encoders.gialabs.sh', video = 'https://video.gialabs.sh';
  return `<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer"><title>Gia · Media console</title>
<style>
:root{color-scheme:dark;--bg:#0f1111;--card:#161919;--line:#333838;--secondary:#aab2af;--fg:#eff3ef;--accent:${isVideo?'#b1bcfe':'#c2ee9c'}}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}
header,main,footer{width:min(1080px,92%);margin:auto}
header,nav,.row,.between,.brand,.action,button,footer{display:flex;align-items:center}
header,.between,footer{justify-content:space-between}
header,footer{min-height:76px}
header{border-bottom:1px solid var(--line)}
a{color:inherit;text-decoration:none}
a:hover{text-decoration:underline}
a:focus-visible,input:focus,select:focus,textarea:focus,button:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.brand{font-size:26px;letter-spacing:-1.7px;font-weight:650;gap:8px}
.brand span{font-size:15px;letter-spacing:-.3px;font-weight:400;color:var(--secondary);padding-left:13px;border-left:1px solid var(--line);margin-left:7px}
nav{gap:6px}
nav a{font-size:14px;padding:6px 14px;border-radius:20px;color:var(--secondary)}
nav a[aria-current]{background:#282e2b;color:var(--fg)}
.hero{position:relative;isolation:isolate;overflow:hidden;padding:42px 0}
.hero>svg{position:absolute;right:-1%;top:50%;transform:translateY(-50%);width:52%;z-index:-1;mask-image:linear-gradient(90deg,transparent,#000 44%,#000 80%,transparent);opacity:.7}
code,.meta,.tag,small{font:12px/1.6 ui-monospace,"SFMono-Regular",Consolas,monospace}
.tag{color:var(--accent);letter-spacing:.09em;text-transform:uppercase}
h1,h2,p{margin:0}
h1{font-size:clamp(34px,4.8vw,62px);font-weight:500;line-height:1.14;letter-spacing:-.052em;margin:8px 0 10px}
h2{font-size:19px;font-weight:550;letter-spacing:-.4px}
p,small,footer,.meta{color:var(--secondary)}
.grid{display:grid;grid-template-columns:minmax(280px,35%) 1fr;gap:20px;align-items:start}
section{min-width:0;background:var(--card);border:1px solid var(--line);padding:26px;border-radius:16px}
section p{font-size:14px;margin:7px 0 17px}
label{display:block;color:#e3e9e6;font-size:14px}
input,select,button,.action,textarea{width:100%;min-height:44px;font:inherit;color:inherit;border:1px solid #3d4442;border-radius:8px;padding:10px 12px;background:#101313}
input,textarea,select{margin:7px 0 16px;font-size:16px}
textarea{resize:vertical;min-height:128px;display:block;line-height:1.53;margin-bottom:6px;padding:14px}
::placeholder{color:#909a95}
button,.action{cursor:pointer;justify-content:center;gap:10px;font-weight:550;background:#242827}
button:hover,.action:hover{filter:brightness(1.12);text-decoration:none}
.primary{background:var(--accent);border-color:transparent;color:#101511}
button:disabled{background:#2c3230;color:#98a29d;border-color:transparent;cursor:default;filter:none}
#login{border-radius:10px;border-color:transparent;color:#121316;background:#f4be66}
#account{color:#faf8f2}
#accountLinks{display:flex;gap:14px;flex-wrap:wrap;font-size:14px;margin-bottom:18px}
#accountLinks a{text-decoration:underline;text-underline-offset:3px}
#check{margin-top:10px}
#sessionHint{font-size:13px;margin:13px 0 0}
.between{gap:8px;flex-wrap:wrap}
#status{display:flex;align-items:center;gap:7px;font-size:13px;color:var(--secondary)}
#status:before{content:"";width:7px;height:7px;border-radius:50%;background:#f6c380}
#status[data-on]:before{background:#a3e990}
#promptLabel{margin-top:21px}
.row{gap:14px}
.row>label{flex:1;min-width:0}
#settings{margin-top:16px}
#note{margin:14px 0 0}
#identity{overflow-wrap:anywhere;color:var(--accent)}
#error,#feedback{margin:14px 0 0;overflow-wrap:anywhere}
#error,[data-error]{color:#ffb597}
#output{border-top:1px solid var(--line);margin-top:18px;padding-top:18px}
video{display:block;width:100%;max-height:420px;border-radius:8px;margin-bottom:14px;background:#000}
footer{font-size:13px;gap:16px}
footer a{text-decoration:underline;text-underline-offset:3px}
@media(max-width:850px){section{padding:19px}.hero>svg{width:44%;opacity:.44}.hero p{max-width:65%}.grid{gap:13px;grid-template-columns:280px 1fr}.brand span{display:none}}
@media(max-width:700px){.grid{grid-template-columns:1fr}.hero{padding:24px 0}.hero p{max-width:88%;font-size:14px}.hero>svg{width:64%;right:-20%;opacity:.26}.brand{font-size:21px}nav{gap:0}nav a{font-size:13px;padding:7px 9px}header{min-height:60px}footer{font-size:12px}.row{gap:8px}section{padding:18px}h2{font-size:18px}}
#duration{display:block;margin:-8px 0 14px}
@media(max-width:560px){header{align-items:stretch;flex-direction:column;gap:7px;padding:9px 0}nav{justify-content:space-between;flex-wrap:wrap}nav a{padding:8px clamp(5px,2vw,9px)}.brand span{display:inline-block;font-size:13px}}
</style></head><body>
<header>
<div class="brand"><svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true" fill="none" stroke="var(--accent)" stroke-linecap="round" stroke-width="3"><path d="M3 9v8m5-13v18m5-19v20m5-16v12m5-9v6"/></svg>Gia<span>Media console</span></div>
<nav aria-label="Services"><a id="embeddings" href="${video}/fastwan/embeddings">Embeddings</a><a id="longlive" href="${encoder}/longlive">LongLive</a><a id="ltx" href="${video}/ltx">LTX</a><a id="fastwan" href="${video}/fastwan">FastWan</a><a id="h3" href="${video}/h3">H3</a></nav></header>
<main><div class="hero">${waves(isVideo)}
<div class="tag" id="model"></div><h1 id="heading"></h1><p id="description"></p>
</div>
<div class="grid">
<section aria-labelledby="account"><h2 id="account">Gia account</h2>
<p id="identity" role="status">Checking session…</p>
<div id="signIn" hidden>
<a class="action" href="/auth/login" id="login" rel="noopener noreferrer">Continue with Gia</a>
<button id="check" hidden>Check sign-in</button></div>
<div id="signedIn" hidden>
<div id="accountLinks"><a href="https://account.gia.sh/" target="_blank" rel="noopener noreferrer">Manage account</a>
<a id="switch" href="/auth/switch">Switch account</a></div>
<button id="logout">Sign out of this console</button>
</div>
<p id="sessionHint" hidden></p><p id="error" role="alert" hidden></p>
</section>
<section aria-labelledby="request">
<div class="between"><h2 id="request">Prompt</h2><span id="status" role="status">Checking endpoint</span></div>
<form id="generate" method="post" autocomplete="off">
<label id="promptLabel"><span id="promptCaption">Describe the shot</span>
<textarea id="prompt" required maxlength="4096" placeholder="A lighthouse beam sweeps across a dark reef. The camera follows a fishing boat through the mist."></textarea></label>
<div class="between"><code id="api"></code><small id="size">0 / 4096 bytes</small></div>
<div id="settings"><label id="file">Output format<select id="format"><option value="safetensors">Safetensors · FastWan</option><option value="emb1">EMB1 · BF16</option></select></label>
<label id="variants" hidden>Model<select id="variant"></select></label>
<div id="movie" class="row" hidden>
<label id="custom" hidden>Frames<input id="count" type="number" min="1" value="16" step="1" required disabled list="presets"><datalist id="presets"></datalist></label>
<label id="standard">Frames<select id="frames"></select></label>
<label>Seed<input id="seed" type="number" min="0" max="4294967295" value="1" required></label></div><small id="duration" hidden></small></div>
<button class="primary" id="run" disabled>Generate</button>
<p id="note"></p>
</form><p id="feedback" role="status" hidden></p>
<div id="output" hidden><video id="player" controls playsinline hidden></video><a id="download" class="action" download>Download</a></div>
</section>
</div></main>
<footer><span>Gia Labs &nbsp; / &nbsp; Media console</span><a href="/health">Endpoint status</a></footer>
<script nonce="__CSP_NONCE__">
'use strict';
const el=id=>document.getElementById(id);
const routes=${isVideo?"['/ltx','/fastwan','/h3','/fastwan/embeddings']":"['/longlive']"};
const route=location.pathname;
const path=routes.includes(route)?route:routes[0], mode=path.split('/').at(-1);
const text=mode==='embeddings', wan=mode==='fastwan', h3=mode==='h3';
const config={
 embeddings:['UMT5-XXL · Wan','FastWan embeddings','Encode a shot description for the FastWan renderer.'],
 ltx:['LTX · Local text encoder','LTX video','Render a clip with local prompt encoding. 832 × 480 at 24 fps.'],
 longlive:['LongLive · WebGPU','LongLive video','Generate a clip from a Wan embedding. 1280 × 704 at 24 fps.'],
 fastwan:['Wan · 16 fps','FastWan video','Choose a self-forcing or dense model. 480 × 272 at 16 fps.'],
 h3:['H3 · 124 frames','H3 video','Render a 124-frame clip with your choice of H3 model.']
};
const [label,title,description]=config[mode];
document.title=title+' · Gia';
el(mode).setAttribute('aria-current','page');
el('model').textContent=label;el('heading').textContent=title;
el('description').textContent=description;
el('api').textContent='POST '+path;
el('file').hidden=!text;el('movie').hidden=text;el('seed').disabled=text;
el('custom').hidden=el('count').disabled=!wan;el('standard').hidden=wan;
el('variants').hidden=!(wan||h3);
const models=wan?['self-forcing-int4','self-forcing','self-forcing-int8','fastwan','fastwan-int4','fastwan-int8']:
 h3?['fasth3-v2','fasth3-qad-v2','fasth3-trim-fp8','h3-plug4']:[];
for(const name of models)el('variant').add(new Option(name,name));
const frameOptions={ltx:[9,25,49,73,97,121],longlive:[24,48,72,96,120],h3:[124]};
for(const n of frameOptions[mode]||[])el('frames').add(new Option(h3?'124':n+' · '+Number((n/24).toFixed(2))+'s',String(n)));
el('frames').disabled=h3;
function duration(){
 const count=el('count');
 const time=Number((Number(count.value)/16).toFixed(2));
 el('duration').textContent=(count.validity.valid?time+' s · ':'')+'1–'+count.max+' frames';
}
function chooseModel(){
 const dense=el('variant').value.startsWith('fastwan');
 const count=el('count');
 count.max=dense?'81':'960';
 if(Number(count.value)>Number(count.max))count.value=count.max;
 el('presets').replaceChildren(...(dense?[1,16,32,48,64,80,81]:[1,16,80,160,480,960]).map(n=>new Option((n/16).toFixed(2)+'s',String(n))));
 duration();
}
if(wan){
 el('duration').hidden=false;
 el('variant').onchange=chooseModel;el('count').oninput=duration;chooseModel();
}
el('run').textContent=text?'Encode prompt':'Render video';
const post=(url,body,signal,headers={})=>fetch(url,{method:'POST',headers:{'Content-Type':'application/json',...headers,
 ...(url==='/fastwan'?{Accept:'application/x-ndjson'}:{})},body:JSON.stringify(body),redirect:'error',signal});
let user=null,ready=false,busy=false,asset=null,active=null;
// The gateway also verifies the job MAC against the active Gia subject.
// Never persist credentials or a request body. In a restricted browser the
// in-memory copy lets the original tab resume after a new-tab sign-in.
const resumeKey='gia-longlive-v1';
const validPoll=p=>typeof p==='string'&&/^[/]longlive[/]jobs[/][A-Za-z0-9_-]{4,150}[/][a-f0-9]{64}$/.test(p);
let pending=null;
function saveJob(job){
 pending=job;
 try{if(job)sessionStorage.setItem(resumeKey,JSON.stringify(job));else sessionStorage.removeItem(resumeKey)}catch{}
}
if(mode==='longlive')try{
 const job=JSON.parse(sessionStorage.getItem(resumeKey));
 if(job&&validPoll(job.poll)&&typeof job.sub==='string'&&job.sub)pending={poll:job.poll,sub:job.sub};
 else if(job)saveJob(null);
}catch{}
function resumePath(){
 return mode==='longlive'&&user?.sub&&pending?.sub===user.sub&&validPoll(pending.poll)?pending.poll:null;
}
function message(id,content='',error=false){
 const p=el(id);p.hidden=!content;p.textContent=content;p.toggleAttribute('data-error',error);
}
async function wanStream(response,signal,start){
 const reader=response.body.getReader(),decoder=new TextDecoder('utf-8',{fatal:true});
 const parts=[],max=30000000,newline=String.fromCharCode(10);
 let buffered='',size=0,complete=false,closed=false;
 function frame(line){
  if(!line.trim())return;
  if(complete||signal.aborted)throw Error();
  const data=JSON.parse(line);
  if(data.status==='failed'){
   const error=new Error('render_failed');
   error.renderCode=Number.isInteger(data.code)&&data.code>=400&&data.code<600?data.code:502;
   throw error;
  }
  if(data.status==='rendering'){
   message('feedback','Rendering your clip… '+Math.ceil((Date.now()-start)/1000)+' s');
   return;
  }
  if(data.status==='complete'){complete=true;return}
  if(data.status!==undefined||typeof data.chunk!=='string'||!data.chunk.length||
    data.chunk.length>4*Math.ceil((max-size)/3))throw Error();
  const raw=atob(data.chunk);
  size+=raw.length;
  if(!raw.length||size>max)throw Error();
  const bytes=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
  parts.push(bytes);
 }
 try{
  for(;;){
   const {done,value}=await reader.read();
   closed=done;
   if(signal.aborted)throw Error();
   buffered+=decoder.decode(value,{stream:!done});
   let offset=0,index;
   while((index=buffered.indexOf(newline,offset))>=0){
    frame(buffered.slice(offset,index));
    offset=index+1;
   }
   buffered=buffered.slice(offset);
   if(buffered.length>40000064)throw Error();
   if(done){frame(buffered);break}
  }
  if(!complete||size<8)throw Error();
  const blob=new Blob(parts,{type:'video/mp4'});
  if(await blob.slice(4,8).text()!=='ftyp')throw Error();
  return blob;
 }finally{
  if(!closed)await reader.cancel().catch(()=>{});
  reader.releaseLock();
 }
}
function clear(){
 if(asset){el('player').pause();el('player').removeAttribute('src');el('player').load();el('download').removeAttribute('href');URL.revokeObjectURL(asset);asset=null}
 el('output').hidden=true;
}
function sync(){
 const n=new TextEncoder().encode(el('prompt').value).length;
 el('size').textContent=n+' / 4096 bytes';
 el('size').toggleAttribute('data-error',n>4096);
 const resume=resumePath();
 el('run').textContent=resume?'Check existing job':text?'Encode prompt':'Render video';
 el('run').disabled=!user||busy||(!resume&&(!ready||!el('prompt').value.trim()||n>4096));
 el('run').formNoValidate=!!resume;
 el('switch').hidden=busy;
 if(!user){
  const preserve=!!(pending||el('prompt').value);
  el('login').target=preserve?'_blank':'_self';
  message('sessionHint',preserve?'Gia opens in a new tab. Return here after signing in to keep your work.':'Use your Gia account or create one. You’ll return to '+title+'.');
 }
 el('note').textContent=resume?'Checking this job does not submit a new render.':!ready?'Generation is unavailable until the endpoint is configured.':user?'Submitting a prompt uses RunPod GPU time. A cold start can take several minutes.':'Sign in to use this endpoint. Signing in uses no GPU time.';
}
let owner=null;
function signed(u){
 if(u && owner && u.sub!==owner){
  clear();el('prompt').value='';message('feedback');
 }
 user=u;
 if(u)owner=u.sub;
 el('signIn').hidden=!!u;el('signedIn').hidden=!u;
 el('identity').textContent=u?(u.email||u.name||'Signed in'):'Sign in to '+title+'.';
 if(u){
  el('check').hidden=true;
  message('sessionHint','Signing out here leaves your other Gia sessions open.');
 }
 sync();
 const poll=resumePath();
 if(poll&&!busy)run(poll);
}
el('prompt').oninput=sync;
for(const id of ['login','switch'])el(id).href='/auth/'+id+'?returnTo='+encodeURIComponent(path);
// Keep a draft and pending poll in memory when leaving the page would
// discard work. Check the host cookie on return, without talking to the
// new window or passing any credentials between tabs.
el('login').onclick=()=>{if(el('login').target==='_blank')el('check').hidden=false};
async function checkSession(){
 if(el('check').disabled||busy)return;
 el('check').disabled=true;
 try{
  const r=await fetch('/auth/me',{cache:'no-store',redirect:'error'});
  if(!r.ok)throw Error();
  const data=await r.json();
  message('error');signed(data.user);
  if(!user&&!el('check').hidden)message('error','Finish signing in with Gia, then check again.');
 }catch{
  signed(null);el('check').hidden=false;message('error','Could not check the current session. Try again.');
 }finally{el('check').disabled=false}
}
el('check').onclick=checkSession;
window.addEventListener('focus',()=>{if(!el('check').hidden)checkSession()});
window.addEventListener('pageshow',e=>{if(e.persisted)checkSession()});
el('logout').onclick=async()=>{
 el('logout').disabled=true;
 try{
  if(!(await post('/auth/logout',{})).ok)throw Error();
  active?.abort();saveJob(null);clear();el('prompt').value='';owner=null;message('error');message('feedback');signed(null);
 }catch{message('error','Could not sign out. Try again.')}
 finally{el('logout').disabled=false}
};
el('generate').onsubmit=e=>{
 e.preventDefault();if(!el('run').disabled)run(resumePath());
};
async function run(resume){
 const sub=user.sub,headers={'X-Gia-Expected-Subject':encodeURIComponent(sub)};
 busy=true;clear();sync();message('feedback',resume?'Checking your existing job…':text?'Encoding your prompt…':'Rendering your clip…');
 const controller=new AbortController(),signal=controller.signal;active=controller;
 const timeout=setTimeout(()=>controller.abort(),1000000);
 const format=el('format').value, prompt=el('prompt').value;
 const body=text?{prompt,format}:{prompt,frames:Number(el(wan?'count':'frames').value),seed:Number(el('seed').value)};
 if(wan||h3)body.model=el('variant').value;
 try{
  const check=poll=>fetch(poll,{signal,headers,redirect:'error',cache:'no-store',mode:'same-origin'});
  let r,started;
  if(resume){
   r=await check(resume);
  }else{
   const start=Date.now();
   do {
    r=await post(path+'/prepare',body,signal,headers);
    if(r.status!==202)break;
    message('feedback','Starting the GPU worker… '+Math.ceil((Date.now()-start)/1000)+' s');
    await new Promise(resolve=>setTimeout(resolve,3500));
   }while(!signal.aborted&&Date.now()-start<510000);
   if(r.status===202)throw Error();
   if(r.ok){
     message('feedback',text?'Encoding your prompt…':'Rendering your clip…');
     started=Date.now();
     r=await post(path,body,signal,headers);
   }
  }
  while(r.status===202){
   const {poll}=await r.json();
   if(mode!=='longlive'||!validPoll(poll)||signal.aborted||user?.sub!==sub)throw Error();
   if(sub)saveJob({poll,sub});
   sync();
   message('feedback','Job accepted. Waiting for your clip…');
   await new Promise(resolve=>setTimeout(resolve,4000));
   r=await check(poll);
  }
  if(signal.aborted||user?.sub!==sub)return;
  if(r.status===409){
   el('prompt').value='';signed(null);message('feedback');
   message('error','Your Gia account changed in another tab. Sign in again to continue.');return
  }
  if(r.status===401){signed(null);message('error','Session expired. Sign in again.');message('feedback');return}
  if(!r.ok){
   if(resumePath()&&(r.status===404||(r.status===502&&(await r.json().catch(()=>null))?.error==='render_failed')))saveJob(null);
   message('feedback',({400:'Check the prompt and settings.',403:'This account does not have access.',413:'The prompt is too long.',429:'The request limit was reached. Wait before trying again.',503:'The endpoint is unavailable or starting up. Try again in a moment.'})[r.status]||'Request failed (HTTP '+r.status+').',true);return
  }
  const stream=wan&&r.headers.get('content-type')?.split(';')[0].trim().toLowerCase()==='application/x-ndjson';
  const blob=stream?await wanStream(r,signal,started):await r.blob();
  if(!blob.size||signal.aborted||blob.type.includes('json')||blob.type.includes('html'))throw Error();
  if(resumePath()){
   if(blob.type.split(';')[0]!=='video/mp4')throw Error();
   saveJob(null);
  }
  asset=URL.createObjectURL(blob);
  const ext=text?format:'mp4';
  el('download').href=asset;el('download').download='gia-'+mode+'.'+ext;
  el('download').textContent='Download .'+ext;
  el('player').hidden=text;if(!text)el('player').src=asset;
  el('output').hidden=false;message('feedback','Ready · '+Math.ceil(blob.size/1024)+' KiB');
 }catch(error){
  if(user&&user.sub===sub)message('feedback',error?.renderCode?'Rendering failed (HTTP '+error.renderCode+'). No retry was submitted.':'The request was interrupted. A submitted job may still be running.',true)
 }
 finally{clearTimeout(timeout);busy=false;active=null;sync()}
};
checkSession();
fetch('/health',{cache:'no-store'}).then(r=>r.json()).then(h=>{ready=h.endpoints?.[mode]===true;
 el('status').textContent=ready?'Configured':'Not configured';el('status').toggleAttribute('data-on',ready);sync()
}).catch(()=>{el('status').textContent='Status unavailable';sync()});
</script></body></html>`;
}
