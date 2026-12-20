// Gateway contract for private, inline visual conditioning. Never fetch caller URLs.
export const BODY_LIMIT=4300000;
const MiB=1<<20;
export const modes=['t2v','i2v','fl2av','ref2va'];
const fields=['mode','task','first_image','last_image','references','orientation','allow_fallback','width','height'];
// Conditioned output sizes are allowlisted: 480-class defaults plus the
// 768-class trained grid (480-wide portrait showed decode seams/ghosting).
const sizes=[[480,832],[832,480],[768,1344],[1344,768],[720,1280],[1280,720]];
const aliases={fl2va:'fl2av',fl2v:'fl2av',ref2v:'ref2va'};
const own=(o,k)=>Object.hasOwn(o,k);
const fail=()=>{throw new Error('invalid_conditioning')};
const u16=(s,i)=>s.charCodeAt(i)*256+s.charCodeAt(i+1);
function dimensions(s,mime){
 if(mime==='image/png'){
  if(!s.startsWith('\x89PNG\r\n\x1a\n\0\0\0\rIHDR')||s.length<45||!s.endsWith('IEND\xaeB\x60\x82'))fail();
  return [16,20].map(i=>u16(s,i)*65536+u16(s,i+2));
 }
 if(!s.startsWith('\xff\xd8\xff')||!s.endsWith('\xff\xd9'))fail();
 for(let i=2;i+4<s.length;){
  if(s.charCodeAt(i++)!==255)fail();
  while(s.charCodeAt(i)===255)i++;
  const code=s.charCodeAt(i++),len=u16(s,i);
  if(len<2||i+len>s.length||code===0xda)fail();
  if([192,193,194].includes(code)&&len>=8)return [u16(s,i+5),u16(s,i+3)];
  i+=len;
 }
 fail();
}
function images(body,mode){
 let total=0;
 function image(input){
  let mime,b64;
  if(typeof input==='string'){
   const prefix=/^data:(image\/(?:png|jpeg));base64,/.exec(input);
   if(!prefix)fail();
   mime=prefix[1];b64=input.slice(prefix[0].length);
  }else{
   if(!input||typeof input!=='object'||Object.keys(input).some(k=>k!=='mime'&&k!=='b64'))fail();
   ({mime,b64}=input);
  }
  if(!['image/jpeg','image/png'].includes(mime)||typeof b64!=='string'||b64.length>1398104||b64.length%4!==0)fail();
  const s=atob(b64);
  if(s.length>MiB||(total+=s.length)>3*MiB||btoa(s)!==b64)fail();
  if(dimensions(s,mime).some(v=>!Number.isInteger(v)||v<1||v>4096))fail();
  return {mime,b64};
 }
 const keys={t2v:[],i2v:['first_image'],fl2av:['first_image','last_image'],ref2va:['references']}[mode];
 for(const k of ['first_image','last_image','references'])if(own(body,k)!==keys.includes(k))fail();
 if(mode==='ref2va'){
  if(!Array.isArray(body.references)||!body.references.length||body.references.length>4)fail();
  return {references:body.references.map(image)};
 }
 return Object.fromEntries(keys.map(k=>[k,image(body[k])]));
}
// Keep the legacy T2V and embeddings wire formats byte-for-byte compatible.
export function plan(body,family,legacy){
 if(!body||typeof body!=='object'||Array.isArray(body))fail();
 if(family==='embeddings'||!fields.some(k=>own(body,k)))return legacy(body,family);
 if(!['fastwan','h3','ltx','longlive'].includes(family))fail();
 if(own(body,'mode')&&own(body,'task'))fail();
 const raw=own(body,'mode')?body.mode:own(body,'task')?body.task:'t2v';
 if(typeof raw!=='string')fail();
 const key=raw.toLowerCase(),mode=own(aliases,key)?aliases[key]:key;
 if(!modes.includes(mode))fail();
 const {orientation='landscape',allow_fallback=false}=body;
 if(typeof allow_fallback!=='boolean'||!['portrait','landscape'].includes(orientation))fail();
 const bare=Object.fromEntries(Object.entries(body).filter(([k])=>!fields.includes(k)));
 const inputs=images(body,mode);
 // Optional explicit size: both dimensions, allowlisted, orientation-consistent.
 // Absent means the historical default; never silently ignore a requested size.
 let size;
 if(own(body,'width')||own(body,'height')){
  const {width,height}=body;
  if(!sizes.some(([w,h])=>w===width&&h===height))fail();
  if((orientation==='portrait')!==(width<height))fail();
  size={width,height};
 }
 if(mode==='t2v'){
  if(orientation!=='landscape'||size)fail();
  return legacy(bare,family);
 }
 if(Object.keys(bare).some(k=>!['prompt','frames','model','seed'].includes(k)))fail();
 const {prompt,model,seed=1}=bare;
 if(!legacy({prompt,seed},family)||typeof seed!=='number'||[...prompt].length>2000)fail();
 // A pinned model is never silently replaced. Cross-family execution is opt-in.
 const fallback=family==='longlive'||(family==='fastwan'&&mode!=='i2v')||
    (family==='ltx'&&mode==='ref2va'&&inputs.references.length>1);
 const target=fallback?'h3':family;
 const variant=target==='h3'?'h3-plug4':target==='fastwan'?'fastwan22-ti2v-5b':
    mode==='ref2va'?'ltx25-ref2v':'ltx25-distill-sol';
 if(fallback&&!allow_fallback)return {unsupported:true,target,variant,mode};
 if(model!==undefined&&model!==variant)fail();
 const frames=bare.frames===undefined?({fastwan:81,h3:124,ltx:121})[target]:bare.frames;
 if(!Number.isInteger(frames))fail();
 if(target==='fastwan'?(frames<9||frames>161||frames%4!==1):
    target==='h3'?frames!==124:(frames<9||frames>121||frames%8!==1))fail();
 return {mode,target,variant,frames,prompt,seed,orientation,inputs,...size};
}
export function studioInput(job){
 const {mode,target,variant,frames,prompt,seed,orientation,inputs}=job;
 let [width,height]=variant==='ltx25-ref2v'?[1280,720]:[832,480];
 if(orientation==='portrait')[width,height]=[height,width];
 if(job.width!==undefined)[width,height]=[job.width,job.height];
 const task=mode==='ref2va'?'ref2v':mode==='fl2av'||target==='h3'?'fl2v':'i2v';
 return {op:'generate',engine:target==='h3'?'h3':'fastvideo',model:variant,task,
   prompt,seed,width,height,frames,inputs};
}
export function runtimeInput(job){
 const {mode,target,variant,frames,prompt,seed,orientation,inputs}=job;
 const size=job.width!==undefined?{width:job.width,height:job.height}:{};
 return {prompt,frames,seed,mode,...inputs,...size,...(target==='h3'?{model:variant,orientation}:{})};
}
