// Offline through the real Worker router for authenticated media requests.
// Mock only external HTTP, rate limit bindings and the service credentials.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHmac, generateKeyPairSync, randomUUID, sign } from 'node:crypto';
import { media } from './media.mjs';

test('Gia login, preparation, all five native adapters and tenant-bound LongLive polling', async t => {
  const enc='https://encoders.gialabs.sh', vid='https://video.gialabs.sh', issuer='https://auth.gia.sh';
  const allow={limit:async()=>({success:true})};
  const env={
    GIA_ORIGIN:enc+','+vid,GIA_CLIENT_ID:'client1,client2',GIA_SESSION_SECRET:randomUUID(),
    GIA_MODEL_SECRET:randomUUID(),RUNPOD_API_KEY:randomUUID(),
    GIA_FASTWAN_ID:'fastwan001',GIA_LTX_ID:'ltx001',GIA_H3_ID:'h3001x',GIA_LONGLIVE_ID:'longlive001',
    GIA_LOGIN_LIMIT:allow,GIA_POLL_LIMIT:allow,GIA_TOTAL_LIMIT:allow,GIA_VIDEO_LIMIT:allow,GIA_TEXT_LIMIT:allow
  };
  const hmac=(key,value)=>createHmac('sha256',key).update(value).digest('hex');
  const tenant=who=>hmac(env.GIA_SESSION_SECRET,JSON.stringify(['gia:tenant','user-'+who]));
  const {privateKey,publicKey}=generateKeyPairSync('rsa',{modulusLength:2048});
  const jwk={...publicKey.export({format:'jwk'}),kid:'test',alg:'RS256',use:'sig'};
  const encode=value=>Buffer.from(JSON.stringify(value)).toString('base64url');
  const password=randomUUID();
  const prompt='A lighthouse at dusk 🌊';
  // Four token rows exercise the gateway's chunked base64 conversion.
  const emb=Buffer.alloc(14+4*4096*2);
  emb.write('EMB1');emb[4]=emb[5]=1;emb.writeUInt32BE(4,6);emb.writeUInt32BE(4096,10);
  for(let i=14;i<emb.length;i+=2)emb.writeUInt16LE(0x3e00+i%509,i);
  const emb1_b64=emb.toString('base64');
  // Header fixture only. No real model, video decode or network involved.
  const mp4=Buffer.from('000000106674797069736f6d00000200','hex');
  const host=id=>'https://'+id+'.api.runpod.ai';
  const textURL=host(env.GIA_FASTWAN_ID)+'/embeddings';
  const queue='https://api.runpod.ai/v2/'+env.GIA_LONGLIVE_ID+'/';
  const job='job-001', calls=[];
  let polls=0, starting=true;
  t.mock.method(globalThis,'fetch',async (url,init={})=>{
    const headers=new Headers(init.headers),method=init.method||'GET';
    if(url===issuer+'/.well-known/jwks.json')return Response.json({keys:[jwk]});
    if(url===issuer+'/v1/auth/email/password'){
      const body=JSON.parse(init.body);
      assert.equal(method,'POST');
      assert.equal(body.password,password);
      const email=body.email, sub='user-'+email.split('@')[0],iat=Math.floor(Date.now()/1000);
      const jwt=encode({alg:'RS256',kid:'test'})+'.'+encode({sub,email,iss:issuer,iat,exp:iat+900,aud:'gia-account'});
      return Response.json({ok:true,user:{id:sub},access_token:jwt+'.'+sign('RSA-SHA256',Buffer.from(jwt),privateKey).toString('base64url')});
    }
    calls.push({url,headers,method,body:init.body?JSON.parse(init.body):null,redirect:init.redirect});
    if(url.endsWith('/ping'))return new Response(null,{status:starting?204:200});
    if(url===textURL)return new Response(emb,{headers:{'Content-Type':'application/octet-stream'}});
    if(url.endsWith('/generate'))return new Response(mp4,{headers:{'Content-Type':'video/mp4'}});
    if(url===queue+'run')return Response.json({id:job,status:'IN_QUEUE'});
    if(url===queue+'status/'+job)return Response.json(++polls===1 ? {id:job,status:'IN_PROGRESS'} :
      {id:job,status:'COMPLETED',output:{mime:'video/mp4',video_b64:mp4.toString('base64')}});
    assert.fail('Unexpected remote adapter '+url);
  });
  const request=(origin,path,cookie,body,headers={})=>media(new Request(origin+path,{
    method:body?'POST':'GET',headers:{Origin:origin,Cookie:cookie,'Content-Type':'application/json',...headers},
    body:body?JSON.stringify(body):undefined
  }),env);
  async function login(origin,who) {
    const email=who+'@example.org';
    const res=await request(origin,'/auth/password','',{email,password});
    assert.equal(res.status,200);
    const user={sub:'user-'+who,email,name:null};
    assert.deepEqual(await res.json(),{user});
    const cookie=res.headers.getSetCookie()[0].split(';')[0];
    assert.match(cookie,/^__Host-gia-encoder=/);
    assert.deepEqual(await (await request(origin,'/auth/me',cookie)).json(),{user});
    return cookie;
  }
  const alice=await login(enc,'alice'),videoAlice=await login(vid,'alice'),bob=await login(enc,'bob');
  const text={prompt},ltx={prompt,seed:3,frames:9},fastwan={prompt,seed:4,frames:16,model:'self-forcing-int8'},
    h3={prompt,seed:5,frames:124,model:'fasth3-qad-v2'},longlive={prompt,seed:6,frames:24};
  assert.equal((await request(vid,'/ltx',alice,ltx)).status,401);
  assert.equal((await request(vid,'/fastwan/embeddings/prepare','',text)).status,401);
  assert.equal((await request(enc,'/text',alice,text)).status,404);
  assert.equal((await request(vid,'/embeddings',videoAlice,text)).status,404);
  const expectedAlice={'X-Gia-Expected-Subject':'user-alice'};
  assert.equal((await request(enc,'/longlive','',longlive,expectedAlice)).status,401);
  for(const path of ['/longlive/prepare','/longlive']){
    const stale=await request(enc,path,bob,longlive,expectedAlice);
    assert.equal(stale.status,409);
    assert.deepEqual(await stale.json(),{error:'account_changed'});
  }
  assert.equal(calls.length,0);
  const cold=await request(vid,'/fastwan/embeddings/prepare',videoAlice,text,expectedAlice);
  assert.ok(calls.every(call=>!call.headers.has('X-Gia-Expected-Subject')));
  assert.equal(cold.status,202);
  assert.deepEqual(await cold.json(),{ready:false});
  starting=false;
  for(const [kind,input,ids] of [
    ['fastwan/embeddings',text,[env.GIA_FASTWAN_ID]],['ltx',ltx,[env.GIA_LTX_ID]],['h3',h3,[env.GIA_H3_ID]],
    ['fastwan',fastwan,[env.GIA_FASTWAN_ID]],['longlive',longlive,[env.GIA_FASTWAN_ID]]
  ]){
    const before=calls.length, encoding=kind==='longlive';
    const res=await request(encoding?enc:vid,'/'+kind+'/prepare',encoding?alice:videoAlice,input);
    assert.equal(res.status,200);
    assert.deepEqual(await res.json(),{ready:true});
    assert.deepEqual(calls.slice(before).map(x=>x.url).sort(),ids.map(id=>host(id)+'/ping').sort());
  }
  const tensor=await request(vid,'/fastwan/embeddings',videoAlice,text);
  assert.equal(tensor.status,200);
  assert.equal(tensor.headers.get('Content-Type'),'application/octet-stream');
  assert.match(tensor.headers.get('Content-Disposition'),/wan-embedding\.safetensors/);
  const file=Buffer.from(await tensor.arrayBuffer()),offset=8+Number(file.readBigUInt64LE(0));
  assert.deepEqual(JSON.parse(file.toString('utf8',8,offset)),{
    __metadata__:{prompt,tokens:'4',encoder_id:'umt5-xxl/wan@v1'},
    prompt_embeds:{dtype:'BF16',shape:[4,4096],data_offsets:[0,32768]}
  });
  assert.deepEqual(file.subarray(offset),emb.subarray(14));
  const raw=await request(vid,'/fastwan/embeddings',await login(vid,'bob'),{prompt,format:'emb1'});
  assert.equal(raw.headers.get('Content-Type'),'application/octet-stream');
  assert.deepEqual(Buffer.from(await raw.arrayBuffer()),emb);
  async function video(res){
    assert.equal(res.status,200);
    assert.equal(res.headers.get('Content-Type'),'video/mp4');
    assert.match(res.headers.get('Cache-Control'),/no-store/);
    assert.deepEqual(Buffer.from(await res.arrayBuffer()),mp4);
  }
  for(const [kind,input] of Object.entries({ltx,fastwan,h3}))await video(await request(vid,'/'+kind,videoAlice,input));
  const submit=await request(enc,'/longlive',alice,longlive);
  assert.equal(submit.status,202);
  const {poll}=await submit.json();
  assert.equal(poll,'/longlive/jobs/'+job+'/'+hmac(env.GIA_SESSION_SECRET,JSON.stringify([tenant('alice'),env.GIA_LONGLIVE_ID,job])));
  const n=calls.length;
  assert.equal((await request(enc,poll,bob)).status,404);
  assert.equal((await request(enc,poll,'')).status,401);
  assert.equal((await request(enc,poll.replace(job,'job-002'),alice)).status,404);
  assert.equal(calls.length,n,'failed poll authorization must not reach RunPod');
  const pending=await request(enc,poll,alice);
  assert.equal(pending.status,202);
  assert.deepEqual(await pending.json(),{poll});
  await video(await request(enc,poll,await login(enc,'alice')));
  for(const {headers,redirect,url,method} of calls){
    assert.equal(redirect,'manual');
    assert.equal(headers.get('authorization'),'Bearer '+env.RUNPOD_API_KEY);
    assert.equal(headers.has('cookie'),false);
    if(url.endsWith('/ping'))assert.equal(method,'GET');
    if(method==='POST')assert.equal(headers.get('content-type'),'application/json');
  }
  const api=calls.filter(c=>!c.url.endsWith('/ping'));
  assert.deepEqual(api.map(c=>[c.method,c.url,c.body,c.headers.get('X-Gia-Token')]),[
    ['POST',textURL,{prompt},hmac(env.GIA_MODEL_SECRET,'fastwan')],
    ['POST',textURL,{prompt},hmac(env.GIA_MODEL_SECRET,'fastwan')],
    ['POST',host(env.GIA_LTX_ID)+'/generate',ltx,hmac(env.GIA_MODEL_SECRET,'ltx')],
    ['POST',textURL,{prompt},hmac(env.GIA_MODEL_SECRET,'fastwan')],
    ['POST',host(env.GIA_FASTWAN_ID)+'/generate',{emb1_b64,model:fastwan.model,seed:4,frames:16},hmac(env.GIA_MODEL_SECRET,'fastwan')],
    ['POST',host(env.GIA_H3_ID)+'/generate',h3,hmac(env.GIA_MODEL_SECRET,'h3')],
    ['POST',textURL,{prompt},hmac(env.GIA_MODEL_SECRET,'fastwan')],
    ['POST',queue+'run',{input:{emb1_b64,width:1280,height:704,seed:6,frames:24}},null],
    ['GET',queue+'status/'+job,null,null],
    ['GET',queue+'status/'+job,null,null]
  ]);
});
