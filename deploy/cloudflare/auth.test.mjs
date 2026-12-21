import {test} from 'node:test';
import assert from 'node:assert/strict';
import {handleAuth,getUser} from './auth.mjs';
const app='https://encoders.example.org',app2='https://preview.example.org',issuer='https://auth.gia.sh';
const env={GIA_ORIGIN:app+','+app2,GIA_CLIENT_ID:'gia_app,gia_app2',GIA_SESSION_SECRET:'test-only-'+crypto.randomUUID()};
const req=(u,opts={})=>new Request(app+u,opts);
const body=(payload,origin=app)=>({method:'POST',headers:{Origin:origin,'Content-Type':'application/json'},body:JSON.stringify(payload)});
const pair=await crypto.subtle.generateKey({name:'RSASSA-PKCS1-v1_5',modulusLength:2048,publicExponent:new Uint8Array([1,0,1]),hash:'SHA-256'},true,['sign','verify']);
const jwk=await crypto.subtle.exportKey('jwk',pair.publicKey);
const encode=field=>Buffer.from(JSON.stringify(field)).toString('base64url');
const sub='usr_test', email='tester@example.org';
async function sign(fields) {
  const iat=Math.floor(Date.now()/1000);
  const jwt=[encode({kid:'test',alg:'RS256'}),encode({iss:issuer,sub,email,iat,exp:iat+900,...fields})].join('.');
  const signature=await crypto.subtle.sign('RSASSA-PKCS1-v1_5',pair.privateKey,Buffer.from(jwt));
  return jwt+'.'+Buffer.from(signature).toString('base64url');
}
const cookie=res=>res.headers.getSetCookie()[0].split(';')[0];
const fakePassword={email,password:'example-only'};
function mock(t,send) {
  t.mock.method(globalThis,'fetch',async (url,init)=>{
    assert.equal(new URL(url).origin,issuer);
    assert.equal(init.redirect,'manual');
    if (url===issuer+'/.well-known/jwks.json') return Response.json({keys:[{...jwk,kid:'test'}]});
    return send(url,init);
  });
}
test('password login issues encrypted host-bound session and supports logout',async t=>{
  mock(t,async (url,init)=>{
    assert.equal(url,issuer+'/v1/auth/email/password');
    assert.deepEqual(JSON.parse(init.body),fakePassword);
    return Response.json({ok:true,user:{id:sub},access_token:await sign({aud:'gia-account'}),refresh_token:'never stored'});
  });
  const res=await handleAuth(req('/auth/password',body(fakePassword)),env);
  assert.equal(res.status,200);
  const data=await res.json();
  assert.deepEqual(data,{user:{sub,email,name:null}});
  assert.match(res.headers.getSetCookie()[0],/Secure; HttpOnly; SameSite=Lax/);
  const headers={cookie:cookie(res)};
  assert.deepEqual(await getUser(req('/auth/me',{headers}),env),data.user);
  assert.equal(await getUser(new Request(app2+'/auth/me',{headers}),env),null);
  assert.equal(await getUser(req('/longlive',{method:'POST',headers}),env),null);
  assert.equal(await getUser(req('/longlive',{method:'POST',headers:{...headers,Origin:app2}}),env),null);
  assert.deepEqual(await getUser(req('/longlive',{method:'POST',headers:{...headers,Origin:app}}),env),data.user);
  assert.equal(await getUser(req('/longlive',{headers:{cookie:headers.cookie+'a'}}),env),null);
  const logout=await handleAuth(req('/auth/logout',body({})),env);
  assert.equal(logout.status,200);
  assert.match(logout.headers.getSetCookie()[0],/Max-Age=0/);
});
test('Google authorization validates state, PKCE S256, issuer, nonce and signed ID token on second origin',async t=>{
  const start=await handleAuth(new Request(app2+'/auth/google'),env);
  assert.equal(start.status,302);
  const url=new URL(start.headers.get('Location'));
  const q=url.searchParams;
  assert.equal(url.origin,issuer);
  assert.equal(q.get('provider'),'google');
  assert.equal(q.get('prompt'),'select_account');
  assert.equal(q.get('client_id'),'gia_app2');
  assert.equal(q.get('redirect_uri'),app2+'/auth/callback');
  const cb=state=>new Request(q.get('redirect_uri')+'?code=test&state='+state,{headers:{cookie:cookie(start)}});
  assert.equal((await handleAuth(cb('fake'),env)).status,401);
  const state=q.get('state');
  assert.equal((await handleAuth(cb(state+'&state='+state),env)).status,401);
  assert.equal((await handleAuth(cb(state+'&iss=https://invalid.example'),env)).status,401);
  let nonce='bad';
  mock(t,async (url,init)=>{
    assert.equal(url,issuer+'/oauth/token');
    const form=new URLSearchParams(init.body);
    assert.equal(form.get('redirect_uri'),app2+'/auth/callback');
    const hash=await crypto.subtle.digest('SHA-256',Buffer.from(form.get('code_verifier')));
    assert.equal(Buffer.from(hash).toString('base64url'),q.get('code_challenge'));
    return Response.json({id_token:await sign({aud:'gia_app2',token_use:'id',nonce})});
  });
  assert.equal((await handleAuth(cb(state),env)).status,503);
  nonce=q.get('nonce');
  const res=await handleAuth(cb(state),env);
  assert.equal(res.status,303);
  assert.equal(res.headers.get('location'),app2+'/');
  const user=await getUser(new Request(app2+'/auth/me',{headers:{cookie:cookie(res)}}),env);
  assert.equal(user.sub,sub);
});
test('refuses wrong audience, wrong issuer, expired and service identities',async t=>{
  let props;
  mock(t,async()=>Response.json({ok:true,user:{id:props.sub||sub},access_token:await sign({aud:'gia-account',...props})}));
  for (props of [{aud:'other'},{sub:'svc:account'},{iss:'unknown'},{exp:1},{token_use:'id'}]) {
    const res=await handleAuth(req('/auth/password',body(fakePassword)),env);
    assert.equal(res.status,503);
    assert.equal(res.headers.has('Set-Cookie'),false);
  }
});
test('invalid requests are rejected before forwarding, identity limits are retained',async t=>{
  let n=0;
  mock(t,async()=>{++n;return Response.json({error:'locked_out'},{status:429});});
  assert.equal((await handleAuth(req('/auth/password',body(fakePassword,app2)),env)).status,403);
  assert.equal((await handleAuth(req('/auth/password',body({email,password:'x'.repeat(8193)})),env)).status,413);
  assert.equal((await handleAuth(req('/auth/google'),{})).status,503);
  assert.equal(await handleAuth(req('/longlive'),env),null);
  assert.equal(n,0);
  assert.equal((await handleAuth(req('/auth/password',body(fakePassword)),env)).status,429);
  assert.equal(n,1);
});
test('Gia binds the original allowed host route to PKCE and ignores callback redirect fields',async t=>{
  const enc='https://encoders.gialabs.sh',video='https://video.gialabs.sh';
  const settings={...env,GIA_ORIGIN:enc+','+video};
  let nonce;
  mock(t,async (url,init)=>{
    assert.equal(url,issuer+'/oauth/token');
    const form=new URLSearchParams(init.body);
    return Response.json({id_token:await sign({aud:form.get('client_id'),token_use:'id',nonce})});
  });
  for (const entry of ['login','switch','google']) for (const [host,route,destination] of [
    [video,'/fastwan/embeddings','/fastwan/embeddings'],[enc,'/fastwan/embeddings','/'],[enc,'/longlive','/longlive'],
    [video,'/h3','/h3'],[video,'/ltx','/ltx'],[video,'/fastwan','/fastwan'],
    [video,'/longlive','/'],[enc,'/h3','/'],[enc,'https://example.org','/'],
    [video,'//example.org','/'],[video,'/fastwan/embeddings?next=//example.org','/'],
    [enc,'/auth/logout','/'],[video,'/ltx/../h3','/'],[video,['/fastwan/embeddings','/fastwan'],'/']
  ]) {
    const query=new URLSearchParams();
    for(const value of [route].flat())query.append('returnTo',value);
    query.set('provider','other');query.set('prompt','none');query.set('scope','unexpected');
    query.set('redirect_uri','https://example.org/');
    const start=await handleAuth(new Request(host+'/auth/'+entry+'?'+query),settings);
    const oauth=new URL(start.headers.get('location')).searchParams;
    nonce=oauth.get('nonce');
    assert.equal(oauth.has('returnTo'),false);
    assert.equal(oauth.get('provider'),entry==='google'?'google':null);
    assert.equal(oauth.get('prompt'),entry==='login'?null:'select_account');
    assert.equal(oauth.get('scope'),'openid profile email');
    assert.equal(oauth.get('code_challenge_method'),'S256');
    for(const key of ['nonce','state','code_challenge'])assert.match(oauth.get(key),/^[A-Za-z0-9_-]{43}$/);
    assert.equal(oauth.get('redirect_uri'),host+'/auth/callback');
    const cb=new URL(host+'/auth/callback');
    cb.search=new URLSearchParams({code:'test',state:oauth.get('state'),returnTo:'//example.org'});
    const result=await handleAuth(new Request(cb,{headers:{cookie:cookie(start)}}),settings);
    assert.equal(result.status,303);
    assert.equal(result.headers.get('location'),host+destination);
  }
});

test('cancelled browser sign-in offers a safe return without leaking callback fields', async()=>{
  const origin='https://video.gialabs.sh',settings={...env,GIA_ORIGIN:origin};
  const start=await handleAuth(new Request(origin+'/auth/login?returnTo=/fastwan'),settings);
  const callback=origin+'/auth/callback?state=invalid&error=denied&code=private&returnTo=//evil.example';
  const result=await handleAuth(new Request(callback,{headers:{cookie:cookie(start),accept:'text/html'}}),settings);
  assert.equal(result.status,401);
  assert.match(result.headers.get('cache-control'),/no-store/);
  assert.match(result.headers.get('content-security-policy'),/default-src 'none'/);
  assert.equal(result.headers.get('referrer-policy'),'no-referrer');
  assert.match(result.headers.get('set-cookie'),/Max-Age=0/);
  const html=await result.text();
  assert.match(html,/href="\/fastwan"/);
  assert.doesNotMatch(html,/evil|private|state=|code=/);
  const api=await handleAuth(new Request(callback),settings);
  assert.equal(api.status,401);
  assert.deepEqual(await api.json(),{error:'authorization_failed'});
});
