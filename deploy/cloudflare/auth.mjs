// Same-origin Worker sessions for a public Gia OAuth client. No Gia credential
// (including a refresh token) is kept in the browser or in the app session.
// Programmatic callers use a 30-day Bearer render token (GET /auth/token,
// minted from the cookie session) instead of the 900s session cookie.
const issuer = 'https://auth.gia.sh';
const flow = '__Host-gia-encoder-flow', session = '__Host-gia-encoder';
const encoder = new TextEncoder(), decoder = new TextDecoder('utf-8', { fatal: true });
const now = () => Math.floor(Date.now()/1000);
const random = n => crypto.getRandomValues(new Uint8Array(n));
const encode = bytes => btoa(String.fromCharCode(...new Uint8Array(bytes))).replaceAll('+','-').replaceAll('/','_').replace(/=+$/, '');
function decode(text) {
  if (!/^[\w-]+$/.test(text)) throw Error('bad encoding');
  const bytes = Uint8Array.from(atob(text.replaceAll('-','+').replaceAll('_','/')), c => c.charCodeAt(0));
  if (encode(bytes) !== text) throw Error('noncanonical encoding');
  return bytes;
}
const sha = text => crypto.subtle.digest('SHA-256',encoder.encode(text));
const noStore = { 'Cache-Control':'private, no-store', 'Referrer-Policy':'no-referrer', 'X-Content-Type-Options':'nosniff' };
const json = (data,status=200,headers=noStore) => Response.json(data,{status,headers});
const fail = (error,status) => json({error},status);
function config(request,env) {
  const {origin,protocol}=new URL(request.url);
  const list = x => typeof x === 'string' ? x.split(',').map(v=>v.trim()) : [];
  const hosts = list(env.GIA_ORIGIN), i=hosts.indexOf(origin);
  const clients = list(env.GIA_CLIENT_ID);
  const client = clients.length===1 ? clients[0] : clients[i];
  if (protocol!=='https:' || i<0 || !client || typeof env.GIA_SESSION_SECRET !== 'string' || env.GIA_SESSION_SECRET.length<32) return null;
  return {origin,client,callback: origin+'/auth/callback',secret: env.GIA_SESSION_SECRET};
}
const cookie = (name,value,ttl) => name+'='+value+'; Path=/; Max-Age='+ttl+'; Secure; HttpOnly; SameSite=Lax';
const key = async c => crypto.subtle.importKey('raw',await sha('gia-encoder-v1 '+c.secret),'AES-GCM',false,['encrypt','decrypt']);
const params = (c,name,iv) => ({name:'AES-GCM',iv,additionalData:encoder.encode([c.origin,c.client,name].join('\n'))});
async function seal(c,name,data,ttl) {
  const iv=random(12);
  const body=await crypto.subtle.encrypt(params(c,name,iv),await key(c),encoder.encode(JSON.stringify({exp:now()+ttl,...data})));
  return cookie(name,encode(iv)+'.'+encode(body),ttl);
}
async function open(c,name,request) {
  try {
    const matches=(request.headers.get('cookie')||'').split(';').map(x=>x.trim()).filter(x=>x.startsWith(name+'='));
    if (!c || matches.length!==1 || matches[0].length>4096) return null;
    const [iv,body,extra]=matches[0].slice(name.length+1).split('.');
    if (extra!==undefined || iv.length!==16) return null;
    const data=JSON.parse(decoder.decode(await crypto.subtle.decrypt(params(c,name,decode(iv)),await key(c),decode(body))));
    return data.exp>now() ? data : null;
  } catch {return null;}
}
// Render tokens: stateless Bearer credentials for programmatic callers
// (render.py), minted from a signed-in browser session at GET /auth/token.
// HMAC-SHA256 under a domain-separated key derived from the session secret;
// payload is readable JSON, integrity comes from the MAC. 30-day expiry.
const renderTtl=30*24*3600;
const renderKey=async c=>crypto.subtle.importKey('raw',await sha('gia-render-token-v1 '+c.secret),
  {name:'HMAC',hash:'SHA-256'},false,['sign','verify']);
async function mintRenderToken(c,user) {
  const exp=now()+renderTtl;
  const payload=encode(encoder.encode(JSON.stringify({sub:user.sub,exp,scope:'render'})));
  const mac=await crypto.subtle.sign('HMAC',await renderKey(c),encoder.encode('gia_rt_'+payload));
  return {token:'gia_rt_'+payload+'.'+encode(mac),expires_at:exp,token_type:'Bearer'};
}
async function verifyRenderToken(c,token) {
  try {
    if (typeof token!=='string' || token.length>1024 || !token.startsWith('gia_rt_')) return null;
    const [payload,mac,extra]=token.slice(7).split('.');
    if (!payload || !mac || extra!==undefined) return null;
    // subtle.verify compares the MAC in constant time.
    if (!await crypto.subtle.verify('HMAC',await renderKey(c),decode(mac),encoder.encode('gia_rt_'+payload))) return null;
    const p=JSON.parse(decoder.decode(decode(payload)));
    if (p.scope!=='render' || !Number.isSafeInteger(p.exp) || p.exp<=now() ||
        typeof p.sub!=='string' || !p.sub || p.sub.startsWith('svc:')) return null;
    return {sub:p.sub,email:null,name:null};
  } catch {return null;}
}
async function cookieUser(c,request) {
  if (request.headers.has('Origin') && request.headers.get('Origin')!==c.origin) return null;
  if (!['GET','HEAD'].includes(request.method) && request.headers.get('Origin')!==c.origin) return null;
  return (await open(c,session,request))?.user ?? null;
}
export async function getUser(request,env) {
  const c=config(request,env);
  if (!c) return null;
  const authorization=request.headers.get('authorization');
  if (authorization!==null) {
    // Bearer callers are non-browser API clients: no Origin requirement.
    // An invalid Bearer never falls back to the cookie session.
    const m=/^Bearer\s+(\S+)$/i.exec(authorization.trim());
    return m ? verifyRenderToken(c,m[1]) : null;
  }
  return cookieUser(c,request);
}
function gia(path,init={}) {
  return fetch(issuer+path,{...init,redirect:'manual',signal:AbortSignal.timeout(12000)});
}
async function claims(jwt,audience,nonce) {
  const [header,body,sig,extra]=jwt.split('.');
  if (!sig || extra!==undefined) throw Error('invalid token');
  const h=JSON.parse(decoder.decode(decode(header)));
  if (h.alg!=='RS256' || typeof h.kid!=='string' || h.crit) throw Error('invalid algorithm');
  const jwks=await gia('/.well-known/jwks.json');
  if (!jwks.ok) throw Error('key service');
  const jwk=(await jwks.json()).keys.find(k=>k.kid===h.kid && k.kty==='RSA' && (!k.use || k.use==='sig') && (!k.alg || k.alg==='RS256'));
  const publicKey=await crypto.subtle.importKey('jwk',jwk,{name:'RSASSA-PKCS1-v1_5',hash:'SHA-256'},false,['verify']);
  if (!await crypto.subtle.verify('RSASSA-PKCS1-v1_5',publicKey,decode(sig),encoder.encode(header+'.'+body))) throw Error('invalid signature');
  const p=JSON.parse(decoder.decode(decode(body)));
  if (p.iss!==issuer || p.aud!==audience || (p.azp!==undefined && p.azp!==audience) ||
      !Number.isSafeInteger(p.exp) || p.exp<=now() || !Number.isSafeInteger(p.iat) || p.iat>now()+60 ||
      p.iat<now()-600 || (p.nbf!==undefined && !(p.nbf<=now())) ||
      typeof p.sub!=='string' || !p.sub || p.sub.startsWith('svc:') ||
      (nonce ? (p.token_use!=='id' || p.nonce!==nonce) : p.token_use!==undefined)) throw Error('invalid claims');
  return p;
}
function returnPath(c,value) {
  // The encrypted flow carries only a fixed route. Never accept a destination
  // from the callback URL, the Referer header or a client-side cookie.
  const allowed=c.origin==='https://video.gialabs.sh' ? ['/ltx','/fastwan','/h3','/fastwan/embeddings'] :
    c.origin==='https://encoders.gialabs.sh' ? ['/longlive'] : [];
  return allowed.includes(value) ? value : '/';
}
async function login(c,p,redirect) {
  const user={sub:p.sub,email:typeof p.email==='string'?p.email:null,name:typeof p.name==='string'?p.name:null};
  const ttl=Math.min(p.exp-now(),900);
  if (ttl<=0) throw Error('expired');
  const headers=new Headers(noStore);
  headers.append('Set-Cookie',await seal(c,session,{user},ttl));
  headers.append('Set-Cookie',cookie(flow,'',0));
  if (!redirect) return json({user},200,headers);
  headers.set('Location',c.origin+returnPath(c,redirect));
  return new Response(null,{status:303,headers});
}
async function password(request,c) {
  if (request.headers.get('content-type')?.split(';')[0].toLowerCase()!=='application/json') return fail('json_required',415);
  if (!request.body) return fail('invalid_credentials',400);
  let raw='';
  const reader=request.body.getReader();
  const streamDecoder=new TextDecoder();
  let total=0;
  for (;;) {
    const {value,done}=await reader.read();
    if (done) break;
    if ((total+=value.byteLength)>8192) {await reader.cancel();return fail('too_large',413);}
    raw+=streamDecoder.decode(value,{stream:true});
  }
  let credentials;
  try { credentials=JSON.parse(raw+streamDecoder.decode()); } catch {return fail('invalid_json',400);}
  const email=credentials?.email, password=credentials?.password;
  if (typeof email!=='string' || !email.trim() || email.length>320 || typeof password!=='string' || !password) return fail('invalid_credentials',400);
  const res=await gia('/v1/auth/email/password',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({email:email.trim(),password})});
  if (res.status===429) return fail('rate_limited',429);
  if (!res.ok) return res.status<500 ? fail('invalid_credentials',401) : fail('identity_unavailable',503);
  const result=await res.json();
  const p=await claims(result.access_token,'gia-account');
  if (!result.ok || p.sub!==result.user?.id) return fail('invalid_identity',401);
  return login(c,p,false);
}
async function google(c,q) {
  const state=encode(random(32)),nonce=encode(random(32)),verifier=encode(random(32));
  const returnTo=returnPath(c,q.getAll('returnTo').length===1 ? q.get('returnTo') : null);
  const params=new URLSearchParams({client_id:c.client,redirect_uri:c.callback,response_type:'code',scope:'openid profile email',
    provider:'google',prompt:'select_account',state,nonce,code_challenge_method:'S256',code_challenge:encode(await sha(verifier))});
  return new Response(null,{status:302,headers:{...noStore,'Location':issuer+'/oauth/authorize?'+params,
    'Set-Cookie':await seal(c,flow,{state,nonce,verifier,returnTo},1800)}});
}
async function callback(request,c,q) {
  const f=await open(c,flow,request);
  const denied=()=>json({error:'authorization_failed'},401,{...noStore,'Set-Cookie':cookie(flow,'',0)});
  if (!f || q.getAll('state').length!==1 || q.get('state')!==f.state || q.getAll('code').length!==1 || !q.get('code') ||
      q.has('error') || q.getAll('iss').length>1 || (q.has('iss') && q.get('iss')!==issuer)) return denied();
  const body=new URLSearchParams({client_id:c.client,redirect_uri:c.callback,code:q.get('code'),code_verifier:f.verifier,grant_type:'authorization_code'});
  const res=await gia('/oauth/token',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},body:body.toString()});
  if (!res.ok) return denied();
  const tokens=await res.json();
  return login(c,await claims(tokens.id_token,c.client,f.nonce),f.returnTo || '/');
}
export async function handleAuth(request,env) {
  const {pathname,searchParams}=new URL(request.url);
  if (!pathname.startsWith('/auth/')) return null;
  const c=config(request,env);
  if (!c) return fail('identity_not_configured',503);
  const m=request.method;
  if (m==='POST' && request.headers.get('Origin')!==c.origin) return fail('origin_denied',403);
  try {
    if (m==='GET' && pathname==='/auth/google') return await google(c,searchParams);
    if (m==='GET' && pathname==='/auth/callback') return await callback(request,c,searchParams);
    if (m==='GET' && pathname==='/auth/me') return json({user:await getUser(request,env)});
    if (m==='GET' && pathname==='/auth/token') {
      // Minting requires the browser cookie session itself, not a Bearer
      // token, so a leaked render token cannot renew itself.
      const user=await cookieUser(c,request);
      if (!user) return fail('login_required',401);
      return json(await mintRenderToken(c,user));
    }
    if (m==='POST' && pathname==='/auth/password') return await password(request,c);
    if (m==='POST' && pathname==='/auth/logout') {
      const headers=new Headers(noStore);
      headers.append('Set-Cookie',cookie(session,'',0));
      headers.append('Set-Cookie',cookie(flow,'',0));
      return json({user:null},200,headers);
    }
    return fail('unknown_route',404);
  } catch {return fail('identity_unavailable',503);}
}
