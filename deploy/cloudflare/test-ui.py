"""Offline UI flow tests. Set BROWSER_BIN to a Chromium executable path."""
import base64, json, os, subprocess
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit
from playwright.sync_api import sync_playwright, expect
os.chdir(Path(__file__).resolve().parent)
nonce='YXV0aGZpeHR1cmVz'
def template(v):
    return subprocess.check_output(['node','--input-type=module','-e','import {page} from "./ui.mjs"; console.log(page('+str(v).lower()+'))'],text=True).replace('__CSP_NONCE__',nonce)
html=[template(False),template(True)]
poll_path='/longlive/jobs/test-123/'+'a'*64
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=os.getenv('BROWSER_BIN'),headless=True)
    for mode,ready in [('embeddings',True),('embeddings',False),('fastwan',True),('h3',True),('fastwan',False),('h3',False),('ltx',True),('longlive',True),('longlive',False)]:
        tab=b.new_page(viewport={'width':1340,'height':880})
        is_video=mode!='longlive'
        path='/fastwan/embeddings' if mode=='embeddings' else '/'+mode
        host=('video' if is_video else 'encoders')+'.gialabs.sh'
        requests=[]; errors=[]; redirects=[]; users=[]
        tab.add_init_script("Object.defineProperty(window,'sessionStorage',{get(){throw Error('blocked')}})")
        tab.on('pageerror', lambda e:errors.append(str(e)))
        def handle(route):
            req=route.request
            u=urlsplit(req.url); x=u.path
            assert u.hostname==host, req.url
            if req.method=='POST':
                assert (req.headers.get('accept')=='application/x-ndjson')==(x=='/fastwan')
            if x in (path,'/') and req.method=='GET':
                return route.fulfill(body=html[is_video],content_type="text/html; charset=utf-8",
                    headers={'Content-Security-Policy':f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; connect-src 'self'; media-src blob:; form-action 'self'"})
            if x in ('/auth/login','/auth/switch'):
                users.append({'email':'test@example.com' if x=='/auth/login' else 'second@example.com','sub':x})
                query=parse_qs(u.query)
                assert query=={'returnTo':[path]}
                redirects.append(query['returnTo'][0])
                # Playwright only intercepts the first URL of a 3xx chain.
                # Keep this fixture offline. The signed 303 is tested by Node.
                return route.fulfill(content_type='text/html',body='<script>location.replace('+json.dumps(redirects[-1])+')</script>')
            if x in ('/auth/me','/auth/logout'):
                if x=='/auth/logout':
                    assert req.method=='POST'
                    users.clear()
                return route.fulfill(json={'user':users[-1] if users else None})
            if x=='/health':return route.fulfill(json={'endpoints':{mode:ready}})
            if x==path+'/prepare' and req.method=='POST':
                assert req.headers['x-gia-expected-subject']==quote(users[-1]['sub'],safe='')
                return route.fulfill(json={'ready':True})
            if x==path and req.method=='POST':
                requests.append(req.post_data_json)
                if mode=='longlive':return route.fulfill(status=202,json={'poll':poll_path})
                if mode=='embeddings':return route.fulfill(body=b'abcde',content_type='application/octet-stream')
            if x==poll_path or x in ('/ltx','/fastwan','/h3'):
                return route.fulfill(body=b'abcdef',content_type='video/mp4')
            raise Exception(req.url)
        tab.route('**/*',handle)
        if mode in ('ltx','longlive') and ready:
            tab.goto('https://'+host+'/')
            expect(tab.locator('nav a[aria-current]')).to_have_attribute('id',mode)
        tab.goto('https://'+host+path)
        expect(tab.locator('#api')).to_have_text('POST '+path)
        expect(tab.locator('#embeddings')).to_have_attribute('href','https://video.gialabs.sh/fastwan/embeddings')
        tab.wait_for_selector('#login')
        expect(tab.locator('#login')).to_have_text('Continue with Gia')
        assert tab.locator('#login').get_attribute('href')=='/auth/login?returnTo='+quote(path,safe='')
        assert tab.locator('input[type=password]').count()==0
        if os.getenv('SNAP') and ready: tab.screenshot(path='/tmp/console-'+mode+'.png',full_page=True)
        with tab.expect_request('https://'+host+path):
            tab.click('#login')
        assert redirects==[path]
        expect(tab.locator('#identity')).to_have_text('test@example.com')
        expect(tab.get_by_text('Manage account')).to_have_attribute('href','https://account.gia.sh/')
        assert tab.locator('#switch').get_attribute('href')=='/auth/switch?returnTo='+quote(path,safe='')
        with tab.expect_request('https://'+host+path):
            tab.click('#switch')
        assert redirects==[path,path]
        expect(tab.locator('#identity')).to_have_text('second@example.com')
        expect(tab.locator('nav a[aria-current]')).to_have_attribute('id',mode)
        assert tab.url=='https://'+host+path
        assert tab.locator('#run').is_disabled()
        tab.set_viewport_size({'width':320,'height':850})
        assert tab.locator('nav a').count()==5
        for item in tab.locator('nav a').all():
            expect(item).to_be_in_viewport()
        assert tab.evaluate('document.body.scrollWidth<=innerWidth')
        tab.wait_for_selector('#logout')
        assert not requests
        tab.fill('#prompt','☀'*2000)
        assert tab.is_disabled('#run')
        tab.fill('#prompt','A lighthouse')
        if ready:
            tab.click('#run');tab.wait_for_selector('#download',timeout=8000)
            expected={'prompt':'A lighthouse'}
            if mode=='embeddings':expected.update(format='safetensors')
            elif mode=='fastwan':expected.update(seed=1,frames=16,model='self-forcing-int4')
            elif mode=='h3':expected.update(seed=1,frames=124,model='fasth3-v2')
            else: expected.update(seed=1,frames=9 if mode=='ltx' else 24)
            assert requests==[expected],requests
            with tab.expect_download() as incoming:tab.click('#download')
            assert incoming.value.suggested_filename.endswith('.safetensors' if mode=='embeddings' else '.mp4')
            if mode=='embeddings':
                tab.select_option('#format','emb1')
                tab.click('#run');tab.wait_for_selector('#download')
                assert requests[-1]['format']=='emb1'
            if mode in ('fastwan','h3'):
                models=['self-forcing-int4','self-forcing','self-forcing-int8','fastwan','fastwan-int4','fastwan-int8'] if mode=='fastwan' else ['fasth3-v2','fasth3-qad-v2','fasth3-trim-fp8','h3-plug4']
                assert tab.locator('#variant option').all_text_contents()==models
                if mode=='h3':assert tab.is_disabled('#frames')
                for model in models:
                    tab.select_option('#variant',model)
                    if mode=='fastwan':
                        limit=81 if model.startswith('fastwan') else 960
                        assert tab.get_attribute('#count','max')==str(limit)
                        tab.fill('#count',str(limit+1))
                        assert not tab.evaluate("document.getElementById('generate').checkValidity()")
                        tab.fill('#count',str(limit))
                    tab.click('#run');tab.wait_for_selector('#download')
                    assert requests[-1]==dict(expected,model=model,frames=124 if mode=='h3' else limit)
        else:assert tab.is_disabled('#run')
        tab.click('#logout');tab.wait_for_selector('#login')
        assert tab.is_hidden('#download') and tab.input_value('#prompt')==''
        assert not errors,errors
        print(mode,ready,'OK',flush=True)
        tab.close()
    # Force NDJSON records to span arbitrary fetch boundaries. Track progress
    # before the final chunk and verify no failed stream triggers a second POST.
    tab=b.new_page()
    errors=[]; streams=[]
    tab.on('pageerror',lambda error:errors.append(str(error)))
    tab.add_init_script("""{
      const realFetch=window.fetch;
      window.fetch=async (url,opts)=>{
        const r=await realFetch(url,opts);
        if(url!='/fastwan'||!r.headers.get('content-type').includes('ndjson'))return r;
        const bytes=new Uint8Array(await r.arrayBuffer());
        let offset=0;
        return new Response(new ReadableStream({pull(c){
          if(offset>=bytes.length){c.close();return}
          if(offset===35)window.progress=document.querySelector('#feedback').textContent;
          c.enqueue(bytes.slice(offset,offset+7));offset+=7;
        }}),{headers:r.headers});
      };
    }""")
    mp4=bytes.fromhex('000000106674797069736f6d00000200')
    def chunk(data):return {'chunk':base64.b64encode(data).decode()}
    frames=[{'status':'rendering'},{'status':'rendering'},chunk(mp4[:6]),chunk(mp4[6:])]
    cases={
        'ok':frames+[{'status':'complete'}],
        'fail':frames+[{'status':'failed','code':503}],
        'partial':frames,
        'bad-header':[chunk(b'bad data!'),{'status':'complete'}],
    }
    def streaming(route):
        req=route.request
        u=urlsplit(req.url)
        assert u.hostname=='video.gialabs.sh'
        if u.path=='/fastwan' and req.method=='GET':return route.fulfill(body=html[True],content_type='text/html')
        if u.path=='/health':return route.fulfill(json={'endpoints':{'fastwan':True}})
        if u.path=='/auth/me':return route.fulfill(json={'user':{'sub':'test'}})
        if u.path=='/fastwan/prepare':
            assert req.headers.get('accept')!='application/x-ndjson'
            return route.fulfill(json={'ready':True})
        assert u.path=='/fastwan' and req.method=='POST' and req.headers['accept']=='application/x-ndjson'
        name=req.post_data_json['prompt'];streams.append(name)
        if name=='json':return route.fulfill(status=429,json={'error':'rate_limited'})
        return route.fulfill(body='\r\n'.join(map(json.dumps,cases[name]))+'\n',content_type='application/x-ndjson; charset=utf-8')
    tab.route('**/*',streaming)
    tab.goto('https://video.gialabs.sh/fastwan')
    for name in [*cases,'json']:
        tab.fill('#prompt',name);tab.click('#run')
        expect(tab.locator('#run')).to_be_enabled()
        if name=='ok':
            expect(tab.locator('#download')).to_be_visible()
            assert 'Rendering your clip… ' in tab.evaluate('window.progress')
            with tab.expect_download() as result:tab.click('#download')
            assert result.value.path().read_bytes()==mp4
        else:
            expect(tab.locator('#download')).to_be_hidden()
            expected={'fail':'503','json':'request limit'}.get(name,'interrupted')
            expect(tab.locator('#feedback')).to_contain_text(expected)
    assert streams==[*cases,'json'] and not errors,(streams,errors)
    print('FastWan incremental, failed, incomplete, invalid MP4, JSON and no replay verified',flush=True)
    tab.close()
    # Simulate one paid job, a reload and an expired session. No replay of
    # either POST is allowed, even when signed in as a different account.
    for blocked in [False,True]:
        tab=b.new_page()
        if blocked:tab.add_init_script("Object.defineProperty(window,'sessionStorage',{get(){throw Error('blocked')}})")
        user={'sub':'user-1','email':'me@example.com'}
        calls=[]; errors=[]
        tab.on('pageerror',lambda error:errors.append(str(error)))
        def queued(route):
            req=route.request
            u=urlsplit(req.url)
            assert u.hostname=='encoders.gialabs.sh',req.url
            x=u.path
            if x=='/longlive' and req.method=='GET':return route.fulfill(body=html[False],content_type='text/html')
            if x=='/health':return route.fulfill(json={'endpoints':{'longlive':True}})
            if x=='/auth/me':return route.fulfill(json={'user':user})
            if x=='/auth/login':
                assert parse_qs(u.query)=={'returnTo':['/longlive']}
                return route.fulfill(content_type='text/html',body='<p>Mock Gia sign-in</p>')
            if x=='/auth/logout':return route.fulfill(json={'user':None})
            calls.append((req.method,x))
            if x=='/longlive/prepare':return route.fulfill(json={'ready':True})
            if x=='/longlive':return route.fulfill(status=202,json={'poll':poll_path})
            assert req.headers['x-gia-expected-subject']=='user-1'
            assert x==poll_path and req.method=='GET'
            if len(calls)==3:return route.fulfill(status=401,json={'error':'login_required'})
            return route.fulfill(body=b'fixture',content_type='video/mp4')
        tab.context.route('**/*',queued)
        tab.goto('https://encoders.gialabs.sh/longlive')
        tab.fill('#prompt','Private prompt');tab.click('#run')
        expect(tab.locator('#feedback')).to_contain_text('Job accepted')
        if not blocked:
            assert tab.evaluate("JSON.parse(sessionStorage.getItem('gia-longlive-v1'))")=={'sub':'user-1','poll':poll_path}
            user={'sub':'user-2'}
            tab.reload()
            expect(tab.locator('#logout')).to_be_visible()
            assert len(calls)==2
            user={'sub':'user-1'}
            tab.reload()
        tab.wait_for_selector('#login',timeout=8000)
        user=None
        with tab.context.expect_page() as popup:
            tab.click('#login')
        signin=popup.value
        expect(signin.locator('p')).to_have_text('Mock Gia sign-in')
        assert signin.evaluate('!window.opener')
        tab.click('#check')
        expect(tab.locator('#error')).to_contain_text('Finish signing in')
        user={'sub':'user-1'}
        signin.close()
        tab.evaluate("window.dispatchEvent(new Event('focus'))")
        tab.wait_for_selector('#download')
        if blocked: assert tab.input_value('#prompt')=='Private prompt'
        assert calls==[('POST','/longlive/prepare'),('POST','/longlive'),('GET',poll_path),('GET',poll_path)],calls
        if not blocked:
            assert tab.evaluate("sessionStorage.getItem('gia-longlive-v1')")==None
            tab.evaluate("sessionStorage.setItem('gia-longlive-v1',JSON.stringify({sub:'user-1',poll:'//example.com/longlive/jobs/evil'}))")
            tab.reload()
            expect(tab.locator('#logout')).to_be_visible()
            assert len(calls)==4
            tab.fill('#prompt','Cancel this one');tab.click('#run')
            expect(tab.locator('#feedback')).to_contain_text('Job accepted')
            tab.click('#logout');tab.wait_for_selector('#login')
            assert tab.evaluate("sessionStorage.getItem('gia-longlive-v1')")==None
        assert not errors,errors
        print('LongLive resume verified, storage blocked =',blocked,flush=True)
        tab.close()
    b.close()
