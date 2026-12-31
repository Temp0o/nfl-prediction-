// Opens the built page in a real browser with a fixed clock and different update states, and prints what it says. Used by test_ui_browser.py.
const {chromium}=require('playwright'),http=require('http'),fs=require('fs'),path=require('path');
const dir=process.argv[2],cases=JSON.parse(fs.readFileSync(0,'utf8'));
(async()=>{const b=await chromium.launch(),out=[];
for(const c of cases){const hits={n:0};
const srv=http.createServer((q,r)=>{const u=q.url.split('?')[0];
if(u==='/status.json'){hits.n++;const s=hits.n>1&&c.later!==undefined?c.later:c.status;if(s===null){r.writeHead(404);return r.end()}r.writeHead(200,{'content-type':'application/json'});return r.end(typeof s==='string'?s:JSON.stringify(s))}
let f=path.join(dir,u==='/'?'index.html':u);fs.readFile(f,(e,t)=>{r.writeHead(e?404:200,{'content-type':f.endsWith('.html')?'text/html':'application/octet-stream'});if(e)return r.end();
if(u==='/'){let s=t.toString();const m=s.match(/(<script type="application\/json" id="data">)([\s\S]*?)(<\/script>)/),d=JSON.parse(m[2]);Object.assign(d,c.data||{});const w=d.weeks[d.weeks.length-1];
for(const g of w.games)if(c.final&&c.final[g.game_id])g.final=c.final[g.game_id];s=s.replace(m[0],()=>m[1]+JSON.stringify(d).replace(/</g,'\\u003c')+m[3]);return r.end(s)}r.end(t)})});
await new Promise(k=>srv.listen(0,k));
const x=await b.newContext({viewport:{width:c.width||1280,height:c.height||900},timezoneId:'America/New_York',locale:'en-US'}),p=await x.newPage(),errs=[];p.on('pageerror',e=>errs.push(e.message));
await p.clock.install({time:new Date(c.now)});await p.goto(`http://127.0.0.1:${srv.address().port}/${c.hash||''}`);await p.waitForTimeout(150);
if(c.hours){await p.clock.fastForward(c.hours*36e5);await p.waitForTimeout(200)}
if(c.week){await p.click(`#weeks button[data-w="${c.week}"]`);await p.waitForTimeout(50)}
if(c.pick){await p.check(`#opt input[value=${c.pick}]`);await p.waitForTimeout(50)}
if(c.reload){await p.reload();await p.waitForTimeout(150)}
if(c.find){await p.click('#flt>summary');await p.fill('#find',c.find);await p.waitForTimeout(50)}
if(c.team){await p.selectOption('#sa',c.team);if(c.against)await p.selectOption('#sbx',c.against);await p.selectOption('#sse',c.season||'');await p.evaluate(()=>document.querySelectorAll('#pys details').forEach(d=>d.open=true))}
out.push(await p.evaluate(()=>({alerts:document.getElementById('alerts').innerText,ages:document.getElementById('ages').innerText,title:document.getElementById('gh').innerText,sub:document.getElementById('gs').textContent,
board:document.getElementById('board').innerText,option:document.querySelector('#opt input:checked').value,line:document.getElementById('vl').innerText,game:document.querySelector('[data-v=game]').innerText,closed:[...document.querySelectorAll('#opt input:disabled')].map(e=>e.value),note:document.getElementById('od').textContent,past:document.getElementById('ph').innerText,scores:document.getElementById('pls').innerText+document.getElementById('pys').innerText,games:document.querySelectorAll('a.g').length,wide:document.documentElement.scrollWidth-innerWidth,cut:[...document.querySelectorAll('main *')].filter(e=>!e.closest('.scroll,svg,.sr,.f')&&e.getClientRects().length&&e.getBoundingClientRect().right>innerWidth+1).length})));
const x1=out[out.length-1];
// which of the four tab panels show, and whether the chosen tab says so to a screen reader
const tabs=async()=>{let text='',ok=true;for(const t of ['pick','stats','injuries','past']){await p.click('#tab-'+t);const s=await p.evaluate(t=>({shown:[...document.querySelectorAll('[role=tabpanel]')].filter(e=>e.getClientRects().length).map(e=>e.id),on:[...document.querySelectorAll('[role=tab][aria-selected=true]')].map(e=>e.id),text:document.getElementById('pn-'+t).innerText,wide:document.documentElement.scrollWidth-innerWidth,cut:[...document.querySelectorAll('main *')].filter(e=>!e.closest('.scroll,svg,.sr,.f')&&e.getClientRects().length&&e.getBoundingClientRect().right>innerWidth+1).length}),t);
ok=ok&&s.shown.join()==='pn-'+t&&s.on.join()==='tab-'+t;x1.wide=Math.max(x1.wide,s.wide);x1.cut+=s.cut;text+='\n'+s.text}return{text,ok}};
const at=()=>p.evaluate(()=>({game:!document.querySelector('[data-v=game]').hidden,list:!document.querySelector('[data-v=games]').hidden,y:Math.round(scrollY),hash:location.hash,head:document.querySelector('[data-v=game]').innerText,rows:document.querySelectorAll('[data-v=games] a.g').length,focus:document.activeElement.id}));
if(c.open){await p.locator('a.g').first().click();await p.waitForTimeout(80);x1.head=(await at()).head;const t=await tabs();x1.tabs=t.ok;x1.board+=x1.head+t.text}
if(c.walk){await p.evaluate(()=>scrollTo(0,400));const from=(await at()).y;const row=p.locator('a.g').nth(4),id=await row.getAttribute('id');await row.click();await p.waitForTimeout(80);const inside=await at();
await p.click('a.step >> text=Next');await p.waitForTimeout(80);const next=await at();await p.goBack();await p.waitForTimeout(80);const back=await at();
await p.locator('#'+id).click();await p.waitForTimeout(80);await p.click('.gnav a.back');await p.waitForTimeout(80);x1.walk={from,id,inside,next,back,button:await at()}}
if(c.direct){const a=await at();await p.click('[data-v=game] a.back');await p.waitForTimeout(80);x1.direct={before:a,after:await at()};const t=await p.goBack().then(()=>p.waitForTimeout(80)).then(tabs);x1.tabs=t.ok;x1.board=t.text}
if(c.bar){x1.bar=await p.evaluate(()=>[...document.querySelectorAll('nav a')].map(a=>{const r=a.getBoundingClientRect();return{label:a.innerText.trim(),w:r.width,h:r.height,left:r.left,right:r.right,bottom:r.bottom,icon:a.querySelector('svg').getBoundingClientRect().width,view:innerHeight}}))}
x1.errors=errs;await x.close();srv.close()}
await b.close();console.log(JSON.stringify(out))})().catch(e=>{console.error(e);process.exit(1)});
