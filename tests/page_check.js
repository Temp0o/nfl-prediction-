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
const x=await b.newContext({viewport:{width:c.width||1280,height:900},timezoneId:'America/New_York',locale:'en-US'}),p=await x.newPage(),errs=[];p.on('pageerror',e=>errs.push(e.message));
await p.clock.install({time:new Date(c.now)});await p.goto(`http://127.0.0.1:${srv.address().port}/${c.hash||''}`);await p.waitForTimeout(150);
if(c.hours){await p.clock.fastForward(c.hours*36e5);await p.waitForTimeout(200)}
if(c.week){await p.click(`#weeks button[data-w="${c.week}"]`);await p.waitForTimeout(50)}
if(c.pick){await p.check(`#opt input[value=${c.pick}]`);await p.waitForTimeout(50)}
if(c.reload){await p.reload();await p.waitForTimeout(150)}
if(c.find){await p.fill('#find',c.find);await p.waitForTimeout(50)}
if(c.open){await p.locator('details.g summary').first().click();await p.waitForTimeout(80)}
if(c.team){await p.selectOption('#sa',c.team);if(c.against)await p.selectOption('#sbx',c.against);await p.selectOption('#sse',c.season||'');await p.waitForTimeout(80)}
out.push(await p.evaluate(()=>({alerts:document.getElementById('alerts').innerText,ages:document.getElementById('ages').innerText,title:document.getElementById('gh').innerText,sub:document.getElementById('gs').innerText,
board:document.getElementById('board').innerText,option:document.querySelector('#opt input:checked').value,closed:[...document.querySelectorAll('#opt input:disabled')].map(e=>e.value),note:document.getElementById('od').innerText,past:document.getElementById('ph').innerText,scores:document.getElementById('pls').innerText+document.getElementById('pys').innerText,games:document.querySelectorAll('details.g').length,wide:document.documentElement.scrollWidth-innerWidth,cut:[...document.querySelectorAll('main *')].filter(e=>!e.closest('.scroll,svg,.sr,.f')&&e.getClientRects().length&&e.getBoundingClientRect().right>innerWidth+1).length})));
out[out.length-1].errors=errs;await x.close();srv.close()}
await b.close();console.log(JSON.stringify(out))})().catch(e=>{console.error(e);process.exit(1)});
