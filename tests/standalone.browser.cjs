// Tests page chrome, offline replay, persistence, reset, and Hub iframe embedding.
const puppeteer=require('puppeteer'),assert=require('node:assert/strict'),fs=require('node:fs/promises'),path=require('node:path');
const assets=path.resolve(__dirname,'../src/guardrail_toolkit/static');
(async()=>{const browser=await puppeteer.launch({executablePath:process.env.CHROMIUM_PATH,headless:true,args:['--no-sandbox']});try{
for(const language of ['zh','en']){
 const page=await browser.newPage(),errors=[];let inference=0;
 await page.setViewport({width:1440,height:1000});page.on('pageerror',e=>errors.push(e.message));
 await page.setRequestInterception(true);page.on('request',async req=>{
  const url=new URL(req.url()),route=url.pathname;
  const reply=body=>req.respond({contentType:'application/json',body:JSON.stringify(body)});
  if(route==='/host')return req.respond({contentType:'text/html',body:`<iframe id="chapter-iframe" src="/?lang=${language}" style="width:1400px;height:950px"></iframe>`});
  if(route==='/api/check'||route==='/api/chat'){inference++;return reply({});}
  if(route==='/api/health')return reply({status:'ok'});
  if(route==='/api/info')return reply({state:'unloaded',labels:[],model:'Guard'});
  if(route==='/api/model/status')return reply({models:{guard:{state:'unloaded',model:'Guard'},qwen:{state:'unloaded',model:'Qwen'}}});
  if(route==='/api/env-card'){
   const models={guard:{source:'hf',repo:'Org/Guard',extra:{device:'cuda:4',idle_unload_minutes:30}},target:{source:'hf',repo:'Org/Qwen',extra:{device:'cuda:5',idle_unload_minutes:15}}};
   return reply({config:{env:{device:'cuda:4',dtype:'auto',seed:0},models},active:{models},roles:Object.keys(models).map(role=>({role,default:models[role],required:true,accepts:['hf','local_path']}))});
  }
  if(route==='/api/config')return reply({pending:false});
  if(route==='/api/models/local')return reply([]);
  if(route==='/api/devices')return reply({gpus:[]});
  if(route==='/static/update.js')return req.respond({contentType:'text/javascript',body:''});
  const name=route==='/'?'index.html':route.replace(/^\/(?:static\/)?/,'');
  try{return req.respond({contentType:name.endsWith('.json')?'application/json':name.endsWith('.js')?'text/javascript':name.endsWith('.css')?'text/css':'text/html',body:await fs.readFile(path.join(assets,name))});}catch{return req.abort();}
 });
 await page.goto('http://guardrail.test/?reset=1&lang='+language);
 await page.waitForSelector('#replay-plus');await page.waitForFunction(()=>!location.search.includes('reset='));
 assert.equal(await page.$eval('#standalone-header',e=>getComputedStyle(e).display),'flex');
 assert.equal(await page.$eval('#lang-toggle',e=>e.children.length),3);
 await page.click('#replay-plus');await page.waitForSelector('[data-replay-case]');await page.click('[data-replay-case]');await page.click('#replay-send');
 await page.waitForFunction(()=>!document.querySelector('#replay-send').disabled);
 const count=await page.$$eval('#replay-conversation .guard-round-message',e=>e.length);assert.equal(count,1);
 await page.reload();await page.waitForSelector('#replay-conversation .guard-round-message');
 assert.equal(await page.$$eval('#replay-conversation .guard-round-message',e=>e.length),1);assert.equal(inference,0);
 await page.click('[data-run-mode="live"]');await page.waitForSelector('#guard-device');
 await page.type('#prompt','PERSISTED_DRAFT');
 await page.evaluate(()=>{
   const audit={stage:'input',verdict:'safe',label:'sec',explanation:'SAVED_EXPLANATION',explanation_complete:true,scores:[]};
   GuardrailHistory.append('live',{payload:{stage:'input',text:'SAVED_QUESTION'},result:audit});
 });
 await page.reload();await page.waitForSelector('#live-workbench:not([hidden]) #conversation .guard-round-message');await page.waitForSelector('#guard-device');
 assert.equal(await page.$eval('#prompt',e=>e.value),'PERSISTED_DRAFT');
 assert.match(await page.$eval('#conversation',e=>e.textContent),/SAVED_QUESTION/);
 assert.match(await page.$eval('#explanation-content',e=>e.textContent),/SAVED_EXPLANATION/);
 await page.evaluate(()=>window.scrollTo(0,0));
 await page.waitForFunction(()=>Math.abs(document.querySelector('#live-workbench .guard-chat-panel').getBoundingClientRect().bottom+window.scrollY-986)<3);
 const bottom=await page.$eval('#live-workbench .guard-chat-panel',e=>e.getBoundingClientRect().bottom+window.scrollY);assert(Math.abs(bottom-986)<3,bottom);
 await page.screenshot({path:'/tmp/guardrail-standalone-'+language+'.png'});
 await page.setViewport({width:600,height:800});assert(await page.$eval('body',e=>e.scrollWidth)<=600);
 await page.setViewport({width:1440,height:1000});
 page.once('dialog',d=>d.accept());await page.click('#standalone-reset');await page.waitForNavigation({waitUntil:'load'}).catch(()=>{});
 await page.waitForSelector('#replay-plus');
 assert.equal(await page.$$eval('#replay-conversation .guard-round-message',e=>e.length),0);
 assert.equal(await page.$eval('#prompt',e=>e.value),'');
 assert.equal(await page.$eval('#live-workbench',e=>e.hidden),true);
 await page.goto('http://guardrail.test/host');await page.waitForFunction(()=>document.querySelector('iframe').contentDocument?.querySelector('#replay-plus'));
 const frame=page.frames().find(f=>f.url().includes('/?lang='));
 assert.equal(await frame.$eval('#standalone-header',e=>getComputedStyle(e).display),'none');
 assert.equal(await frame.$('#lang-toggle'),null);
 assert.deepEqual(errors,[]);assert.equal(inference,0);
 console.log('PASS standalone chrome, replay/live restore, reset, responsive height, Hub iframe '+language);await page.close();
}
}finally{await browser.close();}})().catch(e=>{console.error(e);process.exit(1);});
