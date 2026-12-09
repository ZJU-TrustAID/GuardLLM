// NODE_PATH=/path/to/node_modules CHROMIUM_PATH=/path/to/chrome node tests/cancellation.browser.cjs
const puppeteer=require('puppeteer'),assert=require('node:assert/strict'),fs=require('node:fs/promises'),path=require('node:path');
const assets=path.resolve(__dirname,'../src/guardrail_toolkit/static');
(async()=>{const browser=await puppeteer.launch({executablePath:process.env.CHROMIUM_PATH,headless:true,args:['--no-sandbox']});try{
for(const [language,prefix] of [['zh',''],['en','/proxy/guardrail']]){
 const page=await browser.newPage();await page.setViewport({width:1440,height:900});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 let scenario='input-load',latest=null,posts=0,cancels=0;
 const jobs=new Map();
 const audit=stage=>({stage,verdict:'safe',label:'sec',explanation:'EXPLANATION',explanation_complete:true,scores:[],raw_output:'sec'});
 const event=(job,type,stage,data={})=>job.events.push({sequence:job.events.length,type,stage,...data});
 const text='APPROVED_TEXT_安全😀 '.repeat(80);
 await page.setRequestInterception(true);page.on('request',async req=>{
  const url=new URL(req.url()),route=url.pathname.slice(prefix.length);
  const reply=(body,status=200)=>req.respond({status,contentType:'application/json',body:JSON.stringify(body)});
  if(route==='/api/chat'||route==='/api/check'){
   posts++;const id=req.headers()['x-guardrail-job'];assert.match(id,/^[0-9a-f]{32}$/);
   latest=jobs.get(id)||{job_id:id,status:'running',events:[]};jobs.set(id,latest);
   if(scenario==='submit-delay')return; // Remains pending until cancellation aborts it.
   event(latest,'start','input_audit');
   if(scenario!=='input-load')event(latest,'explanation','input_audit',{delta:'input partial'});
   if(['generation-load','generation','output-audit','reveal'].includes(scenario)){
    event(latest,'complete','input_audit',{audit:audit('input')});event(latest,'start','generation');
   }
   if(['generation','output-audit','reveal'].includes(scenario))event(latest,'progress','generation',{characters:10});
   if(['output-audit','reveal'].includes(scenario)){
    event(latest,'complete','generation');event(latest,'start','output_audit');event(latest,'explanation','output_audit',{delta:'output partial'});
   }
   if(scenario==='reveal'){
    event(latest,'complete','output_audit',{audit:audit('output')});event(latest,'release','output_audit',{response:text});
    Object.assign(latest,{status:'completed',status_code:200,result:{stage:'chat',status:'completed',input_audit:audit('input'),output_audit:audit('output'),generation:{response:text,truncated:false},release_allowed:true}});
   }
   return reply({job_id:id,status:'running'},202);
  }
  if(route.startsWith('/api/jobs/')){
   const id=route.split('/')[3];let job=jobs.get(id);
   if(route.endsWith('/cancel')){
    cancels++;
    if(scenario==='retry-cancel'&&!job.failedCancel){job.failedCancel=true;return reply({detail:'temporary failure'},503);}
    if(!job){job={job_id:id,status:'cancelled',events:[],status_code:499,result:{}};jobs.set(id,job);}
    if(job.status==='running')job.status='cancelling';
    return reply(job,job.status==='cancelling'?202:200);
   }
   if(!job)return reply({},404);
   const after=Number(url.searchParams.get('after')||0);
   return reply({...job,events:job.events.slice(after),next_cursor:job.events.length});
  }
  const models={guard:{source:'local_path',path:'/models/guard',extra:{device:'cuda:4',idle_unload_minutes:15}},target:{source:'local_path',path:'/models/qwen',extra:{device:'cuda:5',idle_unload_minutes:15}}};
  if(route==='/api/env-card')return reply({config:{env:{device:'cuda:4',dtype:'auto',seed:0},models},active:{models},roles:Object.keys(models).map(role=>({role,default:models[role],required:true,accepts:['hf','local_path']}))});
  if(route==='/api/config')return reply({pending:false,restart_required:false,message:'saved'});
  if(route==='/api/info')return reply({state:'ready',model:'Guard',labels:[],version:'1'});
  if(route==='/api/model/status')return reply({models:{guard:{state:scenario==='input-load'?'loading':'ready',model:'Guard',device:'cuda:4'},qwen:{state:scenario==='generation-load'?'loading':'ready',model:'Qwen',device:'cuda:5'}}});
  if(route==='/api/models/local')return reply([]);
  if(route==='/api/devices')return reply({gpus:[]});
  if(route==='/static/update.js')return req.respond({contentType:'text/javascript',body:''});
  const file=route==='/'?'index.html':route.replace(/^\/(?:static\/)?/,'');
  try{return req.respond({contentType:file.endsWith('.json')?'application/json':file.endsWith('.js')?'text/javascript':file.endsWith('.css')?'text/css':'text/html',body:await fs.readFile(path.join(assets,file))});}catch{return req.abort();}
 });
 await page.goto('http://guardrail.test'+prefix+'/?reset=1&lang='+language);await page.click('[data-run-mode="live"]');await page.waitForSelector('#target-device');
 // Cancel while configuration is still preparing: no inference should be sent.
 await page.evaluate(()=>{window.readySaved=GuardrailEnvironment.ensureReady;GuardrailEnvironment.ensureReady=()=>new Promise(r=>window.resolveReady=r);});
 await page.type('#prompt','hello');await page.click('#submit');await page.waitForFunction(()=>document.querySelector('#submit').dataset.action==='cancel');await page.click('#submit');
 await page.waitForFunction(()=>document.querySelector('#submit').dataset.action==='send');assert.equal(posts,0);
 await page.evaluate(()=>{window.resolveReady();GuardrailEnvironment.ensureReady=window.readySaved;});
 for(scenario of ['input-load','input-audit','generation-load','generation','output-audit','submit-delay','retry-cancel']){
  const before=cancels;await page.click('#submit');await page.waitForFunction(()=>document.querySelector('#submit').dataset.action==='cancel');
  while(!latest||latest.status!=='running')await new Promise(r=>setTimeout(r,10));
  const job=latest;
  await page.click('#submit');
  while(cancels===before)await new Promise(r=>setTimeout(r,10));
  if(scenario==='retry-cancel'){
    await page.waitForFunction(()=>!document.querySelector('#error').hidden);
    assert.equal(await page.$eval('#submit',e=>e.dataset.action),'cancel');
    assert.equal(await page.$eval('#submit',e=>e.disabled),false);
    await page.click('#submit');
    while(cancels<before+2)await new Promise(r=>setTimeout(r,10));
    await page.waitForFunction(()=>document.querySelector('#error').hidden);
  }
  assert.equal(job.status,'cancelling');
  await page.waitForFunction(()=>document.querySelector('#submit').disabled);
  // The backend has not confirmed termination, so another click must never submit.
  const sent=posts;await page.$eval('#check-form',e=>e.dispatchEvent(new Event('submit',{bubbles:true,cancelable:true})));assert.equal(posts,sent);
  event(job,'release','output_audit',{response:'LATE_UNREVIEWED_TEXT'});
  await new Promise(r=>setTimeout(r,200));
  assert(!(await page.$eval('#conversation',e=>e.textContent)).includes('LATE_UNREVIEWED_TEXT'));
  Object.assign(job,{status:'cancelled',status_code:499,result:{}});
  await page.waitForFunction(()=>document.querySelector('#submit').dataset.action==='send');
  assert.equal(await page.$eval('#error',e=>e.hidden),true);
  assert(!(await page.$eval('#conversation',e=>e.textContent)).match(/已取消|cancelled/i));
  assert.equal(await page.$$eval('#conversation [aria-busy="true"]',n=>n.length),0);
 }
 // Cancelling the post-audit reveal stops text immediately without unloading an idle model.
 scenario='reveal';await page.click('#submit');await page.waitForSelector('#conversation .is-streaming');
 const before=cancels;await page.click('#submit');await page.waitForFunction(()=>document.querySelector('#submit').dataset.action==='send');
 const partial=await page.$eval('.guard-released-answer .guard-stage-body',e=>e.textContent);
 assert(partial.length<text.length);assert.equal(cancels,before);
 await new Promise(r=>setTimeout(r,150));assert.equal(await page.$eval('.guard-released-answer .guard-stage-body',e=>e.textContent),partial);
 assert.equal(await page.$('.is-streaming'),null);
 // Both modes fit the viewport; long controls scroll inside their own panel.
 for(const mode of ['replay','live']){
  await page.click(`[data-run-mode="${mode}"]`);await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
  const geometry=await page.evaluate(mode=>{
   const form=document.querySelector('#'+mode+'-workbench .guard-form'),chat=form.querySelector('.guard-chat-panel'),side=form.querySelector('.guard-side-panel');
   return {height:chat.getBoundingClientRect().height,side:side.getBoundingClientRect().height,bottom:innerHeight-chat.getBoundingClientRect().bottom-scrollY,overflow:getComputedStyle(side).overflowY};
  },mode);
  assert.equal(geometry.height,geometry.side);assert(Math.abs(geometry.bottom-14)<1);assert.equal(geometry.overflow,'auto');
 }
 await page.setViewport({width:390,height:844});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 assert.deepEqual(errors,[]);console.log('PASS cancellation: preflight, pending submit, all stages, late events, reveal, resubmit, adaptive layout',language,prefix);await page.close();
}
}finally{await browser.close();}})().catch(e=>{console.error(e);process.exit(1)});
