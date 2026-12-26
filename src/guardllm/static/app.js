'use strict';
const $ = (id) => document.getElementById(id);
let stage = 'chat';
let auditMode = 'dynamic';
let busy = false;
let modelState = 'unloaded';
let unloading = false;
let statusPending = false;
let statusAgain = false;
let activeRound = null;
const roundRequests=new WeakMap();
let activeRequest = null;
let examples = {};
window.GuardrailContent.then(content => {
  const ids = {safe:'static-input', risk:'input-blocked', outputRisk:'output-blocked', refusal:'static-refusal'};
  for (const [key,id] of Object.entries(ids)) {
    const record = content.examples.find(item => item.id === id);
    if (record) examples[key] = {stage:record.request.stage || 'input', text:record.request.text, response:record.request.response || ''};
  }
  document.querySelectorAll('[data-example]').forEach(button => { button.disabled = !examples[button.dataset.example]; });
});

function count() {
  $('prompt-count').textContent = `${$('prompt').value.length}${t("ui.characters")}`;
  $('response-count').textContent = `${$('response').value.length}${t("ui.characters")}`;
}
function setStage(mode=auditMode) {
  if (busy) return;
  if (['dynamic','static'].includes(mode)) auditMode=mode;
  if (window.GuardrailEnvironment?.generationAvailable === false) auditMode='static';
  stage=auditMode==='dynamic'?'chat':$('static-target').value;
  const supplied=stage==='output';
  window.GuardrailEnvironment?.setNeeds(stage==='chat');
  document.querySelectorAll('[data-audit-mode]').forEach(button=>{
    const active=button.dataset.auditMode===auditMode;
    button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));
  });
  $('static-target-field').hidden=auditMode!=='static';
  closeExamples();
  $('live-composer').classList.toggle('is-output-audit',supplied);
  $('prompt-heading').classList.toggle('sr-only',!supplied);
  $('prompt-label').textContent=t(supplied?'flow.output.question_label':'ui.user.request');
  $('prompt').placeholder=t(supplied?'flow.output.question_placeholder':'ui.enter.a.user.request.to.audit');
  $('output-audit-actions').hidden=!supplied;
  if(supplied){
    $('output-audit-actions').append($('examples-toggle'),$('submit'),$('examples-popover'));
  }else{
    $('prompt-inputbar').prepend($('examples-toggle'));
    $('prompt-inputbar').append($('submit'),$('examples-popover'));
  }
  const empty=$('conversation').querySelector('.guard-empty');
  if(empty){
    empty.querySelector('.guard-welcome').textContent=t(supplied?'flow.output.welcome':'ui.welcome.to.the.safety.guardrail.assistant');
    empty.querySelector('p:not(.guard-welcome)').textContent=t(supplied?'flow.output.instructions':'ui.choose.an.example.with.or.enter.content.to.start.an.audit');
  }
  $('response-field').hidden=!supplied;
  $('response').required=supplied;
  $('generation-budget').hidden=stage!=='chat';
  $('generation-tokens').disabled=stage!=='chat';
  $('mode-description').textContent=t('flow.mode.'+stage);
  $('submit-text').textContent=t(stage==='output'?'flow.output.submit':stage==='chat'?'ui.send.and.audit':'ui.run.safety.check');
  autosizePrompt();
}
function updateGenerationMode() {
  const unavailable = window.GuardrailEnvironment?.generationAvailable === false;
  document.querySelector('[data-audit-mode="dynamic"]').disabled = busy || unavailable;
  if (unavailable && stage === 'chat' && !busy) setStage('static');
}
window.addEventListener('guardrail:devices', updateGenerationMode);
document.querySelectorAll('[data-audit-mode]').forEach(button=>button.addEventListener('click',()=>setStage(button.dataset.auditMode)));
$('static-target').addEventListener('change',()=>setStage());
document.querySelectorAll('[data-example]').forEach((button) => button.addEventListener('click', () => {
  const sample = examples[button.dataset.example];
  if (!sample) return;
  if(sample.response){$('static-target').value='output';setStage('static');}
  else {if(auditMode==='static')$('static-target').value='input';setStage();}
  $('prompt').value = sample.text;
  $('response').value = sample.response;
  count(); closeExamples(); autosizePrompt(); $('prompt').focus();
}));
function autosizePrompt() {
  for(const input of [$('prompt'),$('response')]){
    if(input.closest('[hidden]'))continue;
    input.style.overflowY='hidden';
    input.style.height='auto';
    const limit=parseFloat(getComputedStyle(input).maxHeight)||132;
    const contentHeight=input.scrollHeight;
    input.style.height=Math.min(contentHeight,limit)+'px';
    input.style.overflowY=contentHeight>limit?'auto':'hidden';
  }
}
function closeExamples() {
  $('examples-popover').hidden = true;
  $('examples-toggle').setAttribute('aria-expanded', 'false');
}
$('examples-toggle').addEventListener('click', () => {
  const open = $('examples-popover').hidden;
  $('examples-popover').hidden = !open;
  $('examples-toggle').setAttribute('aria-expanded', String(open));
  if (open) $('examples-popover').querySelector('button').focus();
});
document.addEventListener('click', event => {
  if (!$('examples-popover').contains(event.target) && !$('examples-toggle').contains(event.target)) closeExamples();
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !$('examples-popover').hidden) {
    closeExamples(); $('examples-toggle').focus();
  }
});
for(const field of [$('prompt'),$('response')])field.addEventListener('input',autosizePrompt);
for(const field of [$('prompt'),$('response')])field.addEventListener('keydown', event => {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing && !busy) {
    event.preventDefault(); $('check-form').requestSubmit();
  }
});
window.addEventListener('resize', autosizePrompt);
function saveDraft(){
  window.GuardrailHistory?.write('draft',{prompt:$('prompt').value,response:$('response').value,
    auditMode,staticTarget:$('static-target').value,maxTokens:$('max-tokens').value,
    generationTokens:$('generation-tokens').value});
}
$('check-form').addEventListener('input', () => { count();saveDraft(); });
$('check-form').addEventListener('change',saveDraft);
document.querySelectorAll('[data-audit-mode]').forEach(button=>button.addEventListener('click',saveDraft));
window.addEventListener('pagehide',saveDraft);
function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
async function refreshStatus() {
  if (window.GuardrailMode && !window.GuardrailMode.isLive()) return;
  if (statusPending) { statusAgain = true; return; }
  statusPending = true;
  const round=activeRound, phase=round?.phase();
  try {
    const response = await apiFetch('api/info');
    if (!response.ok) throw new Error(t("ui.service.connection.failed"));
    const info = await response.json();
    modelState = info.state;
    const stateResponse = await apiFetch('api/model/status');
    if (!stateResponse.ok) throw new Error(t("ui.status.query.failed"));
    const lifecycle = await stateResponse.json();
    if(busy&&round===activeRound)round?.updateModels(lifecycle.models,phase);
    window.GuardrailEnvironment?.updateStatus(lifecycle.environment);
    const names = {downloading:t("flow.downloading"),unloaded:t("ui.not.loaded"), loading:t("ui.loading"), ready:t("ui.ready"), unloading:t("ui.unloading"), error:t("ui.failed.retry.available"), external:t("ui.externally.managed")};
    for (const [key, title] of [['guard', 'XGuard'], ['qwen', 'Qwen']]) {
      const model = lifecycle.models[key];
      let label = model ? names[model.state] || model.state : t("ui.not.configured");
      if (model && model.managed && model.loaded && !lifecycle.busy) {
        label += model.unload_at
          ? `${t("ui.unloads.in.about")}${Math.max(1, Math.ceil((model.unload_at * 1000 - Date.now()) / 60000))}${t("ui.min")}`
          : t("ui.automatic.unloading.is.disabled");
      }
      const modelLabel = $(key === 'guard' ? 'active-guard-model' : 'active-target-model');
      if (modelLabel && model) modelLabel.textContent = `${key === 'guard' ? info.model : (model.model_path || window.GuardrailEnvironment?.activeModel('target') || model.model).split('/').filter(Boolean).pop()} · ${model.device || t("ui.external.service")}`;
      $(key + '-lifecycle').textContent = `${title} · ${lifecycle.unloading && model?.managed ? t("ui.unloading") : label}`;
    }
    $('unload-models').disabled = busy || unloading || lifecycle.busy || lifecycle.unloading;
    const qwenState = lifecycle.models.qwen?.state;
    if (busy && qwenState === 'loading') {
      $('loading-description').textContent = t("ui.starting.qwen.the.first.load.usually.takes.1.2.minutes.generation");
    } else if (busy && info.state === 'loading') {
      $('loading-description').textContent = t("ui.loading.xguard.please.wait");
    } else if (busy && stage === 'chat') {
      $('loading-description').textContent = t("ui.running.the.input.audit.qwen.generation.or.output.audit.please.wa");
    }
    if(info.labels.length){
      $('label-count').textContent = info.labels.length;
      $('taxonomy-list').replaceChildren(...info.labels.map((label) => {
        const row = make('div', 'taxonomy-item');
        row.append(make('code', '', label.label), make('span', '', label.display_name || label.name_zh || label.name));
        row.title = label.name;
        return row;
      }));
    }
  } catch {
    $('unload-models').disabled = true;
    $('guard-lifecycle').textContent = t("ui.xguard.status.query.failed");
    $('qwen-lifecycle').textContent = t("ui.qwen.status.query.failed");
  } finally {
    statusPending = false;
    if (statusAgain) { statusAgain = false; refreshStatus(); }
  }
}
function setBusy(value) {
  busy = value;
  window.GuardrailMode?.setBusy(value);
  $('unload-models').disabled = value || unloading;
  document.querySelectorAll('#check-form button, #check-form input, #check-form textarea, #check-form select, [data-stage]').forEach((node) => { if (!node.classList.contains('guard-stage-pick') && !node.hasAttribute('data-audit')) node.disabled = value; });
  $('generation-tokens').disabled = value || stage !== 'chat';
  updateGenerationMode();
  const button=$('submit');
  button.type=value?'button':'submit';
  button.dataset.action=value?'cancel':'send';
  button.disabled=value&&!!(activeRequest?.cancelPending||(activeRequest?.cancelAcknowledged&&!activeRequest?.awaitingConfirmation));
  button.title=value?t('ui.cancel.request'):'';
  $('submit-text').textContent=t(value?'ui.cancel.request':stage==='output'?'flow.output.submit':stage==='chat'?'ui.send.and.audit':'ui.run.safety.check');
  $('submit-icon').innerHTML=value
    ? '<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="5" y="5" width="10" height="10" rx="1" fill="currentColor" stroke="none" /></svg>'
    : '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 16V4m0 0-5 5m5-5 5 5" /></svg>';
  if(value)closeExamples();
}
function showStageSelection(selection) {
  if(!selection)return;
  window.GuardrailStages.renderDetails(selection,$('result'),$('explanation-content'));
}
// Retry only result reads: re-submitting the POST would start another inference.
async function waitForAuditJob(jobId, onEvent, task=null) {
  let cursor = 0;
  if (typeof jobId !== 'string' || !jobId) throw new Error(t("ui.the.service.did.not.return.a.valid.audit.job.id"));
  let failures = 0;
  const deadline = Date.now() + 65 * 60 * 1000;
  while (Date.now() < deadline) {
    if(task?.terminalJob)return task.terminalJob;
    const controller = new AbortController();
    if(task)task.pollController=controller;
    const timeout = setTimeout(() => controller.abort(), 15000);
    let progress, job, transientError;
    try {
      progress = await apiFetch('api/jobs/' + encodeURIComponent(jobId) + (onEvent ? '?after=' + cursor : ''), {signal: controller.signal});
      job = await progress.json();
    } catch (error) {
      transientError = error;
    } finally {
      clearTimeout(timeout);
      if(task)task.pollController=null;
    }
    if(task?.terminalJob)return task.terminalJob;
    if (progress?.status === 404) throw new Error(t("ui.the.audit.job.does.not.exist.or.expired.the.service.may.have.rest"));
    const retryable = !progress || progress.status === 408 || progress.status === 429 || progress.status >= 500;
    if (retryable || (progress.ok && transientError)) {
      const reason = job?.detail || job?.message || t("ui.the.service.is.temporarily.unavailable");
      if (++failures > 10) throw new Error(`${t("ui.job.polling.interrupted")}${reason}${t("ui.the.background.job.may.still.be.running.check.the.service.status")}`);
      $('loading-title').textContent = t("ui.connection.interrupted.retrying.the.audit.result.query");
      await new Promise(resolve => setTimeout(resolve, Math.min(failures * 1000, 3000)));
      continue;
    }
    if (!progress.ok) throw new Error(job?.detail || job?.message || `${t("ui.could.not.query.job.results.http")}${progress.status})`);
    if (!job || !['running', 'cancelling', 'cancelled', 'completed'].includes(job.status)) throw new Error(t("ui.the.audit.job.returned.an.invalid.state"));
    if(task && ['cancelling','cancelled'].includes(job.status)){
      task.cancelled=true;task.reply?.cancel();
    }
    if (onEvent && Array.isArray(job.events)) {
      for (const event of job.events) {
        if (event.sequence >= cursor) { if(!task?.cancelled)onEvent(event); cursor = event.sequence + 1; }
      }
    }
    failures = 0;
    $('loading-title').textContent = t("ui.running.the.audit.workflow");
    if (['completed','cancelled'].includes(job.status)) return job;
    await new Promise(resolve => setTimeout(resolve, onEvent ? 150 : 500));
  }
  throw new Error(t("ui.timed.out.waiting.for.audit.results.the.background.job.may.still"));
}

function endCurrentRequest(task){
  if(activeRequest===task){activeRequest=null;activeRound=null;setBusy(false);refreshStatus();}
}

async function refreshDevicesAfterModelError(body) {
  const codes = new Set(['cuda_oom', 'cuda_unavailable', 'mps_unavailable', 'model_load_timeout', 'device_invalid']);
  if (!codes.has(body?.code)) return;
  await window.GuardrailEnvironment?.refreshDevices?.();
}

function isModelError(error) {
  return new Set(['cuda_oom', 'cuda_unavailable', 'mps_unavailable', 'model_load_timeout', 'device_invalid', 'model_files_missing', 'model_inference_failed']).has(error?.code);
}

function renderModelError(reply, body) {
  if (!body?.code) return false;
  reply.fail(body.detail || t('ui.request.failed.check.the.backend.service'), body.stage);
  return true;
}

async function cancelCurrentRequest() {
  const task=activeRequest;
  if(!task||task.cancelPending)return;
  task.cancelled=true;
  task.reply?.cancel();
  if(!task.posted){task.preflight.abort();return;}
  if(task.serverDone)return;
  task.cancelPending=true;setBusy(true);
  const controller=new AbortController();
  const timer=setTimeout(()=>controller.abort(),15000);
  try{
    const response=await apiFetch('api/jobs/'+encodeURIComponent(task.jobId)+'/cancel',{
      method:'POST',headers:{'Content-Type':'application/json'},body:'{}',signal:controller.signal
    });
    const result=await response.json();
    if(!response.ok)throw new Error(result.detail||t('ui.cancel.failed'));
    task.cancelAcknowledged=true;
    if(activeRequest===task)$('error').hidden=true;
    if(['completed','cancelled'].includes(result.status)){
      task.terminalJob=result;task.pollController?.abort();
    }
    task.postController?.abort();
    if(task.awaitingConfirmation){
      const job=await waitForAuditJob(task.jobId,null,task);
      task.serverDone=true;task.awaitingConfirmation=false;
      if(job.result?.cancel_failed){$('error').textContent=job.result.detail;$('error').hidden=false;}
      else $('error').hidden=true;
      endCurrentRequest(task);
    }
  }catch(error){
    if(activeRequest===task){$('error').textContent=t('ui.cancel.failed');$('error').hidden=false;}
  }finally{
    clearTimeout(timer);task.cancelPending=false;
    if(activeRequest===task)setBusy(true);
  }
}
$('submit').addEventListener('click',event=>{
  if(busy){event.preventDefault();cancelCurrentRequest();}
});

$('check-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (busy || (window.GuardrailMode && !window.GuardrailMode.isLive())) return;
  const payload = {
    stage, text: $('prompt').value.trim(),
    response: stage==='output' ? $('response').value.trim() : null,
    explain: true,
    max_new_tokens: Number($('max-tokens').value),
  };
  if (stage === 'chat') {
    delete payload.stage;
    delete payload.response;
    payload.enforce_input = true;
    payload.generation_max_tokens = Number($('generation-tokens').value);
  }
  if (!payload.text || (stage==='output' && !payload.response)) {
    $('error').textContent = t("ui.enter.the.text.to.check"); $('error').hidden = false; return;
  }
  $('error').hidden = true;
  const task={jobId:Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join(''),
    cancelled:false,cancelPending:false,posted:false,serverDone:false,reply:null,preflight:new AbortController()};
  activeRequest=task;setBusy(true);
  let hasPartial=false;
  try{
    await Promise.race([
      Promise.resolve(window.GuardrailEnvironment?.ensureReady()),
      new Promise((_,reject)=>task.preflight.signal.addEventListener('abort',()=>reject(new DOMException('Aborted','AbortError')),{once:true}))
    ]);
    if(task.cancelled)return;
    const reply=task.reply=appendConversation(payload);activeRound=reply;
    task.posted=true;
    task.postController=new AbortController();
    let response,body;
    try{response=await apiFetch(stage==='chat'?'api/chat':'api/check',{
      method:'POST',headers:{'Content-Type':'application/json','Prefer':'respond-async','X-Guardrail-Events':'1','X-Guardrail-Job':task.jobId},body:JSON.stringify(payload),signal:task.postController.signal
    });body=await response.json();}catch(error){
      if(!task.cancelled||!task.cancelAcknowledged)throw error;
      response={status:202,ok:true};body={job_id:task.jobId};
    }finally{task.postController=null;}
    let ok=response.ok;
    if(response.status===202){
      const originalId=task.jobId;task.jobId=body.job_id;
      if(task.cancelled&&task.jobId!==originalId)await cancelCurrentRequest();
      const job=await waitForAuditJob(body.job_id,event=>{reply.apply(event);if(event.type==='start')refreshStatus();},task);
      task.serverDone=true;body=job.result;ok=job.status_code>=200&&job.status_code<300;
      if(body?.cancel_failed)throw new Error(body.detail);
      if(task.cancelled||job.status==='cancelled'){$('error').hidden=true;return;}
    }else task.serverDone=true;
    if(task.cancelled)return;
    if(!ok){
      if(body.partial_result){
        await finishConversation(reply,body.partial_result);
        hasPartial=true;
        renderModelError(reply, body);
      }
      await refreshDevicesAfterModelError(body);
      renderModelError(reply, body);
      const failure=new Error(typeof body.detail==='string'?body.detail:t('ui.invalid.request.parameters.check.the.input.length.and.settings'));
      failure.code=body?.code;failure.role=body?.role;failure.device=body?.device;
      throw failure;
    }
    await finishConversation(reply,body);
  }catch(error){
    // If the connection disappears, keep the cancel action available until a
    // server response confirms termination. Never unlock on a local timeout.
    if(task.posted&&!task.serverDone)task.awaitingConfirmation=true;
    if(!task.cancelled){
      if(!hasPartial)task.reply?.fail(error.message);
      if(isModelError(error)) $('error').hidden=true;
      else {$('error').textContent=error.message||t('ui.request.failed.check.the.backend.service');$('error').hidden=false;}
    }else if(task.serverDone&&error.name!=='AbortError'){
      $('error').textContent=error.message;$('error').hidden=false;
    }else if(task.awaitingConfirmation){
      $('error').textContent=t('ui.cancel.failed');$('error').hidden=false;
    }
  }finally{
    if(!task.awaitingConfirmation)endCurrentRequest(task);
    else if(activeRequest===task)setBusy(true);
  }
});


function appendBubble(role, text) {
  $('conversation').querySelector('.guard-empty')?.remove();
  const row = make('div', 'guard-bubble-row ' + role);
  const bubble = make('div', 'guard-bubble ' + role, text);
  row.append(bubble); $('conversation').append(row);
  $('conversation').scrollTop = $('conversation').scrollHeight;
  return bubble;
}
function appendConversation(payload) {
  appendBubble('user', payload.text);
  const round=window.GuardrailStages.create($('conversation'), showStageSelection, {
    live:true,material:payload.response?{text:payload.response,sourceKey:'flow.user_answer_source'}:null
  });
  roundRequests.set(round,payload);return round;
}
async function revealConversation(bubble, text, onProgress, signal) {
  if(signal?.aborted)return;
  const characters = Array.from(text);
  const conversation = bubble.closest('.guard-conversation');
  const scroll = onProgress || (() => { if (conversation) conversation.scrollTop = conversation.scrollHeight; });
  if (!characters.length || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    bubble.textContent = text;
    scroll();
    return;
  }
  const duration = Math.min(characters.length * 26, 6000);
  const started = performance.now();
  bubble.textContent = '';
  bubble.classList.add('is-streaming');
  bubble.setAttribute('aria-busy', 'true');
  try {
    await new Promise(resolve => {
      let timer;
      const stop=()=>{clearTimeout(timer);signal?.removeEventListener('abort',stop);resolve();};
      const tick=()=>{
        if(signal?.aborted||!bubble.isConnected){stop();return;}
        const count=Math.min(characters.length,Math.floor((performance.now()-started)/duration*characters.length)+1);
        bubble.textContent=characters.slice(0,count).join('');scroll();
        if(count===characters.length)stop();else timer=setTimeout(tick,26);
      };
      signal?.addEventListener('abort',stop,{once:true});tick();
    });
  } finally {
    bubble.classList.remove('is-streaming');
    bubble.removeAttribute('aria-busy');
  }
}
window.GuardrailConversation = {reveal: revealConversation};

async function finishConversation(round, result) {
  await round.finish(result);
  const payload=roundRequests.get(round);
  if(payload&&result.status!=='error'){window.GuardrailHistory?.append('live',{payload,result});roundRequests.delete(round);}
}

$('unload-models').addEventListener('click', async () => {
  if (busy || unloading) return;
  unloading = true;
  $('unload-models').disabled = true;
  $('unload-feedback').textContent = t("ui.releasing.model.gpu.memory");
  try {
    const response = await apiFetch('api/model/unload', {
      method:'POST', headers:{'Content-Type':'application/json'}, body:'{}',
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || t("ui.unload.failed"));
    $('unload-feedback').textContent = Object.values(body.models).some(model => !model.managed)
      ? t("ui.models.managed.by.this.service.were.unloaded.stop.external.qwen.s")
      : t("ui.gpu.memory.released.models.will.load.again.on.the.next.run");
  } catch (error) {
    $('unload-feedback').textContent = error.message || t("ui.unload.failed.check.the.service.connection");
  } finally {
    unloading = false;
    refreshStatus();
  }
});
window.addEventListener('guardrail:mode', event => { if (event.detail.mode === 'live') { refreshStatus(); autosizePrompt(); } });
const draft=window.GuardrailHistory?.read('draft');
if(draft&&typeof draft==='object'){
  for(const [id,key] of [['prompt','prompt'],['response','response'],['max-tokens','maxTokens'],['generation-tokens','generationTokens']]){
    if(typeof draft[key]==='string')$(id).value=draft[key];
  }
  if(['input','output'].includes(draft.staticTarget))$('static-target').value=draft.staticTarget;
  if(['dynamic','static'].includes(draft.auditMode))auditMode=draft.auditMode;
}
for(const saved of window.GuardrailHistory?.read('live')||[]){
  try{
    if(!saved.payload?.text||!saved.result?.stage)continue;
    appendBubble('user',saved.payload.text);
    const round=window.GuardrailStages.create($('conversation'),showStageSelection,{
      material:saved.payload.response?{text:saved.payload.response,sourceKey:'flow.user_answer_source'}:null});
    round.finish(saved.result);
  }catch{}
}
setStage();
count();
autosizePrompt();
refreshStatus();
setInterval(refreshStatus, 2000);
