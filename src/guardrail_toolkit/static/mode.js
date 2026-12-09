/* Replay and real inference keep separate, persistent panel trees. */
'use strict';
(() => {
  let current = 'replay', locked = false, updateStarted = false, replayAvailable = true;
  const bottomGap=14;
  let pendingFrame=null;
  function syncConversationSize() {
    const form=document.querySelector('#'+current+'-workbench .guard-form');
    if(!form?.getClientRects().length||!window.innerWidth||!window.innerHeight)return;
    const side=form.querySelector('.guard-side-panel'),chat=form.querySelector('.guard-chat-panel');
    const singleColumn=getComputedStyle(form).gridTemplateColumns.split(' ').length<2;
    if(singleColumn){
      for(const panel of [side,chat]){panel.style.minHeight='';panel.style.height='';}
      return;
    }
    const composer=chat.querySelector('.guard-composer'),title=chat.querySelector('.guard-panel-title');
    const error=chat.querySelector('.error:not([hidden])');
    // As in hallucination, use the current page position, independently of
    // scrolling; explicitly bound the controls instead of letting them grow.
    const top=form.getBoundingClientRect().top+window.scrollY;
    const available=window.innerHeight-top-bottomGap;
    const minimum=(composer?.getBoundingClientRect().height||0)
      +(title?.getBoundingClientRect().height||0)+(error?.getBoundingClientRect().height||0)+130;
    const height=Math.max(80,Math.ceil(minimum),Math.round(available));
    for(const panel of [side,chat]){panel.style.minHeight=height+'px';panel.style.height=height+'px';}
  }
  function scheduleSize(){
    if(pendingFrame!==null)return;
    pendingFrame=requestAnimationFrame(()=>{pendingFrame=null;syncConversationSize();});
  }
  const observer=window.ResizeObserver?new ResizeObserver(scheduleSize):null;
  function observeLayout(){
    document.querySelectorAll('.guard-composer, #env-card, .guard-side-panel').forEach(node=>observer?.observe(node));
    scheduleSize();
  }
  window.addEventListener('resize',scheduleSize);
  document.addEventListener('toggle',event=>{
    if(event.target.closest?.('.guard-side-panel'))scheduleSize();
  },true);
  document.addEventListener('click',event=>{
    if(event.target.closest?.('#env-card .ec-head'))scheduleSize();
  });
  window.GuardrailMode = {
    isLive: () => current === 'live',
    select: next => select(next),
    setBusy: value => {
      locked = value;
      const reset=document.getElementById("standalone-reset");if(reset)reset.disabled=value;
      document.querySelectorAll('[data-run-mode]').forEach(button => button.disabled = value || (button.dataset.runMode === 'replay' && !replayAvailable));
    },
  };
  function select(next) {
    if (locked || !['replay','live'].includes(next) || (next === 'replay' && !replayAvailable)) return;
    current = next;
    window.GuardrailHistory?.write('mode',next);
    if (next === 'live' && !updateStarted) {
      updateStarted = true;
      const script = document.createElement('script');
      script.src = 'static/update.js';
      document.head.append(script);
    }
    document.querySelector('#guide .guard-section-no').textContent = next === 'replay' ? '06' : '07';
    document.getElementById('live-workbench').hidden = next !== 'live';
    document.getElementById('replay-workbench').hidden = next !== 'replay';
    document.querySelectorAll('[data-run-mode]').forEach(button => {
      button.classList.toggle('active', button.dataset.runMode === next);
      button.setAttribute('aria-pressed', String(button.dataset.runMode === next));
    });
    syncConversationSize();observeLayout();
    window.dispatchEvent(new CustomEvent('guardrail:mode', {detail:{mode:next}}));
  }
  document.querySelectorAll('[data-run-mode]').forEach(button => button.addEventListener('click',()=>select(button.dataset.runMode)));
  select(window.GuardrailHistory?.read('mode')==='live'?'live':'replay');
  window.addEventListener('load',observeLayout);
  document.fonts.ready.then(scheduleSize);
  window.GuardrailContent.then(content => {
    requestAnimationFrame(observeLayout);
    replayAvailable = !!content.presets;
    const button = document.querySelector('[data-run-mode="replay"]');
    button.disabled = !replayAvailable;
    if (!replayAvailable) {
      button.title = t("ui.no.replay.is.available.in.this.language.use.the.live.model");
      select('live');
    }
  });
})();
