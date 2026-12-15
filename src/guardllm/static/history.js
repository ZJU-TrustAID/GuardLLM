/* Completed rounds and drafts only; refreshing never resubmits a request. */
'use strict';
window.GuardrailHistory = (() => {
  const key='guardrail.workbench.history.v1';
  const reset=new URLSearchParams(location.search).get('reset')==='1';
  let data={};
  try {
    if(reset)localStorage.removeItem(key);
    else {
      const value=JSON.parse(localStorage.getItem(key)||'null');
      if(value?.version===1)data=value;
    }
  } catch {}
  function save(){try{localStorage.setItem(key,JSON.stringify({...data,version:1}));}catch{}}
  return {
    read: name=>data[name]??null,
    write(name,value){data[name]=value;save();},
    append(name,value){data[name]=[...(Array.isArray(data[name])?data[name]:[]),value].slice(-20);save();},
  };
})();
