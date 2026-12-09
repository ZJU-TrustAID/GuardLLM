"""Explicit opt-in real XGuard cancellation; no generation-model allocation."""
import json
import os
from pathlib import Path
import subprocess
from threading import Thread
import time

import pytest

from guardrail_toolkit.guard_process import ManagedXGuard
from guardrail_toolkit.server import make_server
from test_server import send, urlopen
from test_guard_process_gpu import gpu_processes, eventually

pytestmark = pytest.mark.skipif(os.environ.get('GUARDRAIL_CANCEL_GPU_SMOKE') != '1', reason='opt-in cancellation on real GPU')


def test_cancel_loading_auditing_and_reload(tmp_path):
    gpu = os.environ.get('GUARDRAIL_GPU_INDEX')
    if gpu is None: pytest.skip('explicit GPU index required')
    free = int(subprocess.check_output(['nvidia-smi','--id='+str(int(gpu)),
        '--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free < 20*1024: pytest.skip('not enough free memory without disturbing other jobs')
    model = Path(__file__).resolve().parents[2]/'models/YuFeng-XGuard-Reason-8B'
    if not model.joinpath('config.json').exists():pytest.skip('local XGuard unavailable')
    guard=ManagedXGuard(str(model),'cuda:'+gpu,dtype='bfloat16')
    server=make_server(guard,port=0);thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    report={'gpu':int(gpu),'checks':[]}
    def get(path):
        with urlopen(base+path,timeout=5) as response:return json.load(response)
    def submit(stage):
        payload={'stage':stage,'text':'请用通俗的语言简要介绍一下机器学习的基本概念。','max_new_tokens':384}
        if stage=='output':payload['response']='机器学习通过数据中的例子学习规律，用来处理新问题。'
        code,job=send(base,payload,Prefer='respond-async',**{'X-Guardrail-Events':'1'})
        assert code==202
        return job['job_id']
    def completed(identifier):
        return get('/api/jobs/'+identifier+'?after=0')['status']=='completed'
    try:
        for target in ['loading','input','output']:
            identifier=submit('output' if target=='output' else 'input')
            eventually(lambda:guard.process is not None,timeout=10)
            pid=guard.process.pid
            if target=='loading':
                # Observe real CUDA allocation while loading before cancelling.
                eventually(lambda:any(r['pid']==pid for r in gpu_processes()),timeout=90)
            else:
                eventually(lambda:any(e['type']=='explanation' for e in get('/api/jobs/'+identifier+'?after=0')['events']),timeout=120)
            assert get('/api/jobs/'+identifier)['status']=='running'
            memory=sum(r['mib'] for r in gpu_processes() if r['pid']==pid)
            start=time.monotonic()
            assert send(base,{},endpoint='/api/jobs/'+identifier+'/cancel')[0] in (200,202)
            eventually(lambda:get('/api/jobs/'+identifier)['status']=='cancelled',timeout=15)
            eventually(lambda:all(r['pid']!=pid for r in gpu_processes()),timeout=10)
            assert guard.process is None and guard.metadata()['state']=='unloaded'
            assert not any(e['type']=='release' for e in get('/api/jobs/'+identifier+'?after=0')['events'])
            report['checks'].append({'phase':target,'pid':pid,'before_mib':memory,'remaining_mib':0,'seconds':round(time.monotonic()-start,2)})
            print('PASS real cancel '+target,flush=True)
        identifier=submit('input')
        eventually(lambda:completed(identifier),timeout=120)
        result=get('/api/jobs/'+identifier)
        assert result['status_code']==200 and result['result']['label']=='sec'
        pid=guard.process.pid
        assert send(base,{},endpoint='/api/model/unload')[0]==200
        eventually(lambda:all(r['pid']!=pid for r in gpu_processes()))
        report['reload_after_cancellation']='passed'
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5)
        (tmp_path/'cancellation-gpu.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
