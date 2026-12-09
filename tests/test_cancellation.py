"""Cancel owned work, not just polling; all processes here are GPU-free stand-ins."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from threading import Event, Thread
import time
import uuid

import pytest

from guardrail_toolkit.cancellation import Cancellation, Cancelled, scope, current, check
from guardrail_toolkit.jobs import BackgroundJobs
from guardrail_toolkit.generation import LocalQwen, ManagedQwen
from guardrail_toolkit.server import make_server
from guardrail_toolkit.snapshot_worker import resolve_in_worker
from guardrail_toolkit.model_paths import ModelLoadProgress
from guardrail_toolkit.vllm_process import VllmProcess
from test_guard_process import worker, alive, eventually
from test_server import send, urlopen, FakeGuard
from test_launcher import FAKE_SERVICE


def test_https_handler_matches_the_python_connection_api(monkeypatch):
    import inspect
    import http.client
    from urllib.request import Request
    from guardrail_toolkit.cancellation import CancellableHTTPSHandler
    handler=CancellableHTTPSHandler()
    def open_connection(cls, request, **options):
        assert set(options)<=set(inspect.signature(http.client.HTTPSConnection).parameters)
        return 'response'
    monkeypatch.setattr(handler,'do_open',open_connection)
    assert handler.https_open(Request('https://localhost/'))=='response'


def finished(jobs, job_id):
    eventually(lambda: jobs.get(job_id)['status'] in {'completed', 'cancelled'})
    return jobs.get(job_id, 0)


def test_cancel_before_submit_is_idempotent_and_does_not_run_action():
    jobs = BackgroundJobs()
    identifier = uuid.uuid4().hex
    called = []
    assert jobs.cancel(identifier)['status'] == 'cancelled'
    assert jobs.submit(lambda: called.append(1), job_id=identifier)['status'] == 'cancelled'
    assert jobs.cancel(identifier)['status'] == 'cancelled'
    assert not called
    with pytest.raises(ValueError): jobs.cancel('invalid')


def test_cancel_retains_exclusivity_until_cleanup_and_ignores_late_results():
    jobs = BackgroundJobs()
    entered, release = Event(), Event()
    def action(emit):
        entered.set()
        emit({'type': 'start', 'stage': 'input_audit'})
        assert release.wait(5)
        return 200, {'secret': 'late result'}
    job = jobs.submit(action, with_events=True)
    assert entered.wait(5)
    try:
        assert jobs.cancel(job['job_id'])['status'] == 'cancelling'
        assert jobs.cancel(job['job_id'])['status'] == 'cancelling'
        with pytest.raises(BlockingIOError): jobs.submit(lambda: (200, {}))
        # Tombstones cannot evict the in-flight job or its cancellation token.
        for _ in range(30): jobs.cancel(uuid.uuid4().hex)
        assert jobs.get(job['job_id'])['status'] == 'cancelling'
    finally:
        release.set()
    result = finished(jobs, job['job_id'])
    assert result['status'] == 'cancelled' and result['result'] == {}
    next_job = jobs.submit(lambda: (200, {'ok': True}))
    assert finished(jobs, next_job['job_id'])['result'] == {'ok': True}
    assert jobs.cancel(job['job_id'])['status'] == 'cancelled'


def test_late_cancel_does_not_touch_another_running_job():
    jobs = BackgroundJobs()
    first = jobs.submit(lambda: (200, {'ok': True}))
    assert finished(jobs, first['job_id'])['status'] == 'completed'
    entered, done = Event(), Event()
    def run():
        entered.set()
        assert done.wait(5)
        check()
        return 200, {'next': True}
    second = jobs.submit(run)
    assert entered.wait(5)
    jobs.cancel(first['job_id'])
    assert jobs.get(second['job_id'])['status'] == 'running'
    done.set()
    assert finished(jobs, second['job_id'])['result'] == {'next': True}


@pytest.mark.parametrize('stage', ['input', 'output'])
def test_cancel_http_audit_kills_worker_and_allows_reload(worker, stage):
    guard, root, _ = worker
    server = make_server(guard, port=0)
    thread = Thread(target=server.serve_forever, daemon=True); thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        identifier = uuid.uuid4().hex
        payload = {'text': 'hang', 'stage': stage, **({'response': 'provided'} if stage == 'output' else {})}
        code, job = send(base, payload, Prefer='respond-async', **{'X-Guardrail-Events': '1', 'X-Guardrail-Job': identifier})
        assert code == 202 and job['job_id'] == identifier
        eventually(lambda: root.joinpath('child.pid').exists())
        pid = guard.process.pid
        assert send(base, {}, endpoint='/api/jobs/'+identifier+'/cancel', Origin='http://other.example')[0] == 403
        assert guard.process.poll() is None
        code, _ = send(base, {}, endpoint='/api/jobs/'+identifier+'/cancel')
        assert code in (200, 202)
        def status():
            with urlopen(base+'/api/jobs/'+identifier+'?after=0') as response: return json.load(response)
        eventually(lambda: status()['status'] == 'cancelled')
        assert not alive(pid) and guard.metadata()['state'] == 'unloaded'
        assert not any(e['type'] in {'complete','release','error'} for e in status()['events'])
        eventually(lambda: not alive(int(root.joinpath('child.pid').read_text())))
        root.joinpath('child.pid').unlink()
        assert send(base, {'text': 'hello'})[0] == 200
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=3)


def test_cancel_between_generation_and_output_audit_never_releases():
    entered, release=Event(),Event()
    class Generator:
        managed=False
        def metadata(self):return {'state':'external'}
        def generate(self,*args,**kwargs):
            entered.set();assert release.wait(5)
            return {'response':'UNREVIEWED_SECRET','truncated':False}
    guard=FakeGuard();server=make_server(guard,port=0,generator=Generator())
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        code,job=send(base,{'text':'hello'},endpoint='/api/chat',Prefer='respond-async',**{'X-Guardrail-Events':'1'})
        assert code==202 and entered.wait(5)
        assert send(base,{},endpoint='/api/jobs/'+job['job_id']+'/cancel')[0]==202
        release.set()
        def result():
            with urlopen(base+'/api/jobs/'+job['job_id']+'?after=0') as r:return json.load(r)
        eventually(lambda:result()['status']=='cancelled')
        assert [call[0] for call in guard.calls]==['input']
        assert 'UNREVIEWED_SECRET' not in json.dumps(result())
    finally:
        release.set();server.shutdown();server.server_close();thread.join(timeout=3)


def test_cleanup_failure_is_not_reported_as_successful_cancel():
    jobs=BackgroundJobs();entered=Event()
    def action():
        token=current();entered.set();assert token.event.wait(5)
        token.cleanup_error=True;token.check()
    job=jobs.submit(action);assert entered.wait(5);jobs.cancel(job['job_id'])
    result=finished(jobs,job['job_id'])
    assert result['status']=='completed' and result['status_code']==503
    assert result['result']['cancel_failed'] is True


@pytest.mark.parametrize('headers_first', [False, True])
@pytest.mark.parametrize('managed', [False, True])
def test_cancel_blocked_generation_connection(headers_first, managed):
    started, release = Event(), Event()
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            if headers_first:
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                self.wfile.write(b'data: {"choices": [{"delta": {"content": "hidden"}}]}\n\n');self.wfile.flush()
            started.set();release.wait(5)
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    process = None
    if managed:
        process=VllmProcess('test',0,.1,command=[sys.executable,'-c','import time; time.sleep(30)'])
        process.process=subprocess.Popen(process.command,start_new_session=True)
        client=ManagedQwen(process,base_url=f'http://127.0.0.1:{server.server_port}/v1')
        client.state='ready'
    else:
        client=LocalQwen(base_url=f'http://127.0.0.1:{server.server_port}/v1')
    token=Cancellation()
    def run():
        with scope(token):return client.generate('hello',on_progress=lambda count: None)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(run)
            assert started.wait(3)
            token.cancel()
            with pytest.raises((Cancelled, RuntimeError, OSError)):
                future.result(timeout=3)
            if managed:assert process.process is None and client.state=='unloaded'
        assert server.socket.fileno()>=0  # External HTTP service is not terminated.
    finally:
        release.set();server.shutdown();server.server_close();thread.join(timeout=3)
        if process:process.__exit__()


def test_cancel_vllm_loading_and_retry(tmp_path):
    script=tmp_path/'service.py';script.write_text(FAKE_SERVICE)
    (tmp_path/'qwen.unready').touch()
    with socket.create_server(('127.0.0.1',0)) as sock: port=sock.getsockname()[1]
    process=VllmProcess('test',port,.1,command=[sys.executable,str(script),'qwen','--host','127.0.0.1','--port',str(port)],cwd=tmp_path,timeout=30,reuse_existing=False)
    token=Cancellation()
    def run():
        with scope(token):process.__enter__()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(run)
            eventually(lambda: tmp_path.joinpath('qwen.worker').exists())
            pid=process.process.pid;child=int(tmp_path.joinpath('qwen.worker').read_text())
            token.cancel()
            with pytest.raises(Cancelled):future.result(timeout=3)
            assert process.process is None and not alive(pid)
            eventually(lambda: not alive(child))
        tmp_path.joinpath('qwen.unready').unlink()
        process.__enter__();assert process.process.poll() is None
    finally:process.__exit__()


def test_cancel_download_stops_actual_download_process(tmp_path, monkeypatch):
    # A stand-in Hugging Face module blocks before any bytes arrive. It runs
    # inside the real snapshot worker, never downloads or touches a GPU.
    script=tmp_path/'huggingface_hub.py'
    marker=tmp_path/'download.pid'
    script.write_text(f'''import os,time
from pathlib import Path
def snapshot_download(**kwargs):
    Path({str(marker)!r}).write_text(str(os.getpid()))
    while True: time.sleep(.02)
''')
    monkeypatch.setenv('PYTHONPATH',str(tmp_path)+os.pathsep+os.environ.get('PYTHONPATH',''))
    # Missing repositories resolve under a test-only writable model root via
    # the local package's root override, without touching actual model caches.
    from guardrail_toolkit import model_paths
    # resolution chooses the integrated root; a temporary unique repo name
    # leaves only an empty/incomplete cache directory, which is removed below.
    repo='CancelTest/'+uuid.uuid4().hex
    directory=model_paths.local_model_directory(repo)
    token=Cancellation();progress=ModelLoadProgress()
    def run():
        with scope(token):return resolve_in_worker(repo,progress)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(run)
            eventually(lambda: marker.exists())
            pid=int(marker.read_text());token.cancel()
            with pytest.raises(Cancelled):future.result(timeout=3)
            eventually(lambda: not alive(pid))
        assert progress.value['stage']=='download'
    finally:
        if directory.exists():
            import shutil
            shutil.rmtree(directory)
        if directory.parent.exists() and not any(directory.parent.iterdir()):directory.parent.rmdir()
