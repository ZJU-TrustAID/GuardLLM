"""Real subprocess/IPC/lifecycle checks without torch, CUDA, or downloads."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from guardllm.guard_process import ManagedXGuard
from guardllm.lang import request_context
from guardllm.lifecycle import ModelLifecycle
from test_lifecycle import Model, Clock, Timer


FAKE_WORKER = '''
import json, os, signal, socket, subprocess, sys, time
from pathlib import Path
from guardllm.guard_worker import serve
from guardllm.model import XGuard, GuardrailResult
from guardllm.lang import current_lang

class Fake(XGuard):
    def metadata(self):
        return {**super().metadata(), 'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                'worker_device': self.device}
    def _check(self, stage, text, response, explain, max_new_tokens, policy, on_explanation=None):
        self.state='loading'
        self.load_progress('download', received=1, total=2)
        self.load_progress('loading', path=self.model_path)
        if not (Path(self.model_path)/'child.pid').exists():
            child=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])
            (Path(self.model_path)/'child.pid').write_text(str(child.pid))
        print('Diagnostic stdout is not IPC', flush=True)
        if text=='crash': os._exit(17)
        if text=='fail': raise RuntimeError('simulated OOM')
        if text=='invalid': raise ValueError('too many tokens')
        if text in ('hang', 'wait'):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            while not (Path(self.model_path)/'continue').exists(): time.sleep(.01)
        self.state='ready'
        self._model=object()
        self.load_progress('ready', path=self.model_path)
        parts=['审计😀 ', current_lang()]
        if on_explanation:
            for part in parts: on_explanation(part)
        label='dw' if text=='unsafe' or response=='unsafe' else 'sec'
        return GuardrailResult(stage=stage, verdict='safe' if label=='sec' else 'unsafe',
            label=label,risk_name='Safe' if label=='sec' else 'Weapons',risk_name_zh='安全',
            explanation=''.join(parts),explanation_complete=True,raw_output=label,
            scores=[],score_type='test',label_probability_mass=1,decision_basis='test',
            model=self.model_path,latency_ms=1,input_tokens=2,output_tokens=3,truncated=False)

with socket.socket(fileno=int(sys.argv[1])) as channel:
    serve(channel, factory=Fake)
'''


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def eventually(check, timeout=5):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "condition timed out"
        time.sleep(.02)


@pytest.fixture
def worker(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"id2risk": {"sec": "Safe", "dw": "Weapons"}}))
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    guard = ManagedXGuard(str(tmp_path), "cuda:5", request_timeout=5, stop_timeout=.3)
    guard._command = lambda fd: [sys.executable, str(script), str(fd)]
    yield guard, tmp_path, script
    guard.unload(reason="shutdown")
    if (tmp_path / "child.pid").exists():
        eventually(lambda: not alive(int((tmp_path / "child.pid").read_text())))


def test_mps_device_passes_through_to_guard_worker(worker):
    guard, _, _ = worker
    guard.device = 'mps'
    guard.check_input('hello')
    assert guard._worker_info['visible_devices'] == ''
    assert guard._worker_info['worker_device'] == 'mps'


def test_web_gpu_binding_uses_parent_visible_order(worker, monkeypatch):
    guard, _, _ = worker
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '5,3')
    guard.device = 'cuda:1'
    guard.logical_device = True
    guard.check_input('hello')
    assert guard._worker_info['visible_devices'] == '3'
    assert guard._worker_info['worker_device'] == 'cuda:0'


def test_lazy_reuse_stream_language_gpu_binding_and_full_release(worker, monkeypatch):
    guard, root, _ = worker
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert guard.metadata()["state"] == "unloaded" and guard.process is None
    with pytest.raises(ValueError):
        guard.check_output("hello", "")
    assert guard.process is None
    chunks = []
    with request_context("en"):
        first = guard.check_input("hello", on_explanation=chunks.append)
    pid = guard.process.pid
    child = int((root / "child.pid").read_text())
    assert "".join(chunks) == first.explanation == "审计😀 en"
    assert guard.metadata()["device"] == "cuda:5"
    assert guard._worker_info["visible_devices"] == "5"
    assert guard._worker_info["worker_device"] == "cuda:0"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3"
    with request_context("zh"):
        assert guard.check_output("hello", "unsafe").explanation == "审计😀 zh"
    assert guard.process.pid == pid
    assert guard.metadata()["loaded"]
    guard.unload()
    assert guard.metadata()["state"] == "unloaded" and guard.metadata()["worker_pid"] is None
    assert not alive(pid)
    eventually(lambda: not alive(child))
    root.joinpath("child.pid").unlink()
    assert guard.check_input("hello").label == first.label
    assert guard.process.pid != pid


@pytest.mark.parametrize("failure,error", [("fail", RuntimeError), ("crash", RuntimeError), ("invalid", ValueError), ("hang", TimeoutError)])
def test_failures_cleanup_and_allow_a_fresh_request(worker, failure, error):
    guard, root, _ = worker
    guard.request_timeout = .6
    with pytest.raises(error):
        guard.check_input(failure)
    assert guard.process is None and guard.metadata()["state"] == "error"
    eventually(lambda: not alive(int((root / "child.pid").read_text())))
    root.joinpath("child.pid").unlink()
    assert guard.check_input("hello").verdict == "safe"


def test_callback_failure_cleans_worker(worker):
    guard, _, _ = worker
    def fail(_):
        raise RuntimeError("consumer gone")
    with pytest.raises(RuntimeError, match="consumer gone"):
        guard.check_input("hello", on_explanation=fail)
    assert guard.process is None


def test_release_does_not_signal_an_unrelated_process(worker):
    guard, _, _ = worker
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        guard.check_input("hello")
        guard.unload()
        assert other.poll() is None
    finally:
        other.terminate()
        other.wait(timeout=3)


def test_failed_stop_is_reported_as_error_not_unloaded(worker):
    guard, _, _ = worker
    guard.check_input("hello")
    stop = guard._stop
    def fail():
        raise PermissionError("cannot stop worker")
    guard._stop = fail
    try:
        with pytest.raises(PermissionError):
            guard.unload()
        assert guard.metadata()["state"] == "error"
        assert guard.metadata()["worker_pid"] is not None
    finally:
        guard._stop = stop
        guard.unload()


def test_shutdown_still_stops_guard_if_generator_cleanup_fails(worker):
    guard, _, _ = worker
    guard.check_input("hello")
    qwen = Model()
    def fail():
        raise RuntimeError("generator cleanup failed")
    qwen.on_unload = fail
    lifecycle = ModelLifecycle(guard, qwen)
    with pytest.raises(RuntimeError):
        lifecycle.close()
    assert guard.process is None


def test_busy_rejection_status_and_shutdown_during_inference(worker):
    guard, root, _ = worker
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(guard.check_input, "hang")
        eventually(lambda: (root / "child.pid").exists())
        pid = guard.process.pid
        start = time.monotonic()
        assert guard.metadata()["state"] == "loading"
        assert time.monotonic() - start < .2
        with pytest.raises(BlockingIOError):
            guard.check_input("another")
        with pytest.raises(BlockingIOError):
            guard.unload()
        guard.unload(reason="shutdown")
        with pytest.raises(RuntimeError):
            request.result(timeout=3)
        assert not alive(pid)
        with pytest.raises(RuntimeError):
            guard.check_input("after shutdown")
        assert guard.process is None


def test_lifecycle_shutdown_interrupts_loading(worker):
    guard, root, _ = worker
    lifecycle = ModelLifecycle(guard)
    def audit():
        with lifecycle.request():
            lifecycle.guard.check_input("hang")
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(audit)
        eventually(lambda: root.joinpath("child.pid").exists())
        lifecycle.close()
        with pytest.raises(RuntimeError):
            running.result(timeout=3)
    assert guard.process is None


def test_timer_releases_guard_only_and_switch_retires_old_worker(worker):
    guard, root, script = worker
    clock = Clock()
    qwen = Model()
    lifecycle = ModelLifecycle(guard, qwen, guard_minutes=1, qwen_minutes=2, clock=clock, timer_factory=Timer)
    replacement = ManagedXGuard(str(root), "cuda:4", stop_timeout=.3)
    replacement._command = lambda fd: [sys.executable, str(script), str(fd)]
    try:
        with lifecycle.request():
            lifecycle.guard.check_input("hello")
            lifecycle.generator.generate("hello")
        old_timer = lifecycle._timers["guard"]
        pid = guard.process.pid
        clock.now += 60
        old_timer.fire()
        assert guard.process is None and not alive(pid) and qwen.loaded
        assert qwen.reasons == []
        with lifecycle.request():
            lifecycle.guard.check_input("hello")
        pid = guard.process.pid
        with lifecycle.request():
            lifecycle.replace_models({"guard": replacement})
            assert not alive(pid)
            lifecycle.guard.check_input("hello")
            old_timer.fire()
        assert replacement._worker_info["visible_devices"] == "4"
        assert replacement.metadata()["loaded"]
        assert qwen.loaded and not qwen.reasons
    finally:
        lifecycle.close()
        replacement.unload(reason="shutdown")


@pytest.mark.parametrize("busy", [False, True])
def test_owner_killed_leaves_no_worker_or_descendant(worker, busy):
    _, root, script = worker
    owner_script = root / "owner.py"
    owner_script.write_text('''
import json, sys, time
from pathlib import Path
from guardllm.guard_process import ManagedXGuard
root, script, busy = sys.argv[1:]
g = ManagedXGuard(root, 'cuda:5')
g._command = lambda fd: [sys.executable, script, str(fd)]
g.check_input('hello')
Path(root, 'owner.json').write_text(json.dumps({'worker':g.process.pid}))
if busy=='True': g.check_input('hang')
while True: time.sleep(1)
''')
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    owner = subprocess.Popen([sys.executable, str(owner_script), str(root), str(script), str(busy)], env=env)
    try:
        eventually(lambda: (root / "owner.json").exists())
        pid = json.loads((root / "owner.json").read_text())["worker"]
        child = int((root / "child.pid").read_text())
        owner.kill()
        owner.wait(timeout=3)
        eventually(lambda: not alive(pid) and not alive(child))
    finally:
        if owner.poll() is None:
            owner.kill()
        owner.wait(timeout=3)


def test_web_import_and_metadata_never_import_torch(worker):
    _, root, _ = worker
    script = '''
import sys
from guardllm.server import ManagedXGuard
g=ManagedXGuard(sys.argv[1], 'cuda:5')
assert not g.metadata()['loaded']
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
assert g.process is None
g.unload()
assert 'torch' not in sys.modules
'''
    subprocess.run([sys.executable, "-c", script, str(root)], check=True,
                   env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
