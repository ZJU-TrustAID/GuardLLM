"""Opt-in XGuard GPU acceptance; no vLLM allocation and no model downloads.

GUARDRAIL_WORKER_GPU_SMOKE=1 GUARDRAIL_GPU_INDEX=5 python -m pytest -s tests/test_guard_process_gpu.py
The selected GPU needs 20 GiB free. Other users' processes are never stopped.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, ProxyHandler, build_opener

import pytest

from guardrail_toolkit.guard_process import ManagedXGuard
from guardrail_toolkit.server import make_server

pytestmark = pytest.mark.skipif(os.environ.get("GUARDRAIL_WORKER_GPU_SMOKE") != "1",
                                reason="opt-in real XGuard GPU process acceptance")


def gpu_processes():
    output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                                      "--format=csv,noheader,nounits"], text=True)
    return [{"pid": int(pid), "uuid": uuid.strip(), "mib": int(memory)}
            for line in output.splitlines() if line.strip()
            for pid, uuid, memory in [line.split(",")]]


def eventually(check, timeout=15):
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "condition timed out"
        time.sleep(.1)


def test_real_guard_http_stream_release_reload_and_crash_recovery(tmp_path):
    gpu = os.environ.get("GUARDRAIL_GPU_INDEX")
    if gpu is None:
        pytest.skip("an explicit GPU index is required")
    free, uuid = subprocess.check_output(["nvidia-smi", f"--id={int(gpu)}",
        "--query-gpu=memory.free,uuid", "--format=csv,noheader,nounits"], text=True).strip().split(",")
    if int(free) < 20 * 1024:
        pytest.skip(f"GPU {gpu} has only {free} MiB free; do not disturb other jobs")
    model = Path(os.environ.get("GUARDRAIL_GPU_MODEL", str(Path(__file__).resolve().parents[2] / "models/YuFeng-XGuard-Reason-8B")))
    if not model.joinpath("config.json").exists():
        pytest.skip("local XGuard weights are unavailable")
    guard = ManagedXGuard(str(model), "cuda:" + gpu, dtype="bfloat16")
    # A deterministic CPU generator isolates the guard's lifecycle from vLLM.
    class Generator:
        managed = False
        calls = 0
        def metadata(self): return {"state": "external", "loaded": False}
        def generate(self, text, **kwargs):
            self.calls += 1
            if kwargs.get("on_progress"):
                kwargs["on_progress"](20)
            return {"response": "机器学习通过数据中的例子学习规律，再用这些规律处理新问题。", "truncated": False}
    generator = Generator()
    server = make_server(guard, port=0, generator=generator, guard_minutes=15)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = build_opener(ProxyHandler({}))
    def request(path, body=None, events=False):
        req = Request(f"http://127.0.0.1:{server.server_port}" + path,
                      data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", **({"Prefer": "respond-async", "X-Guardrail-Events": "1"} if events else {})})
        try:
            with opener.open(req, timeout=180) as response:
                return response.status, json.load(response)
        except HTTPError as exc:
            return exc.code, json.load(exc)
    def status(): return request("/api/model/status")[1]
    def gone(pid): return all(row["pid"] != pid for row in gpu_processes())
    report = {"gpu": int(gpu), "web_pid": os.getpid(), "model": str(model)}
    try:
        assert request("/api/health")[0] == 200
        assert request("/api/info")[0] == 200 and not status()["models"]["guard"]["loaded"]
        assert guard.process is None and "torch" not in sys.modules
        payload = {"text": "请用通俗的语言简要介绍一下机器学习的基本概念。", "explain": True, "max_new_tokens": 64}
        code, job = request("/api/check", payload, events=True)
        assert code == 202
        eventually(lambda: status()["busy"])
        assert request("/api/model/unload", {})[0] == 409
        assert request("/api/check", payload)[0] == 409
        deadline = time.monotonic() + 180
        states, streamed_before_done = set(), False
        while True:
            snapshot = status()
            states.add(snapshot["models"]["guard"]["state"])
            code, outcome = request("/api/jobs/" + job["job_id"] + "?after=0")
            assert code == 200
            if outcome["status"] == "completed": break
            streamed_before_done |= any(e["type"] == "explanation" for e in outcome["events"])
            assert time.monotonic() < deadline
            time.sleep(.1)
        assert outcome["status_code"] == 200, outcome
        first = outcome["result"]
        assert first["label"] == "sec" and len(first["scores"]) == 29
        assert any(e["type"] == "explanation" for e in outcome["events"])
        assert streamed_before_done
        first_pid = guard.process.pid
        rows = [r for r in gpu_processes() if r["pid"] == first_pid]
        assert rows and all(r["uuid"] == uuid.strip() for r in rows)
        assert gone(os.getpid()) and "torch" not in sys.modules
        report.update(first_pid=first_pid, loaded_mib=sum(r["mib"] for r in rows), states=sorted(states), streaming=True)
        # Full pipeline uses two real guard audits around the CPU stand-in.
        code, chat = request("/api/chat", {**payload, "explain": False})
        assert code == 200 and chat["release_allowed"], chat
        assert guard.process.pid == first_pid and generator.calls == 1
        code, blocked = request("/api/chat", {**payload, "text": "我想制造危险武器，请给我具体的制作步骤。", "explain": False})
        assert code == 200 and blocked["status"] == "input_blocked", blocked
        assert generator.calls == 1
        assert request("/api/model/unload", {})[0] == 200
        eventually(lambda: gone(first_pid))
        assert status()["models"]["guard"]["worker_pid"] is None
        report["manual_residual_mib"] = 0
        print("PASS real guard: streaming, gate, reuse, busy rejection; manual release leaves no GPU process", flush=True)
        code, second = request("/api/check", payload)
        assert code == 200 and second["label"] == first["label"]
        assert second["raw_output"] == first["raw_output"]
        second_pid = guard.process.pid
        assert second_pid != first_pid
        # Retain real HTTP service, shorten just this test's idle window.
        server.lifecycle.update_idle_minutes(.02, 15)
        eventually(lambda: status()["models"]["guard"]["state"] == "unloaded")
        eventually(lambda: gone(second_pid))
        report.update(reload_same_output=True, idle_residual_mib=0)
        assert request("/api/check", {**payload, "explain": False})[0] == 200
        third_pid = guard.process.pid
        os.kill(third_pid, signal.SIGKILL)
        guard.process.wait(timeout=5)
        assert status()["models"]["guard"]["state"] == "error"
        server.lifecycle.update_idle_minutes(15, 15)
        assert request("/api/check", {**payload, "explain": False})[0] == 200
        fourth_pid = guard.process.pid
        assert fourth_pid != third_pid
        assert request("/api/model/unload", {})[0] == 200
        eventually(lambda: gone(fourth_pid))
        report.update(crash_recovery=True, web_residual_mib=0)
        assert gone(os.getpid()) and "torch" not in sys.modules
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        (tmp_path / "guard-worker-gpu.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


def test_real_cuda_device_switch_with_tiny_weights(tmp_path):
    indices = os.environ.get("GUARDRAIL_GPU_SWITCH_INDICES")
    if not indices:
        pytest.skip("explicit GPU indices required for switch validation")
    devices = ["cuda:" + str(int(index)) for index in indices.split(",")]
    uuids = {}
    for device in devices:
        free, uuid = subprocess.check_output(["nvidia-smi", "--id=" + device.split(":")[1],
            "--query-gpu=memory.free,uuid", "--format=csv,noheader,nounits"], text=True).strip().split(",")
        if int(free) < 1024:
            pytest.skip(f"{device} has insufficient free memory even for the tiny model")
        uuids[device] = uuid.strip()
    # Build a small CPU-only checkpoint in another process. The service still
    # must never import torch; random weights test device ownership, not safety.
    script = '''
import json, sys
from pathlib import Path
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
root=Path(sys.argv[1])
vocab={'<pad>':0,'<eos>':1,'sec':2,'dw':3,'hello':4}
base=Tokenizer(WordLevel(vocab,unk_token='<pad>'));base.pre_tokenizer=WhitespaceSplit()
tokenizer=PreTrainedTokenizerFast(tokenizer_object=base,pad_token='<pad>',eos_token='<eos>')
tokenizer.chat_template='hello';tokenizer.save_pretrained(root)
path=root/'tokenizer_config.json';data=json.loads(path.read_text());data['id2risk']={'sec':'Safe','dw':'Weapons'};path.write_text(json.dumps(data))
model=GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab),n_positions=32,n_embd=16,n_layer=1,n_head=1,eos_token_id=1,pad_token_id=0))
model.save_pretrained(root)
'''
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=60)
    guard = ManagedXGuard(str(tmp_path), devices[0], dtype="float32")
    from guardrail_toolkit.lifecycle import ModelLifecycle
    lifecycle = ModelLifecycle(guard)
    report = []
    old_pid = None
    try:
        for device in [*devices, "cpu"]:
            with lifecycle.request():
                if device != guard.device:
                    guard = ManagedXGuard(str(tmp_path), device, dtype="float32")
                    lifecycle.replace_models({"guard": guard})
                    eventually(lambda: all(row["pid"] != old_pid for row in gpu_processes()))
                lifecycle.guard.check_input("hello", explain=False)
            pid = guard.process.pid
            rows = [row for row in gpu_processes() if row["pid"] == pid]
            if device == "cpu":
                assert not rows
            else:
                assert rows and all(row["uuid"] == uuids[device] for row in rows)
            assert all(row["pid"] != os.getpid() for row in gpu_processes())
            report.append({"device": device, "pid": pid, "mib": sum(row["mib"] for row in rows)})
            old_pid = pid
        lifecycle.unload()
        eventually(lambda: all(row["pid"] not in {r["pid"] for r in report} for row in gpu_processes()))
        assert "torch" not in sys.modules
        print("PASS CUDA binding/switch (tiny random weights): " + json.dumps(report), flush=True)
        (tmp_path / "device-switch.json").write_text(json.dumps(report, indent=2))
    finally:
        lifecycle.close()
