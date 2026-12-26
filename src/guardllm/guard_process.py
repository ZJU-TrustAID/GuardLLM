"""Lazy, reusable model workers; the HTTP process never initializes CUDA."""
from __future__ import annotations

from dataclasses import fields
import json
import logging
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time

from .lang import current_lang, tr
from .device_inventory import worker_mask
from .cancellation import Cancelled, current, check as check_cancelled
from .model import DEFAULT_MODEL, GuardrailResult, XGuard, validate_check
from .model_source import require_local_model_file

LOG = logging.getLogger(__name__)


class ModelWorkerError(RuntimeError):
    def __init__(self, message, *, code='model_inference_failed', role=None, device=None, stage=None):
        super().__init__(message)
        self.code = code
        self.role = role
        self.device = device
        self.stage = stage


class ManagedWorker:
    """Keep only configuration/metadata here; weights live in an owned process.

    A socket carries JSON messages independently of stdout/stderr. The worker
    watches this socket even during inference and exits if its owner disappears.
    Only one request may use the worker; status reads never wait for inference.
    """
    managed = True
    interruptible_shutdown = True

    def _init_worker(self, request_timeout, stop_timeout, worker_env, logical_device):
        if not re.fullmatch(r"auto|cpu|mps|cuda:\d+", self.device):
            raise ValueError(tr("msg.device.must.be.auto.cpu.or.cuda.n"))
        self.request_timeout, self.stop_timeout = request_timeout, stop_timeout
        self.worker_env = dict(worker_env or {})
        self.logical_device = logical_device or self.device == 'auto'
        self.process = None
        self._socket = None
        self._buffer = b""
        self._worker_info = {}
        self._closing = threading.Event()

    def metadata(self):
        info = self._model_metadata()
        if self.device == 'auto' and self._worker_info.get('device'):
            info['device'] = self._worker_info['device']
        process = self.process
        alive = process is not None and process.poll() is None
        state = self.state
        if state in {"ready", "loading", "downloading"} and not alive:
            state = "error"
        info.update(state=state, loaded=state == "ready" and alive,
                    progress=self._worker_info.get("progress"),
                    execution="subprocess", worker_pid=process.pid if alive else None)
        return info

    lifecycle_status = metadata

    def _command(self, fd):
        return [sys.executable, "-m", "guardllm.guard_worker", "--fd", str(fd)]

    def _start(self):
        check_cancelled()
        if self._closing.is_set():
            raise RuntimeError(tr("msg.the.service.is.stopping"))
        if self.process is not None:
            if self.process.poll() is None and self.state != 'error':
                return
            self._stop()
        require_local_model_file(self.requested_model, self.required_file)
        if self.device == "auto" and sys.platform != 'darwin':
            from .settings import gpu_devices
            devices = gpu_devices()
            self.device = "cuda:" + str(max(devices, key=lambda d: d["memory_free_mb"] or 0)["index"]) if devices else "cpu"
        env = dict(os.environ)
        env.update(self.worker_env)
        if self.device.startswith('cuda:'):
            index = self.device.split(':', 1)[1]
            env['CUDA_VISIBLE_DEVICES'] = worker_mask(index, env) if self.logical_device else index
        else:
            env['CUDA_VISIBLE_DEVICES'] = ''
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(__file__).parent.parent), env.get("PYTHONPATH")]))
        env["PYTHONUNBUFFERED"] = "1"
        parent, child = socket.socketpair()
        self.state = "loading"
        self._worker_info = {}
        try:
            self.process = subprocess.Popen(self._command(child.fileno()), env=env,
                                            pass_fds=(child.fileno(),), start_new_session=True,
                                            stdin=subprocess.DEVNULL)
            self._socket, self._buffer = parent, b""
            self._send({"type": "init", "role": self.role, "config": {
                "model_path": self.requested_model,
                "device": "cuda:0" if self.device.startswith("cuda:") else self.device,
                "dtype": self.dtype, "max_input_tokens": self.max_input_tokens}})
            LOG.info("%s worker started pid=%s device=%s", self.role, self.process.pid, self.device)
        except BaseException:
            parent.close()
            self._stop()
            raise
        finally:
            child.close()

    def _send(self, message):
        self._socket.sendall((json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8"))

    def _receive(self, deadline):
        while True:
            check_cancelled()
            if self._closing.is_set():
                raise RuntimeError(tr("msg.the.service.is.stopping"))
            if time.monotonic() >= deadline:
                raise TimeoutError(tr("msg.guard.worker.timeout"))
            if b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                return json.loads(line)
            ready, _, _ = select.select([self._socket], [], [], min(.2, max(0, deadline - time.monotonic())))
            if ready:
                data = self._socket.recv(65536)
                if not data:
                    raise RuntimeError(tr("msg.guard.worker.exited"))
                self._buffer += data
                if len(self._buffer) > 4 * 1024 * 1024:
                    raise RuntimeError(tr("msg.guard.worker.protocol"))
            elif self.process.poll() is not None:
                raise RuntimeError(tr("msg.guard.worker.exited"))

    def _request(self, payload, callback):
        if not self._lock.acquire(blocking=False):
            raise BlockingIOError(tr("msg.the.model.is.processing.another.request.try.again.later"))
        try:
            self._start()
            self._send({**payload, "lang": current_lang(), "stream": callback is not None})
            deadline = time.monotonic() + self.request_timeout
            while True:
                message = self._receive(deadline)
                kind = message.get("type")
                if kind == "status":
                    info = message["metadata"]
                    self._worker_info = info
                    self.state = info["state"]
                    self.model_path = info["model_path"]
                    if self.role == 'guard':
                        self.labels = {row['label']: row['name'] for row in info['labels']}
                elif kind == self.event_type:
                    if callback is not None:
                        callback(message['delta'])
                elif kind == 'result':
                    return self._result(message['result'])
                elif kind == "error":
                    if message.get("kind") == "ValueError":
                        raise ValueError(message["message"])
                    raise ModelWorkerError(
                        message["message"], code=message.get('code', 'model_inference_failed'),
                        role=message.get('role', self.role), device=self.device,
                        stage=message.get('stage'),
                    )
                else:
                    raise RuntimeError(tr("msg.guard.worker.protocol"))
        except Cancelled:
            self.state = "unloading"
            try:
                self._stop()
                self._worker_info = {}
                self.state = "unloaded"
            except BaseException:
                self.state = "error"
                current().cleanup_error = True
                raise
            raise
        except BaseException:
            self.state = "error"
            # Also covers callback failure, OOM, malformed IPC and a hung worker.
            # Never retry inference silently or keep partially failed weights.
            self._stop()
            raise
        finally:
            self._lock.release()

    def _stop(self):
        process = self.process
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        self._buffer = b""
        if process is None:
            return
        try:
            os.killpg(process.pid, signal.SIGKILL if current() is not None and current().event.is_set() else signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=self.stop_timeout)
        except subprocess.TimeoutExpired:
            pass
        # Clean the owned group even if its leader has already exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=self.stop_timeout)
        self.process = None
        LOG.info("%s worker exited pid=%s", self.role, process.pid)

    def unload(self, reason="manual"):
        if reason == "shutdown":
            self._closing.set()  # Interrupt IPC waits before acquiring the lock.
        acquired = self._lock.acquire(blocking=reason == "shutdown")
        if not acquired:
            raise BlockingIOError(tr("msg.a.job.or.unload.operation.is.in.progress.wait.before.releasing.gp"))
        try:
            self.state = "unloading"
            self._stop()
            self._worker_info = {}
            self.state = "unloaded"
            LOG.info("%s worker unloaded (%s)", self.role, reason)
        except BaseException:
            self.state = "error"
            raise
        finally:
            self._lock.release()


class ManagedXGuard(ManagedWorker, XGuard):
    role = 'guard'
    required_file = 'tokenizer_config.json'
    event_type = 'explanation'
    _model_metadata = XGuard.metadata

    def __init__(self, model_path=DEFAULT_MODEL, device="auto", max_input_tokens=8192,
                 dtype="auto", *, request_timeout=3600, stop_timeout=5, worker_env=None, logical_device=False):
        super().__init__(model_path, device, max_input_tokens, dtype, defer_labels=True)
        self._init_worker(request_timeout, stop_timeout, worker_env, logical_device)

    def _check(self, stage, text, response, explain, max_new_tokens, policy, on_explanation=None):
        validate_check(stage, text, response, max_new_tokens, policy)
        return self._request({'type': 'check', 'stage': stage, 'text': text, 'response': response,
                              'explain': explain, 'max_new_tokens': max_new_tokens, 'policy': policy}, on_explanation)

    def _result(self, result):
        return GuardrailResult(**{field.name: result[field.name] for field in fields(GuardrailResult)})
