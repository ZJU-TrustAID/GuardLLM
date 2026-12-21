"""Lazy, reusable XGuard worker; the HTTP process never initializes CUDA."""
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


class ManagedXGuard(XGuard):
    """Keep only configuration/metadata here; weights live in an owned process.

    A socket carries JSON messages independently of stdout/stderr. The worker
    watches this socket even during inference and exits if its owner disappears.
    Only one request may use the worker; status reads never wait for inference.
    """
    managed = True
    interruptible_shutdown = True

    def __init__(self, model_path=DEFAULT_MODEL, device="auto", max_input_tokens=8192,
                 dtype="auto", *, request_timeout=3600, stop_timeout=5, worker_env=None, logical_device=False):
        if not re.fullmatch(r"auto|cpu|cuda:\d+", device):
            raise ValueError(tr("msg.device.must.be.auto.cpu.or.cuda.n"))
        # The worker reads the labels when it starts. A broken local model
        # must not prevent the parent from serving the configuration page.
        super().__init__(model_path, device, max_input_tokens, dtype, defer_labels=True)
        self.request_timeout, self.stop_timeout = request_timeout, stop_timeout
        self.worker_env = dict(worker_env or {})
        self.logical_device = logical_device or device == 'auto'
        self.process = None
        self._socket = None
        self._buffer = b""
        self._worker_info = {}
        self._closing = threading.Event()

    def metadata(self):
        info = super().metadata()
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
        require_local_model_file(self.requested_model, "tokenizer_config.json")
        if self.device == "auto":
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
            self._send({"type": "init", "config": {
                "model_path": self.requested_model,
                "device": "cuda:0" if self.device.startswith("cuda:") else "cpu",
                "dtype": self.dtype, "max_input_tokens": self.max_input_tokens}})
            LOG.info("XGuard worker started pid=%s device=%s", self.process.pid, self.device)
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

    def _check(self, stage, text, response, explain, max_new_tokens, policy, on_explanation=None):
        validate_check(stage, text, response, max_new_tokens, policy)
        if not self._lock.acquire(blocking=False):
            raise BlockingIOError(tr("msg.the.model.is.processing.another.request.try.again.later"))
        try:
            self._start()
            self._send({"type": "check", "lang": current_lang(), "stage": stage,
                        "text": text, "response": response, "explain": explain,
                        "max_new_tokens": max_new_tokens, "policy": policy,
                        "stream": on_explanation is not None})
            deadline = time.monotonic() + self.request_timeout
            while True:
                message = self._receive(deadline)
                kind = message.get("type")
                if kind == "status":
                    info = message["metadata"]
                    self._worker_info = info
                    self.state = info["state"]
                    self.model_path = info["model_path"]
                    self.labels = {row["label"]: row["name"] for row in info["labels"]}
                elif kind == "explanation":
                    if on_explanation is not None:
                        on_explanation(message["delta"])
                elif kind == "result":
                    return GuardrailResult(**{f.name: message["result"][f.name] for f in fields(GuardrailResult)})
                elif kind == "error":
                    error = ValueError if message.get("kind") == "ValueError" else RuntimeError
                    raise error(message["message"])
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
        LOG.info("XGuard worker exited pid=%s", process.pid)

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
            LOG.info("XGuard unloaded (%s); worker and CUDA context released", reason)
        except BaseException:
            self.state = "error"
            raise
        finally:
            self._lock.release()
