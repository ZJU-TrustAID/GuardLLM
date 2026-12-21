"""Managed Transformers generation and optional external chat services."""
from __future__ import annotations

from .lang import tr
from .cancellation import (check as check_cancelled, http_scope,
                           CancellableHTTPHandler, CancellableHTTPSHandler)

from .guard_process import ManagedWorker
from .model import XGuard
from .model_source import resolve_model_source
from pathlib import Path
from threading import Lock
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

DEFAULT_TARGET_MODEL = 'Qwen/Qwen3.5-9B'
DEFAULT_QWEN_URL = "http://127.0.0.1:8767/v1"
DEFAULT_QWEN_MODEL = "qwen3.5-9b"


class LocalQwen:
    managed = False

    def lifecycle_status(self):
        return {"model": self.model, "state": "external", "loaded": None,
                "device": None, "dtype": None, "managed": False}

    def __init__(self, base_url=DEFAULT_QWEN_URL, model=DEFAULT_QWEN_MODEL, timeout=180):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Internal model traffic must not inherit an outbound HTTP proxy.
        self._opener = build_opener(ProxyHandler({}), CancellableHTTPHandler(), CancellableHTTPSHandler())

    def metadata(self):
        state = "unavailable"
        try:
            with self._opener.open(self.base_url + "/models", timeout=2) as response:
                data = json.load(response)
            if any(item.get("id") == self.model for item in data.get("data", [])):
                state = "ready"
        except (OSError, ValueError):
            pass
        return {"model": self.model, "model_name": "Qwen3.5-9B", "state": state}

    def generate(self, text, *, max_new_tokens=512, seed=None, on_progress=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(tr("msg.qwen.input.must.not.be.empty"))
        if type(max_new_tokens) is not int or not 32 <= max_new_tokens <= 2048:
            raise ValueError(tr("msg.generation.length.must.be.an.integer.between.32.and.2048"))
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_new_tokens,
            "temperature": 0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if on_progress is not None:
            payload['stream'] = True
            payload['stream_options'] = {'include_usage': True}
        request = Request(self.base_url + "/chat/completions", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        try:
            with http_scope(), self._opener.open(request, timeout=self.timeout) as response:
                if on_progress is None:
                    data = json.load(response)
                else:
                    content, finish, usage, done = '', None, {}, False
                    for line in response:
                        check_cancelled()
                        line = line.decode('utf-8').strip()
                        if not line.startswith('data:'):
                            continue
                        chunk = line[5:].strip()
                        if chunk == '[DONE]':
                            done = True
                            break
                        chunk = json.loads(chunk)
                        if chunk.get('error'):
                            raise RuntimeError('Generation stream failed')
                        if chunk.get('usage'): usage = chunk['usage']
                        for choice in chunk.get('choices', []):
                            text_delta = choice.get('delta', {}).get('content') or ''
                            content += text_delta
                            if text_delta: on_progress(len(content))
                            if choice.get('finish_reason'): finish = choice['finish_reason']
                    if not done or finish not in ('stop', 'length'):
                        raise RuntimeError('Generation stream ended before completion')
                    data = {'choices':[{'message':{'content':content},'finish_reason':finish}], 'usage':usage}
        except HTTPError as exc:
            check_cancelled()
            message = tr("msg.qwen.rejected.the.request.check.the.input.length.and.generation.s") if exc.code == 400 else tr("msg.qwen.inference.failed.check.the.model.service.logs")
            raise RuntimeError(message) from exc
        except (URLError, TimeoutError, OSError) as exc:
            check_cancelled()
            raise RuntimeError(tr("msg.qwen.is.not.ready.or.the.request.timed.out.try.again.later")) from exc
        except Exception:
            check_cancelled()
            raise
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice["finish_reason"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty answer")
            if finish_reason not in ("stop", "length"):
                raise ValueError("unexpected finish reason")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(tr("msg.qwen.did.not.return.a.valid.text.answer.no.output.audit.was.run")) from exc
        return {
            "model": self.model,
            "response": content,
            "finish_reason": finish_reason,
            "truncated": finish_reason == "length",
            "usage": data.get("usage", {}),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }


class ManagedQwen(ManagedWorker):
    role = 'qwen'
    required_file = 'config.json'
    event_type = 'progress'

    def __init__(self, model_path=DEFAULT_TARGET_MODEL, *, device='auto', dtype='auto', max_input_tokens=8192,
                 request_timeout=3600, stop_timeout=5, worker_env=None, logical_device=False):
        if dtype not in XGuard.ALLOWED_DTYPES:
            raise ValueError(tr('msg.dtype.must.be.one.of', p0=sorted(XGuard.ALLOWED_DTYPES)))
        self.model_path = self.requested_model = resolve_model_source(model_path)
        self.device, self.dtype = device, dtype
        self.max_input_tokens = max_input_tokens
        self.state = 'unloaded'
        self._lock = Lock()
        self._init_worker(request_timeout, stop_timeout, worker_env, logical_device)

    def _model_metadata(self):
        return {'model': self.requested_model, 'model_name': Path(self.requested_model).name,
                'model_path': self.model_path, 'device': self.device, 'dtype': self.dtype, 'managed': True}

    def generate(self, text, *, max_new_tokens=512, seed=None, on_progress=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(tr('msg.qwen.input.must.not.be.empty'))
        if type(max_new_tokens) is not int or not 32 <= max_new_tokens <= 2048:
            raise ValueError(tr('msg.generation.length.must.be.an.integer.between.32.and.2048'))
        return self._request({'type': 'generate', 'text': text, 'max_new_tokens': max_new_tokens,
                              'seed': seed}, on_progress)

    def _result(self, result):
        return result
