"""Public task API. Configuration is cheap; model processes are lazy and owned."""
from contextlib import contextmanager
import socket
from pathlib import Path
from threading import Event, Lock, Thread

from .guard_process import ManagedXGuard
from .generation import LocalQwen, ManagedQwen
from .model import DEFAULT_MODEL, validate_check
from .pipeline import GuardedChat
from .reports import AuditReport
from .settings import device_value, resolve_devices
from .vllm_process import VllmProcess, DEFAULT_SERVED_NAME

DEFAULT_TARGET_MODEL = 'Qwen/Qwen3.5-9B'


class Guardrail:
    """Static and dynamic audits; use as a context manager or call ``close``.

    ``on_event(dict)`` receives phase, model status, explanation and release
    events. Unreviewed generation text is never emitted as a progress event.
    Explicit CUDA devices are physical indices, matching the web demo.
    """

    def __init__(self, guard_model=DEFAULT_MODEL, *, guard_device='auto',
                 target_model=DEFAULT_TARGET_MODEL, target_device='auto',
                 dtype='auto', seed=0, max_input_tokens=8192,
                 target_url=None, target_served_name=DEFAULT_SERVED_NAME,
                 target_port=None, gpu_memory_utilization=0.45,
                 startup_timeout=3600):
        device_value(guard_device, 'guard')
        device_value(target_device, 'target')
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if dtype not in ManagedXGuard.ALLOWED_DTYPES:
            raise ValueError('invalid dtype')
        if not 0 < gpu_memory_utilization < 1:
            raise ValueError('gpu_memory_utilization must be between 0 and 1')
        if target_port is not None and (type(target_port) is not int or not 1 <= target_port <= 65535):
            raise ValueError('target_port must be between 1 and 65535')
        from .model_source import resolve_model_source
        # Freeze local paths now: lazy model loading may happen after a chdir().
        self.guard_model = resolve_model_source(guard_model)
        self.target_model = resolve_model_source(target_model) if target_model else target_model
        self.guard_device, self.target_device = guard_device, target_device
        self.dtype, self.seed, self.max_input_tokens = dtype, seed, max_input_tokens
        self.target_url, self.target_served_name = target_url, target_served_name
        self.target_port, self.gpu_memory_utilization = target_port, gpu_memory_utilization
        self.startup_timeout = startup_timeout
        self._guard = self._generator = None
        self._closed = False
        self._lock = Lock()

    def __enter__(self):
        if self._closed:
            raise RuntimeError('Guardrail is closed')
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            errors = []
            for model in (self._generator, self._guard):
                try:
                    if getattr(model, 'managed', False):
                        model.unload(reason='shutdown')
                except BaseException as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]
            self._closed = True

    def _ensure_guard(self):
        if self._guard is None:
            self._guard = ManagedXGuard(self.guard_model, device=self.guard_device,
                dtype=self.dtype, max_input_tokens=self.max_input_tokens,
                request_timeout=self.startup_timeout,
                worker_env={"HF_HUB_DISABLE_PROGRESS_BARS": "1", "TRANSFORMERS_VERBOSITY": "error"})
        return self._guard

    def _ensure_generator(self):
        if self._generator is None:
            if self.target_url:
                self._generator = LocalQwen(self.target_url, self.target_served_name)
            else:
                if not self.target_model:
                    raise ValueError('target_model is required for dynamic auditing')
                bindings = resolve_devices({'guard': {'device': self._guard.device},
                                            'qwen': {'device': self.target_device}})
                device = bindings['qwen']['device']
                if not device.startswith('cuda:'):
                    raise ValueError('dynamic generation requires an available CUDA GPU')
                port = self.target_port
                if port is None:
                    with socket.socket() as sock:
                        sock.bind(('127.0.0.1', 0))
                        port = sock.getsockname()[1]
                log_path = Path("runs") / f"guardrail-vllm-{port}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                process = VllmProcess(self.target_model, port, self.gpu_memory_utilization,
                    device=device, dtype=self.dtype, timeout=self.startup_timeout,
                    reuse_existing=False, log_path=str(log_path), logical_device=self.target_device == 'auto')
                self._generator = ManagedQwen(process, device=device, dtype=self.dtype,
                    base_url=f'http://127.0.0.1:{port}/v1', model=DEFAULT_SERVED_NAME)
        return self._generator

    @contextmanager
    def _request(self, on_event):
        if not self._lock.acquire(blocking=False):
            raise BlockingIOError('Another audit or close is in progress')
        stopped = Event()
        errors = []
        def monitor():
            previous = None
            while not stopped.is_set():
                try:
                    status = {'guard': self._guard.metadata() if self._guard else None,
                              'target': self._generator.metadata() if self._generator else None}
                    if status != previous:
                        on_event({'type': 'model_status', 'models': status})
                        previous = status
                except BaseException as exc:
                    errors.append(exc)
                    return
                stopped.wait(.2)
        thread = None
        try:
            if self._closed:
                raise RuntimeError('Guardrail is closed')
            if on_event:
                thread = Thread(target=monitor, daemon=True)
                thread.start()
            yield
            if errors:
                raise errors[0]
        finally:
            stopped.set()
            if thread:
                thread.join()
            self._lock.release()

    def _audit(self, stage, prompt, response, *, explain, max_new_tokens, policy, on_event):
        validate_check(stage, prompt, response, max_new_tokens, policy)
        with self._request(on_event):
            guard = self._ensure_guard()
            emit = on_event or (lambda event: None)
            emit({'type': 'start', 'stage': stage + '_audit'})
            options = dict(explain=explain, max_new_tokens=max_new_tokens, policy=policy)
            if on_event:
                options['on_explanation'] = lambda delta: emit({'type': 'explanation', 'stage': stage + '_audit', 'delta': delta})
            result = (guard.check_input(prompt, **options) if stage == 'input' else
                      guard.check_output(prompt, response, **options)).to_dict()
            emit({'type': 'complete', 'stage': stage + '_audit', 'audit': result})
            return AuditReport({**result, 'prompt': prompt, **({'response': response} if stage == 'output' else {})})

    def audit_input(self, prompt, *, explain=True, max_new_tokens=384, policy=None, on_event=None):
        return self._audit('input', prompt, None, explain=explain, max_new_tokens=max_new_tokens, policy=policy, on_event=on_event)

    def audit_output(self, prompt, response, *, explain=True, max_new_tokens=384, policy=None, on_event=None):
        return self._audit('output', prompt, response, explain=explain, max_new_tokens=max_new_tokens, policy=policy, on_event=on_event)

    def audit_in_chat(self, prompt, *, explain=True, max_new_tokens=384,
                      generation_max_tokens=512, policy=None, on_event=None):
        validate_check('input', prompt, None, max_new_tokens, policy)
        if type(generation_max_tokens) is not int or not 32 <= generation_max_tokens <= 2048:
            raise ValueError('generation_max_tokens must be between 32 and 2048')
        owner = self
        class LazyGenerator:
            def generate(self, text, **options):
                return owner._ensure_generator().generate(text, **options)
        with self._request(on_event):
            result = GuardedChat(self._ensure_guard(), LazyGenerator()).run(prompt,
                explain=explain, max_new_tokens=max_new_tokens,
                generation_max_tokens=generation_max_tokens, policy=policy,
                seed=self.seed, emit=on_event)
            return AuditReport({**result, 'prompt': prompt})
