"""Bounded in-memory results for web requests that may outlast a proxy timeout."""

from .lang import tr, current_lang
from contextvars import copy_context
from collections import OrderedDict
import threading
import logging
import uuid
import re
from .cancellation import Cancellation, Cancelled, scope


class BackgroundJobs:
    def __init__(self):
        self._lock = threading.Lock()
        self._running = False
        self._results = OrderedDict()
        self._events = {}
        self._tokens = {}
        self._running_id = None

    def _prune(self):
        while len(self._results) > 16:
            expired = next(key for key in self._results if key != self._running_id)
            self._results.pop(expired)
            self._events.pop(expired, None)
            self._tokens.pop(expired, None)

    def cancel(self, job_id):
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("Invalid job identifier")
        with self._lock:
            job = self._results.get(job_id)
            if job is None:
                # Cancellation may arrive before the async submit response, or
                # before submit itself. Reserve this unpredictable client ID.
                self._results[job_id] = {"job_id": job_id, "status": "cancelled", "status_code": 499, "result": {}}
                self._events[job_id] = []
                self._prune()
            elif job['status'] in {'running', 'cancelling'}:
                job['status'] = 'cancelling'
                self._tokens[job_id].cancel()
            return dict(self._results[job_id])

    def submit(self, action, *, with_events=False, job_id=None):
        context = copy_context()
        language = current_lang()
        job_id = job_id or uuid.uuid4().hex
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("Invalid job identifier")
        with self._lock:
            if job_id in self._results:
                return dict(self._results[job_id])
            if self._running:
                raise BlockingIOError(tr("msg.another.audit.request.is.in.progress.try.again.later"))
            self._running = True
            self._running_id = job_id
            token = self._tokens[job_id] = Cancellation()
            self._results[job_id] = {"job_id": job_id, "lang": language, "status": "running"}
            self._events[job_id] = []
            self._prune()
        def emit(event):
            with self._lock:
                token.check()
                events = self._events[job_id]
                # Request budgets cap generation at 2048 and each audit at 1024.
                if len(events) >= 8192:
                    raise RuntimeError("Too many progress events")
                events.append({**event, "sequence": len(events)})
        def run():
            code, result = 503, {"detail": tr("msg.the.background.job.failed.check.the.service.logs")}
            try:
                with scope(token):
                    code, result = action(emit) if with_events else action()
            except Cancelled:
                pass
            except Exception:
                logging.getLogger(__name__).exception("Background request failed")
            finally:
                with self._lock:
                    self._running = False
                    self._running_id = None
                    cancelled = token.event.is_set() and not token.cleanup_error
                    if cancelled:
                        code, result = 499, {}
                    elif token.cleanup_error:
                        code, result = 503, {"detail": tr("msg.cancel.cleanup.failed"), "cancel_failed": True}
                    self._results[job_id] = {"job_id": job_id, "lang": language,
                                             "status": "cancelled" if cancelled else "completed",
                                             "status_code": code, "result": result}
                    self._tokens.pop(job_id, None)
        try:
            threading.Thread(target=lambda: context.run(run), daemon=True).start()
        except Exception:
            with self._lock:
                self._running = False
                self._running_id = None
                self._tokens.pop(job_id, None)
                self._results.pop(job_id, None)
            raise
        return {"job_id": job_id, "lang": language, "status": "running"}

    def get(self, job_id, after=None):
        with self._lock:
            result = self._results.get(job_id)
            if result is None: return None
            snapshot = dict(result)
            if after is not None:
                events = self._events[job_id]
                snapshot.update(events=events[after:], next_cursor=len(events))
            return snapshot
