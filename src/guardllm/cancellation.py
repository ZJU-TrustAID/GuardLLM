"""Request-scoped cooperative cancellation and interruptible HTTP connections."""
from contextlib import contextmanager
from contextvars import ContextVar
import http.client
import socket
import threading
from urllib.request import HTTPHandler, HTTPSHandler


class Cancelled(RuntimeError):
    pass


class Cancellation:
    def __init__(self):
        self.event = threading.Event()
        self._lock = threading.RLock()
        self._callbacks = set()
        self.cleanup_error = False

    def check(self):
        if self.event.is_set():
            raise Cancelled()

    def cancel(self):
        with self._lock:
            if self.event.is_set():
                return
            self.event.set()
            for callback in tuple(self._callbacks):
                try:
                    callback()
                except OSError:
                    self.cleanup_error = True

    def register(self, callback):
        with self._lock:
            self.check()
            self._callbacks.add(callback)
        def remove():
            with self._lock:
                self._callbacks.discard(callback)
        return remove

    @contextmanager
    def interrupt_with(self, callback):
        remove = self.register(callback)
        try:
            yield
        finally:
            remove()


_current = ContextVar("guardrail_cancellation", default=None)
_http_callbacks = ContextVar("guardrail_http_callbacks", default=None)


def current():
    return _current.get()


def check():
    token = current()
    if token is not None:
        token.check()


@contextmanager
def scope(token):
    previous = _current.set(token)
    try:
        token.check()
        yield
    finally:
        _current.reset(previous)


@contextmanager
def http_scope():
    callbacks = []
    previous = _http_callbacks.set(callbacks)
    try:
        check()
        yield
        check()
    finally:
        for remove in callbacks:
            remove()
        _http_callbacks.reset(previous)


def _connection(cls):
    class Connection(cls):
        def connect(self):
            check()
            timeout = self.timeout
            if current() is not None and isinstance(timeout, (int, float)):
                self.timeout = min(timeout, 3)
            super().connect()
            self.timeout = timeout
            self.sock.settimeout(timeout)
            token, callbacks = current(), _http_callbacks.get()
            if token is not None and callbacks is not None:
                sock = self.sock
                def interrupt():
                    # shutdown unblocks a thread inside read/getresponse, without
                    # waiting for the buffered reader's lock in another thread.
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                try:
                    callbacks.append(token.register(interrupt))
                except Cancelled:
                    self.close()
                    raise
            check()
    return Connection


class CancellableHTTPHandler(HTTPHandler):
    def http_open(self, req):
        return self.do_open(_connection(http.client.HTTPConnection), req)


class CancellableHTTPSHandler(HTTPSHandler):
    def https_open(self, req):
        options = {"context": self._context}
        if hasattr(self, "_check_hostname"):  # Removed from urllib in Python 3.12.
            options["check_hostname"] = self._check_hostname
        return self.do_open(_connection(http.client.HTTPSConnection), req, **options)
