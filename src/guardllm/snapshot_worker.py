"""Interruptible model downloads for the managed generation service."""
import argparse
import json
import logging
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import threading

from .cancellation import check
from .model_paths import resolve_model_path


def resolve_in_worker(model, progress, stop_event=None):
    parent, child = socket.socketpair()
    process = None
    try:
        env = dict(os.environ)
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(Path(__file__).parent.parent), env.get('PYTHONPATH')]))
        process = subprocess.Popen([sys.executable, '-m', __name__, '--fd', str(child.fileno()), '--model', model],
                                   pass_fds=(child.fileno(),), start_new_session=True,
                                   stdin=subprocess.DEVNULL, env=env)
        child.close()
        buffer = b''
        while True:
            check()
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError('Generation service is stopping')
            if b'\n' in buffer:
                line, buffer = buffer.split(b'\n', 1)
                message = json.loads(line)
                if message['type'] == 'progress':
                    progress(message['stage'], **message['info'])
                elif message['type'] == 'result':
                    return message['path']
                else:
                    raise RuntimeError(message.get('message', 'Invalid download response'))
                continue
            ready, _, _ = select.select([parent], [], [], .2)
            if ready:
                chunk = parent.recv(65536)
                if not chunk:
                    raise RuntimeError('Model download process exited unexpectedly')
                buffer += chunk
            elif process.poll() is not None:
                raise RuntimeError('Model download process exited unexpectedly')
    finally:
        parent.close()
        child.close()
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fd', type=int, required=True)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    with socket.socket(fileno=args.fd) as channel:
        lock = threading.Lock()
        def send(message):
            with lock:
                channel.sendall((json.dumps(message, default=str) + '\n').encode())
        def watch_owner():
            try:
                while channel.recv(1):
                    pass
            finally:
                os.killpg(os.getpid(), signal.SIGKILL)
        threading.Thread(target=watch_owner, daemon=True).start()
        try:
            path = resolve_model_path(args.model, log=logging.info,
                progress=lambda stage, **info: send({'type': 'progress', 'stage': stage, 'info': info}))
            send({'type': 'result', 'path': path})
        except Exception as exc:
            logging.exception('Model download failed')
            send({'type': 'error', 'message': str(exc)})


if __name__ == '__main__':
    main()
