"""Owned Transformers process with JSON IPC and an owner-disconnect watchdog."""
from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import signal
import socket
import threading

from .lang import request_context
from .model import XGuard
from .model_paths import ModelLoadProgress


def serve(channel, factory=XGuard):
    commands = queue.Queue()
    send_lock = threading.Lock()

    def send(message):
        with send_lock:
            channel.sendall((json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8"))

    def read_commands():
        try:
            with channel.makefile("r", encoding="utf-8") as reader:
                for line in reader:
                    commands.put(json.loads(line))
        finally:
            # Parent exit/crash closes the socket. This must work while the main
            # thread is loading or blocked inside a CUDA kernel, not just idle.
            if os.getpgrp() == os.getpid():
                os.killpg(os.getpid(), signal.SIGKILL)
            os._exit(1)

    threading.Thread(target=read_commands, daemon=True, name="guard-owner-watch").start()
    try:
        first = commands.get()
        if first.get("type") != "init":
            raise ValueError("Expected worker initialization")
        generation = first.get('role') == 'qwen'
        if generation:
            from .qwen import QwenGenerator
            factory = QwenGenerator
        model = factory(**first["config"])

        def status():
            send({"type": "status", "metadata": model.metadata()})

        class Progress(ModelLoadProgress):
            def __call__(self, stage, **info):
                super().__call__(stage, **info)
                status()

        model.load_progress = Progress()
        while True:
            command = commands.get()
            if command.get('type') != ('generate' if generation else 'check'):
                raise ValueError("Unexpected worker command")
            with request_context(command.get("lang", "zh")):
                if generation:
                    def progress(count):
                        send({'type': 'progress', 'delta': count})

                    result = model.generate(command['text'], max_new_tokens=command['max_new_tokens'],
                                            seed=command['seed'], on_progress=progress if command['stream'] else None)
                    status()
                    send({'type': 'result', 'result': result})
                    continue
                callback = (lambda delta: send({"type": "explanation", "delta": delta})) if command["stream"] else None
                kwargs = {key: command[key] for key in ("explain", "max_new_tokens", "policy")}
                kwargs["on_explanation"] = callback
                if command["stage"] == "input":
                    result = model.check_input(command["text"], **kwargs)
                else:
                    result = model.check_output(command["text"], command["response"], **kwargs)
                status()
                send({"type": "result", "result": result.to_dict()})
    except Exception as exc:
        logging.exception("Model worker failed")
        send({"type": "error", "kind": type(exc).__name__, "message": str(exc)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with socket.socket(fileno=args.fd) as channel:
        serve(channel)


if __name__ == "__main__":
    main()
