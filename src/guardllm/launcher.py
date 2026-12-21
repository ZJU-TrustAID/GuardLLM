"""Supervise the GuardLLM web service and its lazy workers (POSIX)."""
from __future__ import annotations

from .lang import terminal_tr, terminal_tr as tr, lang_env

import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

from .model_source import resolve_model_source
from .lifecycle import idle_minutes


def build_command(config, root):
    """Validate configuration before starting either model process."""
    guard, qwen, web = (config[key] for key in ("guard", "qwen", "web"))
    idle_minutes(guard.get("idle_unload_minutes", 30))
    idle_minutes(qwen.get("idle_unload_minutes", 15))
    command = guard['command']
    if not isinstance(command, list) or not command or any(not isinstance(part, str) or not part for part in command):
        raise ValueError(tr("msg.command.must.be.a.nonempty.array.of.strings"))
    if type(web['port']) is not int or not 1 <= web['port'] <= 65535:
        raise ValueError(tr("msg.port.must.be.an.integer.between.1.and.65535"))
    if not isinstance(web["host"], str) or not web["host"]:
        raise ValueError(tr("msg.web.host.must.be.a.nonempty.address"))
    if not isinstance(guard["device"], str) or not guard["device"]:
        raise ValueError(tr("msg.guard.device.must.be.a.nonempty.string"))
    timeout = config["startup_timeout"]
    if type(timeout) not in (int, float) or not 0 < timeout <= 86400:
        raise ValueError(tr("msg.startup.timeout.must.be.greater.than.0.and.at.most.86400.seconds"))
    guard_model = resolve_model_source(guard["model"], root)
    qwen_model = resolve_model_source(qwen["model"], root)
    guard_command = [
        *guard["command"], "-m", "guardllm.server",
        "--model", guard_model,
        "--device", guard["device"], "--dtype", str(guard.get("dtype") or "auto"),
        "--host", web["host"], "--port", str(web["port"]),
        "--qwen-model", qwen_model, "--qwen-device", qwen.get('device', 'auto'),
        "--qwen-dtype", str(qwen.get('dtype') or 'auto'),
        "--idle-unload-minutes", str(guard.get("idle_unload_minutes", 30)),
        "--qwen-idle-unload-minutes", str(qwen.get("idle_unload_minutes", 15)),
    ]
    if web.get("trust_proxy"):
        # 经 hub 同源反代访问：Origin/Host 属于 hub 端口，放宽校验（仅回环监听）。
        guard_command.append("--trust-proxy")
    return guard_command


def check_port(host, port):
    # Fail before loading any weights when an existing service owns a port.
    with socket.create_server((host, port)):
        pass


def check_children(children):
    for name, process in children:
        code = process.poll()
        if code is not None:
            raise RuntimeError(tr("msg.exited.code.check.runs.log", p0=name, p1=code, p2=name))


def wait_ready(url, children, timeout):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        check_children(children)
        try:
            with opener.open(url, timeout=min(2, max(0.01, deadline - time.monotonic()))) as response:
                if response.status == 200:
                    check_children(children)
                    return
        except OSError:
            pass
        time.sleep(0.2)
    raise TimeoutError(tr("msg.timed.out.waiting.for.service.check.the.logs.under.runs", p0=url))


def stop_children(children, grace=10):
    # Signal the entire session, including conda wrappers.
    for _, process in reversed(children):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace
    for _, process in reversed(children):
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for _, process in reversed(children):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run(config, root):
    from .settings import resolve_devices
    from .device_inventory import cuda_disabled
    if sys.platform == 'darwin' or cuda_disabled():
        config = {**config, 'guard': dict(config['guard']), 'qwen': dict(config['qwen'])}
        for section in ('guard', 'qwen'):
            if config[section].get('device', 'auto').startswith('cuda:'):
                config[section]['device'] = 'auto'
    card_config = json.dumps(config)
    command = build_command(resolve_devices(config), root)
    executable = str(root / command[0]) if os.sep in command[0] else command[0]
    if shutil.which(executable) is None:
        raise ValueError(tr('msg.cannot.find.the.launch.command.update.command.in.the.configuratio',
                            p0='guard', p1=command[0]))
    check_port(config["web"]["host"], config["web"]["port"])
    log_dir = root / "runs"
    log_dir.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(lang_env())
    env["PYTHONUNBUFFERED"] = "1"
    env["GUARDRAIL_CARD_CONFIG"] = card_config
    env["GUARDRAIL_CONFIG_ROOT"] = str(root)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root / "src"), env.get("PYTHONPATH")]))
    children = []

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        log_path = log_dir / 'guard.log'
        with log_path.open('a', encoding='utf-8') as logfile:
            _share(log_path)
            logfile.write(terminal_tr('msg.starting', p0=time.strftime('%Y-%m-%d %H:%M:%S'), p1='guard'))
            logfile.flush()
            print(terminal_tr('msg.starting.log', p0='guard', p1=log_path), flush=True)
            try:
                children.append(('guard', subprocess.Popen(
                    command, cwd=root, env=env, stdout=logfile, stderr=subprocess.STDOUT, start_new_session=True,
                )))
                host = config['web']['host']
                host = '127.0.0.1' if host == '0.0.0.0' else host
                wait_ready(f"http://{host}:{config['web']['port']}/api/health", children, config['startup_timeout'])
                print(terminal_tr('msg.ready.http.ctrl.c.stops.the.service.and.its.model.processes', p0=host, p1=config['web']['port']), flush=True)
                print(terminal_tr('msg.xguard.loads.on.the.first.audit.qwen.starts.on.the.first.generati'), flush=True)
                while True:
                    check_children(children)
                    time.sleep(0.5)
            finally:
                for sig in previous:
                    signal.signal(sig, signal.SIG_IGN)
                stop_children(children)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _share(path):
    """Make a log writable by every account; a file another account created is already shared."""
    try:
        os.chmod(path, 0o666)
    except PermissionError:
        pass


def main(root=None):
    parser = argparse.ArgumentParser(description=terminal_tr("msg.start.the.guardrail.page.and.load.models.on.demand.ctrl.c.stops.b"))
    parser.add_argument("--config", help="Configuration file; defaults to config.local.json, then config.json")
    parser.add_argument("--port", type=int, help="Web port (1-65535); overrides the configuration for this run")
    args = parser.parse_args()
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    root = Path(root or Path.cwd()).resolve()
    config_path = root / (args.config or ("config.local.json" if (root / "config.local.json").exists() else "config.json"))
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        from .settings import load_card_overrides, resolve_config_models
        config = resolve_config_models(config, config_path.parent)
        if config_path.parent.resolve() == root or config_path.name == "guardrail-server-config.json":
            config = load_card_overrides(config, root)
        if args.port is not None:
            config['web']['port'] = args.port
        run(config, root)
    except KeyboardInterrupt:
        print(terminal_tr("msg.guard.and.qwen.stopped"), flush=True)
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(terminal_tr("msg.run.failed", p0=exc), flush=True)
        return 1
    return 0
