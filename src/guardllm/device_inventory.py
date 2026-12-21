"""Probe the worker interpreter without retaining CUDA contexts in the web server."""
import json
import os
import platform
import shutil
import subprocess
import sys


def apple_silicon():
    if platform.machine().lower() == 'arm64':
        return True
    try:
        result = subprocess.run(['/usr/sbin/sysctl', '-in', 'sysctl.proc_translated'],
                                capture_output=True, text=True, timeout=1, check=True)
        return result.stdout.strip() == '1'
    except (OSError, subprocess.SubprocessError):
        return False


def cuda_disabled():
    return os.getenv('CUDA_VISIBLE_DEVICES', 'all').strip() in ('', '-1')


def worker_mask(index, env):
    """Map a workbench CUDA ordinal back to the parent process's device token."""
    mask = env.get('CUDA_VISIBLE_DEVICES')
    if mask is None:
        return str(index)
    tokens = []
    for item in mask.split(','):
        token = item.strip()
        if not (token.isdecimal() or token.startswith(('GPU-', 'MIG-'))) or token in tokens:
            break
        tokens.append(token)
    if not 0 <= int(index) < len(tokens):
        from .lang import tr
        raise ValueError(tr('devices.unavailable'))
    return tokens[int(index)]


def _memory_by_uuid():
    """Read MiB without creating a CUDA context on each GPU."""
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    memory = {}
    for row in output.splitlines():
        try:
            uuid, free, total = (field.strip() for field in row.split(","))
            memory[uuid.removeprefix("GPU-").lower()] = int(free), int(total)
        except ValueError:
            continue
    return memory


def _device(cuda, index, memory):
    # CUDA_VISIBLE_DEVICES may hide or reorder the physical GPUs.
    name = f"GPU {index}"
    free = total = None
    try:
        name = cuda.get_device_name(index)
        props = cuda.get_device_properties(index)
        uuid = str(getattr(props, "uuid", "")).removeprefix("GPU-").lower()
        if uuid in memory:
            free, total = memory[uuid]
        else:
            # Non-NVIDIA backends, MIG or missing nvidia-smi.
            free_bytes, total_bytes = cuda.mem_get_info(index)
            free, total = free_bytes // 2**20, total_bytes // 2**20
    except RuntimeError:
        # Keep the logical device selectable even when CUDA cannot create a context.
        pass
    return dict(index=index, name=name, memory_free_mb=free, memory_total_mb=total,
                memory_used_mb=total - free if free is not None else None)


def detect(torch):
    gpus = []
    if torch.cuda.is_available():
        memory = _memory_by_uuid()
        gpus = [_device(torch.cuda, i, memory) for i in range(torch.cuda.device_count())]
    # The target uses vLLM and requires CUDA.
    result = {"gpus": gpus, "mps": False}
    if not gpus and shutil.which("nvidia-smi"):
        try:
            cards = subprocess.run(["nvidia-smi", "-L"], timeout=4, capture_output=True)
            if cards.returncode == 0 and b"GPU " in cards.stdout:
                result["warning"] = "cuda_unavailable"
        except (OSError, subprocess.SubprocessError):
            pass
    return result


def inventory():
    if sys.platform == 'darwin':
        return {'gpus': [], 'mps': apple_silicon()}
    if cuda_disabled():
        return {'gpus': [], 'mps': False, 'cuda_disabled': True}
    try:
        process = subprocess.run([sys.executable, __file__], capture_output=True,
                                 timeout=30, check=True)
        return json.loads(process.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"gpus": [], "mps": False, "warning": "probe_failed"}


if __name__ == "__main__":
    import torch

    print(json.dumps(detect(torch)))
