from pathlib import Path
from runpy import run_path
from unittest.mock import Mock, patch

import pytest

from guardllm.device_inventory import inventory, worker_mask


def test_mac_reports_apple_hardware_without_probing_cuda(monkeypatch):
    monkeypatch.setattr('sys.platform', 'darwin')
    with patch('platform.machine', return_value='arm64'), patch('subprocess.run') as run:
        assert inventory() == {'gpus': [], 'mps': True}
        run.assert_not_called()
    with patch('platform.machine', return_value='x86_64'), patch('subprocess.run') as run:
        run.return_value.stdout = '1'
        assert inventory()['mps']
        run.return_value.stdout = '0'
        assert not inventory()['mps']


@pytest.mark.parametrize('mask', ['', '-1'])
def test_explicitly_disabled_cuda(monkeypatch, mask):
    monkeypatch.setattr('sys.platform', 'linux')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    with patch('subprocess.run') as run:
        assert inventory()['cuda_disabled']
        run.assert_not_called()
    with pytest.raises(ValueError):
        worker_mask(0, {'CUDA_VISIBLE_DEVICES': mask})


def test_worker_mask_preserves_parent_order_and_uuid():
    assert worker_mask(1, {}) == '1'
    assert worker_mask(0, {'CUDA_VISIBLE_DEVICES': '3,2'}) == '3'
    assert worker_mask(1, {'CUDA_VISIBLE_DEVICES': 'GPU-abc,GPU-def'}) == 'GPU-def'
    with pytest.raises(ValueError):
        worker_mask(2, {'CUDA_VISIBLE_DEVICES': '3,2'})


def test_visible_order_and_zero_free_memory():
    detect = run_path(str(Path(__file__).resolve().parents[1] / "src/guardllm/device_inventory.py"))["detect"]
    torch = Mock()
    torch.cuda.device_count.return_value = 2
    torch.cuda.get_device_properties.side_effect = [Mock(uuid="b"), Mock(uuid="a")]
    with patch("shutil.which", return_value="nvidia-smi"), patch(
        "subprocess.check_output", return_value="GPU-a, 512, 2048\nGPU-b, 0, 1024\n"
    ):
        result = detect(torch)
    assert "warning" not in result
    assert [(g["index"], g["memory_free_mb"], g["memory_total_mb"])
            for g in result["gpus"]] == [(0, 0, 1024), (1, 512, 2048)]
    torch.cuda.mem_get_info.assert_not_called()


def test_fallback_isolates_one_failed_query():
    detect = run_path(str(Path(__file__).resolve().parents[1] / "src/guardllm/device_inventory.py"))["detect"]
    torch = Mock()
    torch.cuda.device_count.return_value = 2
    torch.cuda.mem_get_info.side_effect = [RuntimeError("out of memory"), (512 << 20, 1024 << 20)]
    with patch("shutil.which", return_value=None):
        result = detect(torch)
    assert "warning" not in result
    assert [gpu["memory_free_mb"] for gpu in result["gpus"]] == [None, 512]
