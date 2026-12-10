"""Portable paths across HTTP, lazy Python calls, CLI and relocated configs."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import pytest
import yaml

from guardrail_toolkit import api, cli, launcher
from guardrail_toolkit.model_source import resolve_model_source
from guardrail_toolkit.settings import EnvironmentSettings, snapshot, validate_entry
from test_public_api import Guard
from test_server import running_server, send
from test_settings import config


def test_web_relative_paths_validate_save_and_survive_directory_move(tmp_path, config, monkeypatch):
    root = tmp_path/'original toolkit'
    root.mkdir()
    for name in ('guard', 'target'):
        shutil.move(str(tmp_path/name), root/name)
    native = deepcopy(config)
    native['guard']['model'] = './guard'
    native['qwen']['model'] = './target'
    settings = EnvironmentSettings(root, native)
    monkeypatch.chdir(tmp_path)
    state = snapshot(settings.active)
    state['models']['guard']['path'] = './guard'
    state['models']['target']['path'] = './target'
    with running_server(settings=settings) as (guard, base):
        status, report = send(base, {'role': 'guard', 'entry': state['models']['guard']},
                              endpoint='/api/models/validate')
        assert status == 200 and report['ok']
        status, report = send(base, state, endpoint='/api/config')
        assert status == 200
        assert report['config']['models']['guard']['path'] == str(root/'guard')
        assert not guard.calls
    saved = json.loads((root/'config.local.json').read_text())
    assert saved['guard']['model'] == './guard'
    assert saved['qwen']['model'] == './target'
    moved = tmp_path/'renamed checkout'
    root.rename(moved)
    restored = EnvironmentSettings(moved, native)
    assert restored.saved['guard']['model'] == str(moved/'guard')
    assert restored.saved['qwen']['model'] == str(moved/'target')
    assert validate_entry(snapshot(restored.saved)['models']['guard'], 'guard', moved)['ok']
    assert not validate_entry({'source': 'local_path', 'path': './missing'}, 'guard', moved)['ok']


def test_python_freezes_both_model_paths_before_lazy_audit(tmp_path, config, monkeypatch):
    seen = []
    class ReadingGuard(Guard):
        def __init__(self, model, **kwargs):
            seen.append(('guard', Path(model)/'config.json'))
            assert json.loads(seen[-1][1].read_text())['model_type'] == 'test'
            super().__init__(**kwargs)
    class Process:
        process = None
        resolved_model = None
        load_progress = type('Progress', (), {'value': None})()
        def __init__(self, model, *args, **kwargs):
            seen.append(('target', Path(model)/'config.json'))
            assert json.loads(seen[-1][1].read_text())['model_type'] == 'test'
        def __enter__(self):
            self.process = type('Child', (), {'poll': lambda self: None})()
        def __exit__(self, *args):
            self.process = None
    monkeypatch.setattr(api, 'ManagedXGuard', ReadingGuard)
    monkeypatch.setattr(api, 'VllmProcess', Process)
    monkeypatch.setattr(api.LocalQwen, 'generate', lambda *args, **kwargs:
                        {'response': 'answer', 'truncated': False})
    monkeypatch.chdir(tmp_path)
    with api.Guardrail('./guard', target_model='./target', guard_device='cuda:4',
                       target_device='cuda:5') as session:
        elsewhere = tmp_path/'unrelated'; elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        assert not seen
        assert session.audit_in_chat('question')['release_allowed']
    assert seen == [('guard', tmp_path/'guard/config.json'), ('target', tmp_path/'target/config.json')]


def test_cli_yaml_paths_and_output_are_relative_to_yaml(tmp_path, config, monkeypatch, capsys):
    folder = tmp_path/'configs'; folder.mkdir()
    path = folder/'audit.yaml'
    path.write_text(yaml.safe_dump({'guard_model': '../guard', 'target_model': '../target',
                                   'user_input': 'question', 'out': '../reports/audit.json'}))
    monkeypatch.setattr(api, 'ManagedXGuard', Guard)
    monkeypatch.chdir(tmp_path.parent)
    assert cli.main(['audit-input', '--config', str(path)]) == 0
    assert json.loads((tmp_path/'reports/audit.json').read_text())['prompt'] == 'question'
    values = cli.config(cli.parser().parse_args(['audit-input', '--config', str(path)]))
    assert values['guard_model'] == str(tmp_path/'guard')
    assert values['target_model'] == str(tmp_path/'target')
    overridden = cli.config(cli.parser().parse_args([
        'audit-input', '--config', str(path), '--guard-model', './override', '--out', './override.json']))
    assert overridden['guard_model'] == './override' and overridden['out'] == './override.json'


def test_external_native_json_uses_its_own_directory(tmp_path, config, monkeypatch):
    folder = tmp_path/'configs'; folder.mkdir()
    native = deepcopy(config)
    native['guard']['model'] = '../guard'
    native['qwen']['model'] = '../target'
    path = folder/'web.json'; path.write_text(json.dumps(native))
    seen = []
    monkeypatch.setattr(launcher, 'run', lambda value, root: seen.append((value, root)))
    monkeypatch.setattr(sys, 'argv', ['server.py', '--config', str(path)])
    monkeypatch.chdir(tmp_path.parent)
    assert launcher.main(root=tmp_path) == 0
    assert seen[0][0]['guard']['model'] == str(tmp_path/'guard')
    assert seen[0][0]['qwen']['model'] == str(tmp_path/'target')


def test_explicit_missing_local_path_stays_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_model_source('./missing/model') == str(tmp_path/'missing/model')
    assert resolve_model_source('../missing/model') == str(tmp_path.parent/'missing/model')
    assert resolve_model_source('Alibaba-AAIG/YuFeng-XGuard-Reason-8B') == 'Alibaba-AAIG/YuFeng-XGuard-Reason-8B'
    with api.Guardrail('./missing/model', guard_device='cpu') as session:
        with pytest.raises(FileNotFoundError):
            session.audit_input('question')


def test_shipped_relative_templates_resolve_into_the_toolkit(monkeypatch, tmp_path):
    from guardrail_toolkit.settings import resolve_config_models
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    for name in ('input', 'output', 'chat', 'chat_local'):
        path = root/'examples/cli'/f'{name}.yaml'
        task = yaml.safe_load(path.read_text())['task']
        values = cli.config(cli.parser().parse_args([task, '--config', str(path)]))
        assert Path(values['out']).parent == root/'outputs'
        if name == 'chat_local':
            assert values['guard_model'] == str(root/'models/YuFeng-XGuard-Reason-8B')
            assert values['target_model'] == str(root/'models/Qwen3.5-9B')
    path = root/'examples/local_models.json'
    native = resolve_config_models(json.loads(path.read_text()), path.parent)
    assert native['guard']['model'] == str(root/'models/YuFeng-XGuard-Reason-8B')
    assert native['qwen']['model'] == str(root/'models/Qwen3.5-9B')


def test_yaml_relative_output_cannot_overwrite_its_config(tmp_path):
    path = tmp_path/'audit.yaml'
    path.write_text('user_input: question\nout: ./audit.yaml\n')
    with pytest.raises(ValueError, match='must not overwrite'):
        cli.config(cli.parser().parse_args(['audit-input', '--config', str(path)]))
