"""Offline shared-snapshot and loading-entry-point regressions."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from guardllm import model_paths as paths
from guardllm.model import XGuard
from guardllm.generation import ManagedQwen
from guardllm.qwen import QwenGenerator
from guardllm.settings import EnvironmentSettings
from test_server import running_server, send, urlopen
from test_settings import config


def checkpoint(directory, *, sharded=False):
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'config.json').write_text('{"model_type":"test"}')
    (directory/'tokenizer_config.json').write_text(json.dumps({'id2risk':{'sec':'Safe-Safe','dw':'Crimes and Illegal Activities-Dangerous Weapons'},'chat_template':'native'}))
    (directory/'tokenizer.json').write_text('{"model":{"vocab":{"a":0}}}')
    if sharded:
        (directory/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'a':'part-1','b':'part-2'}}))
        (directory/'part-1').write_bytes(b'a');(directory/'part-2').write_bytes(b'b')
    else:(directory/'model.safetensors').write_bytes(b'weights')
    return directory


def test_legacy_config_resolves_both_roles_offline(tmp_path, downloads):
    from guardllm.settings import resolve_config_models, validate_entry

    root = tmp_path / 'models'
    guard = checkpoint(root / 'Alibaba-AAIG' / 'YuFeng-XGuard-Reason-8B', sharded=True)
    target = checkpoint(root / 'Qwen' / 'Qwen3.5-9B')
    config = {'guard': {'model': str(root / guard.name)}, 'qwen': {'model': 'models/' + target.name}}
    resolved = resolve_config_models(config, tmp_path / 'workspace' / 'frontend_servers')
    assert resolved['guard']['model'] == str(guard)
    assert resolved['qwen']['model'] == str(target)
    entry = {'source': 'local_path', 'path': './models/' + guard.name}
    assert validate_entry(entry, 'guard', tmp_path / 'GuardLLM')['ok']
    assert not downloads


def test_flat_model_priority_missing_and_ambiguous_paths(tmp_path, downloads):
    from guardllm.model_source import resolve_local_path, resolve_model_source

    root = tmp_path / 'models'
    flat = root / 'demo'
    first = checkpoint(root / 'org1' / 'demo')
    second = checkpoint(root / 'org2' / 'demo')
    assert resolve_model_source('models/demo', tmp_path) == str(flat)
    (second / 'model.safetensors').unlink()
    assert resolve_model_source('models/demo', tmp_path) == str(first)
    assert resolve_local_path('models/demo', tmp_path) == flat  # Output paths are not models.
    assert resolve_model_source('models/absent', tmp_path) == str(root / 'absent')
    assert resolve_model_source('org1/demo', tmp_path) == 'org1/demo'
    checkpoint(flat)
    assert resolve_model_source('models/demo', tmp_path) == str(flat)
    assert not downloads


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(paths,'default_models_root',lambda root=None:tmp_path/'models')
    calls=[]
    def download(**kwargs):
        calls.append(kwargs)
        return str(checkpoint(Path(kwargs['local_dir'])))
    monkeypatch.setitem(sys.modules,'huggingface_hub',SimpleNamespace(snapshot_download=download))
    return calls


@pytest.mark.parametrize('canonical',['missing','partial','complete'])
def test_reuse_complete_standard_or_legacy_offline(tmp_path,downloads,monkeypatch,canonical):
    monkeypatch.setenv('HF_HUB_OFFLINE','1')
    flat=checkpoint(tmp_path/'models/model');target=tmp_path/'models/org/model'
    if canonical!='missing':
        checkpoint(target,sharded=True)
        if canonical=='partial':(target/'part-2').unlink()
    assert paths.resolve_model_path('org/model')==str(target if canonical=='complete' else flat)
    assert not downloads
    if canonical=='missing':assert not target.exists()


def test_download_to_canonical_and_reuse_without_network(tmp_path,downloads):
    target=tmp_path/'models/org/model'
    assert paths.resolve_model_path('org/model')==str(target)
    assert paths.resolve_model_path('org/model')==str(target)
    assert downloads==[{'repo_id':'org/model','revision':'main','local_dir':str(target)}]


@pytest.mark.parametrize('missing',['config.json','tokenizer_config.json','tokenizer.json','part-2'])
def test_partial_legacy_downloads_only_to_canonical(tmp_path,downloads,missing):
    flat=checkpoint(tmp_path/'models/model',sharded=True);(flat/missing).unlink()
    assert paths.resolve_model_path('org/model')==str(tmp_path/'models/org/model')
    assert len(downloads)==1 and not (flat/missing).exists()


def test_non_main_revision_never_reuses_main(tmp_path,downloads):
    checkpoint(tmp_path/'models/org/model');checkpoint(tmp_path/'models/model')
    result=paths.resolve_model_path('org/model','v2')
    assert '/revision-v2-' in result and downloads[0]['revision']=='v2'
    assert paths.resolve_model_path('org/model','v2')==result and len(downloads)==1


def test_download_must_pass_completeness_check(tmp_path,monkeypatch):
    monkeypatch.setattr(paths,'default_models_root',lambda root=None:tmp_path)
    monkeypatch.setitem(sys.modules,'huggingface_hub',SimpleNamespace(snapshot_download=lambda **kw:kw['local_dir']))
    with pytest.raises(RuntimeError,match='Incomplete download'):paths.resolve_model_path('org/model')


def test_explicit_path_never_downloads(tmp_path,downloads):
    assert paths.resolve_model_path(str(tmp_path/'missing'))==str(tmp_path/'missing')
    assert not downloads


def test_lookup_and_dropdown_are_read_only_and_two_levels(tmp_path,downloads):
    checkpoint(tmp_path/'models/org/model');checkpoint(tmp_path/'models/flat')
    partial=tmp_path/'models/broken';partial.mkdir();(partial/'config.json').write_text('{}')
    assert paths.snapshot_status('org/model')['local']
    assert paths.snapshot_status('Other/New')['target']==str(tmp_path/'models/Other/New')
    assert paths.snapshot_status('../invalid')=={'repo':'../invalid','local':False}
    assert {item['name'] for item in paths.local_models()}=={'org/model','flat'}
    assert not downloads and not (tmp_path/'models/Other').exists()


def test_lightweight_http_endpoints_and_startup_never_download(tmp_path,downloads,monkeypatch,config):
    import test_server
    guard=XGuard('org/not-downloaded');monkeypatch.setattr(test_server,'FakeGuard',lambda:guard)
    config['guard']['model']='org/not-downloaded'
    with running_server(settings=EnvironmentSettings(tmp_path,config)) as (_,base):
        for route in ['/api/health','/api/info','/api/model/status','/api/env-card','/api/models/local','/api/models/resolve?repo=org/not-downloaded']:
            with urlopen(base+route) as response:assert response.status==200
        code,report=send(base,{'role':'guard','entry':{'source':'hf','repo':'org/not-downloaded'}},endpoint='/api/models/validate')
        assert code==200 and report['ok']
    assert not downloads and guard._model is None and guard.labels=={}


@pytest.mark.parametrize('existing',[False,True])
def test_transformers_receives_local_path_before_loading(tmp_path,downloads,monkeypatch,existing):
    target=checkpoint(tmp_path/'models/Target') if existing else tmp_path/'models/Org/Target'
    generator = QwenGenerator('Org/Target', 'mps', 'auto', 8192)
    assert not downloads
    mps = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(backends=SimpleNamespace(mps=mps), float16='float16'))
    with pytest.raises(ValueError, match='MPS'):
        generator._load()
    assert not downloads
    mps.is_available = lambda: True
    load = Mock()
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=Mock(),
                        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load)))
    generator._load()
    generator._load()
    load.assert_called_once_with(str(target), dtype='float16', device_map={'': 'mps'})
    assert paths.is_complete(target)
    assert len(downloads)==(0 if existing else 1)
    if not existing:assert downloads[0]['local_dir']==str(target)


def test_progress_is_serializable_without_loading(tmp_path,downloads):
    guard=XGuard('Org/Guard');guard.state='loading';guard.load_progress('download',received=123,total=456,target=tmp_path)
    assert guard.metadata()['state']=='downloading'
    assert json.loads(json.dumps(guard.metadata()))['progress']['target']==str(tmp_path)
    qwen = QwenGenerator('Org/Target', 'cpu', 'auto', 8192)
    qwen.load_progress('download', received=5, target=tmp_path)
    assert qwen.metadata()['state']=='downloading' and not downloads


def test_endpoint_override_and_integrated_root(tmp_path,monkeypatch):
    import os
    monkeypatch.delenv('HF_ENDPOINT',raising=False);paths.use_default_hf_endpoint()
    assert os.environ['HF_ENDPOINT']=='https://hf-mirror.com'
    monkeypatch.setenv('HF_ENDPOINT','https://custom.invalid');paths.use_default_hf_endpoint()
    assert os.environ['HF_ENDPOINT']=='https://custom.invalid'
    package=tmp_path/'guardllm'
    assert paths.default_models_root(package)==package/'models'
    (tmp_path/'hub').mkdir()
    assert paths.default_models_root(package)==tmp_path/'models'


def test_missing_generator_checked_only_at_generation(tmp_path, downloads):
    path = tmp_path / "missing-qwen"
    process = ManagedQwen(str(path), device='cpu')
    with pytest.raises(FileNotFoundError, match="config.json"):
        process.generate('hello')
    assert not downloads and process.process is None


def test_web_missing_guard_recovers_after_edit_without_qwen(tmp_path, config, monkeypatch):
    import test_server
    from guardllm.guard_process import ManagedXGuard
    from guardllm.settings import snapshot

    broken = json.loads(json.dumps(config))
    broken['guard']['model'] = str(tmp_path / 'missing-guard')
    broken['qwen']['model'] = str(tmp_path / 'missing-qwen')
    guard = ManagedXGuard(broken['guard']['model'], 'cpu')
    fake = test_server.FakeGuard()
    monkeypatch.setattr(test_server, 'FakeGuard', lambda: guard)
    settings = EnvironmentSettings(tmp_path, broken)

    def factory(section, updated):
        assert section == 'guard'
        assert updated['guard']['model'] == config['guard']['model']
        return fake

    with running_server(settings=settings, model_factory=factory) as (_, base):
        for route in ('/', '/api/health', '/api/info', '/api/env-card', '/api/model/status'):
            with urlopen(base + route) as response:
                assert response.status == 200
        code, error = send(base, {'text': 'hello'})
        assert code == 422 and 'tokenizer_config.json' in error['detail']
        assert guard.process is None
        state = snapshot(broken)
        state['models']['guard']['path'] = config['guard']['model']
        assert send(base, state, endpoint='/api/config')[0] == 422
        state['guard_only'] = True
        code, result = send(base, state, endpoint='/api/config')
        assert code == 200 and result['config']['models']['target']['path'] == broken['qwen']['model']
        assert send(base, {'text': 'hello'})[0] == 200
        assert send(base, {'stage': 'output', 'text': 'hello', 'response': 'hi'})[0] == 200
        assert [call[0] for call in fake.calls] == ['input', 'output']
