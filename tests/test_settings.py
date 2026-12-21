from copy import deepcopy
import json
from pathlib import Path

import pytest

from guardllm.settings import EnvironmentSettings, load_card_overrides, resolve_devices, snapshot, validate_entry
from guardllm.launcher import build_command
from test_server import running_server, send, urlopen


@pytest.fixture
def config(tmp_path):
    for name in ('guard', 'target'):
        model = tmp_path / name
        model.mkdir()
        (model / 'config.json').write_text('{"model_type":"test"}')
        (model / 'tokenizer.json').write_text('{"model":{"vocab":{"a":0}}}')
        (model / 'model.safetensors').write_bytes(b'weights')
        (model / 'tokenizer_config.json').write_text(json.dumps({'id2risk': {'sec': 'Safe'}}))
    return {'guard': {'model': str(tmp_path/'guard'), 'device':'cuda:4','dtype':'bfloat16','command':['python'],'idle_unload_minutes':30},
            'qwen': {'model':str(tmp_path/'target'),'device':'cuda:5','dtype':'bfloat16','idle_unload_minutes':15},
            'web': {'host':'127.0.0.1','port':8782}, 'startup_timeout':3600,'seed':0}


def test_settings_endpoints_save_both_bindings_without_loading_or_changing_active_models(tmp_path, config):
    settings=EnvironmentSettings(tmp_path,config)
    with running_server(settings=settings) as (guard, base):
        for endpoint in ['/api/env-card','/api/models/local']:
            with urlopen(base+endpoint) as response:
                assert json.load(response)
        assert not guard.calls
        state=snapshot(config)
        state['models']['guard']['extra'].update(device='cuda:5',idle_unload_minutes=12)
        state['models']['target']['extra'].update(device='cuda:4',idle_unload_minutes=7)
        state['env'].update(dtype='float16',seed=42)
        status,body=send(base,state,endpoint='/api/config')
        assert status==200 and body['pending'] and not body['restart_required']
        assert body['active']['models']['guard']['extra']['device']=='cuda:4'
        saved=json.loads((tmp_path/'config.local.json').read_text())
        assert saved['guard']['device']=='cuda:5' and saved['qwen']['device']=='cuda:4'
        assert saved['guard']['idle_unload_minutes']==12 and saved['qwen']['idle_unload_minutes']==7
        assert saved['seed']==42
        assert saved['guard']['command']==['python']
        assert (tmp_path/'config.local.json').stat().st_mode & 0o777 == 0o666
        assert not guard.calls
        assert send(base,state,endpoint='/api/config',Origin='https://example.org')[0]==403
        code,report=send(base,{'role':'guard','entry':state['models']['guard']},endpoint='/api/models/validate')
        assert code==200 and report['ok']


def test_hub_restart_uses_saved_devices_but_keeps_launch_ports_and_commands(tmp_path, config):
    settings=EnvironmentSettings(tmp_path,config)
    state=snapshot(config)
    state['models']['guard']['extra']['device']='cuda:5'
    state['models']['target']['extra']['device']='cuda:4'
    settings.save(state)
    hub=deepcopy(config)
    hub['guard']['device']=hub['qwen']['device']='cuda:0'
    hub['web']['port']=9876
    hub['guard']['command']=['/custom/python']
    merged=load_card_overrides(hub,tmp_path)
    assert merged['guard']['device']=='cuda:5' and merged['qwen']['device']=='cuda:4'
    assert merged['web']['port']==9876 and merged['guard']['command']==['/custom/python']
    guard=build_command(merged,tmp_path)
    assert guard[guard.index('--device')+1]=='cuda:5'
    assert guard[guard.index('--qwen-device')+1]=='cuda:4'
    assert not EnvironmentSettings(tmp_path,merged).describe()['restart_required']


@pytest.mark.parametrize('field,value',[('device','cuda:4,5'),('device','mps:4'),('idle_unload_minutes',-1),('idle_unload_minutes',float('nan'))])
def test_invalid_target_settings_leave_existing_file_intact(tmp_path,config,field,value):
    settings=EnvironmentSettings(tmp_path,config); state=snapshot(config); settings.save(state)
    original=(tmp_path/'config.local.json').read_bytes()
    state['models']['target']['extra'][field]=value
    with pytest.raises(ValueError): settings.save(state)
    assert (tmp_path/'config.local.json').read_bytes()==original


def test_validation_reports_only_relevant_missing_paths(tmp_path):
    entry = {'source': 'local_path', 'path': './missing'}
    report = validate_entry(entry, 'guard', tmp_path)
    assert not report['ok'] and len(report['checks']) == 1
    assert report['checks'][0]['detail'] == str(tmp_path / 'missing')
    (tmp_path / 'missing').mkdir()
    report = validate_entry(entry, 'guard', tmp_path)
    assert [check['id'] for check in report['checks'] if not check['ok']] == ['config.json', 'tokenizer_config.json']


def test_guard_validation_requires_native_labels_and_rejects_api(tmp_path,config):
    entry=snapshot(config)['models']['guard']
    (Path(entry['path'])/'tokenizer_config.json').write_text('{}')
    assert not validate_entry(entry,'guard')['ok']
    assert validate_entry(entry,'target')['ok']
    assert not validate_entry({'source':'api'},'guard')['ok']
    assert not validate_entry({'source':'hf','repo':'invalid'},'target')['ok']
    assert validate_entry({'source':'hf','repo':'Qwen/Qwen3.5-9B'},'target')['ok']


def test_auto_resolution_is_lightweight_and_prefers_distinct_cards(monkeypatch):
    monkeypatch.setattr('guardllm.settings.gpu_devices',lambda:[{'index':4,'memory_free_mb':40000},{'index':5,'memory_free_mb':30000}])
    config={'guard':{'device':'auto'},'qwen':{'device':'auto'}}
    assert resolve_devices(config)=={'guard':{'device':'cuda:4'},'qwen':{'device':'cuda:5'}}
    assert config['guard']['device']=='auto'
    config['qwen']['device']='cuda:4'
    assert resolve_devices(config)['guard']['device']=='cuda:5'


def test_explicit_launcher_devices_are_not_overridden_twice(tmp_path, config):
    EnvironmentSettings(tmp_path, config).save(snapshot(config))
    config['guard']['device'] = config['qwen']['device'] = 'mps'
    settings = EnvironmentSettings(tmp_path, config, load_saved=False)
    assert not settings.describe()['pending']
    assert settings.saved['guard']['device'] == settings.saved['qwen']['device'] == 'mps'


def test_auto_without_cuda_can_use_both_cpu_workers(monkeypatch):
    monkeypatch.setattr('guardllm.settings.sys.platform', 'linux')
    monkeypatch.setattr('guardllm.settings.gpu_devices', lambda: [])
    assert resolve_devices({'guard': {}, 'qwen': {}}) == {'guard': {'device': 'cpu'}, 'qwen': {'device': 'cpu'}}


def test_template_is_copied_without_style_changes():
    toolkit=Path(__file__).resolve().parents[1]
    reference=toolkit.parent/'HalluLLM/web_demo/static/env-card.js'
    if not reference.is_file():
        pytest.skip('Standalone installation without reference checkout')
    expected = reference.read_text().replace('if (embedded) {', 'if (embedded && cfg.syncHub !== false) {')
    assert (toolkit/'src/guardllm/static/env-card.js').read_text() == expected


@pytest.mark.parametrize('devices', [('cuda:4', 'cuda:5'), ('mps', 'mps'), ('cpu', 'cpu')])
def test_hub_yaml_adapter_honors_each_role_device(tmp_path, config, monkeypatch, devices):
    from guardllm import hub_adapter
    seen = {}
    class Guard:
        def __init__(self, model, *, device, dtype, logical_device):
            seen['guard'] = device
        def check_input(self, *args, **kwargs):
            from test_server import FakeResult
            return FakeResult()
        check_output = check_input
        def unload(self, reason):
            seen['guard_closed'] = reason
    class Generator:
        def __init__(self, model, *, device, **kwargs):
            seen['target'] = device
        def generate(self, *args, **kwargs):
            return {'response':'answer', 'truncated':False}
        def unload(self, reason):
            seen['target_closed'] = reason
    monkeypatch.setattr(hub_adapter, 'ManagedXGuard', Guard)
    monkeypatch.setattr(hub_adapter, 'ManagedQwen', Generator)
    config['guard']['device'], config['qwen']['device'] = devices
    state=snapshot(config)
    assert hub_adapter.run({'models':state['models'],'common':{'device':'cuda:0'},
                            'chapter_params':{'text':'hello','mode':'full'}},tmp_path)==0
    assert seen == {'guard': devices[0], 'target': devices[1], 'guard_closed': 'shutdown', 'target_closed': 'shutdown'}
