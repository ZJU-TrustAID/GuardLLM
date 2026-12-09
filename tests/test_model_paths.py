"""Offline shared-snapshot and loading-entry-point regressions."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from guardrail_toolkit import model_paths as paths
from guardrail_toolkit.model import XGuard
from guardrail_toolkit.generation import ManagedQwen
from guardrail_toolkit.vllm_process import VllmProcess
from guardrail_toolkit.settings import EnvironmentSettings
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
def test_vllm_receives_local_path_before_process_start(tmp_path,downloads,monkeypatch,existing):
    import guardrail_toolkit.vllm_process as module
    target=checkpoint(tmp_path/'models/Target') if existing else tmp_path/'models/Org/Target'
    process=VllmProcess('served-alias',8999,.4,device='cuda:4',command=['python','-m','vllm','serve','Org/Target','--port','8999'])
    assert not downloads
    def start(command,**kwargs):
        assert command[command.index('serve')+1]==str(target)
        assert paths.is_complete(target)
        assert kwargs['env']['CUDA_VISIBLE_DEVICES']=='4'
        return SimpleNamespace(pid=987654,poll=lambda:None)
    monkeypatch.setattr(module.subprocess,'Popen',start);monkeypatch.setattr(process,'_ready',lambda:True)
    process.start()
    assert len(downloads)==(0 if existing else 1)
    if not existing:assert downloads[0]['local_dir']==str(target)


def test_progress_is_serializable_without_loading(tmp_path,downloads):
    guard=XGuard('Org/Guard');guard.state='loading';guard.load_progress('download',received=123,total=456,target=tmp_path)
    assert guard.metadata()['state']=='downloading'
    assert json.loads(json.dumps(guard.metadata()))['progress']['target']==str(tmp_path)
    process=VllmProcess('Org/Target',8999,.4,command=['vllm','serve','Org/Target'])
    qwen=ManagedQwen(process);qwen.state='loading';process.load_progress('download',received=5,target=tmp_path)
    assert qwen.metadata()['state']=='downloading' and not downloads


def test_endpoint_override_and_integrated_root(tmp_path,monkeypatch):
    import os
    monkeypatch.delenv('HF_ENDPOINT',raising=False);paths.use_default_hf_endpoint()
    assert os.environ['HF_ENDPOINT']=='https://hf-mirror.com'
    monkeypatch.setenv('HF_ENDPOINT','https://custom.invalid');paths.use_default_hf_endpoint()
    assert os.environ['HF_ENDPOINT']=='https://custom.invalid'
    package=tmp_path/'guardrail_toolkit'
    assert paths.default_models_root(package)==package/'models'
    (tmp_path/'hub').mkdir()
    assert paths.default_models_root(package)==tmp_path/'models'
