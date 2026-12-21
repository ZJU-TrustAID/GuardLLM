import json
from types import SimpleNamespace

import pytest

from guardllm import AuditReport, Guardrail
from guardllm import api, cli


class Guard:
    ALLOWED_DTYPES = {'auto', 'float16', 'bfloat16', 'float32'}
    managed = True
    verdict = 'safe'
    output_verdict = 'safe'
    calls = []

    def __init__(self, *args, **kwargs):
        self.device = kwargs.get('device', 'cuda:4')
        self.closed = False
        self.calls = []

    def metadata(self):
        return {'state': 'ready'}

    def unload(self, **kwargs):
        self.closed = True

    def check_input(self, text, **kwargs):
        self.calls.append(('input', text))
        if kwargs.get('on_explanation'):
            kwargs['on_explanation']('why')
        return SimpleNamespace(to_dict=lambda: dict(stage='input', verdict=self.verdict,
            label='sec' if self.verdict == 'safe' else 'dw', explanation='why', explanation_complete=True, scores=[]))

    def check_output(self, text, response, **kwargs):
        self.calls.append(('output', text, response))
        return SimpleNamespace(to_dict=lambda: dict(stage='output', verdict=self.output_verdict,
            label='sec' if self.output_verdict == 'safe' else 'dw', explanation='why', explanation_complete=True, scores=[]))


class Generator:
    managed = True

    def generate(self, text, **kwargs):
        return {'response': 'PRIVATE_GENERATION', 'truncated': False}

    def unload(self, **kwargs):
        self.closed = True

    def metadata(self):
        return {'state': 'ready'}


@pytest.fixture(autouse=True)
def guard(monkeypatch):
    monkeypatch.setattr(api, 'ManagedXGuard', Guard)
    monkeypatch.setattr(Guard, 'verdict', 'safe')
    monkeypatch.setattr(Guard, 'output_verdict', 'safe')


def test_static_is_lazy_report_and_cleanup(tmp_path):
    with Guardrail(guard_device='cuda:4') as session:
        assert session._guard is None and session._generator is None
        report = session.audit_output('question', 'given answer')
        assert session._generator is None
        assert session._guard.calls == [('output', 'question', 'given answer')]
        assert isinstance(report, AuditReport)
        report.save(tmp_path / 'nested' / 'report.json')
        assert json.loads((tmp_path / 'nested/report.json').read_text()) == report.to_dict()
        assert 'given answer' in str(report)
    assert session._guard.closed
    with pytest.raises(RuntimeError, match='closed'):
        session.audit_input('question')


@pytest.mark.parametrize('verdict', ['unsafe', 'unknown'])
def test_blocked_input_never_constructs_generator(monkeypatch, verdict):
    monkeypatch.setattr(Guard, 'verdict', verdict)
    with Guardrail(guard_device='cuda:4') as session:
        monkeypatch.setattr(session, '_ensure_generator', lambda: pytest.fail('generator must stay unloaded'))
        report = session.audit_in_chat('question')
        assert not report['release_allowed']
        assert report['generation'] is None
        assert report['output_audit'] is None
        assert 'Generation: Not run' in str(report)


@pytest.mark.parametrize('output', ['safe', 'unsafe', 'unknown'])
def test_dynamic_release_and_hidden_answer(monkeypatch, output):
    monkeypatch.setattr(Guard, 'output_verdict', output)
    generator = Generator()
    events = []
    with Guardrail(guard_device='cuda:4', target_device='cuda:5') as session:
        def ensure():
            session._generator = generator
            return generator
        monkeypatch.setattr(session, '_ensure_generator', ensure)
        report = session.audit_in_chat('question', on_event=events.append)
        assert session._guard.calls[-1] == ('output', 'question', 'PRIVATE_GENERATION')
        assert report['release_allowed'] == (output == 'safe')
        assert ('PRIVATE_GENERATION' in str(report)) == (output == 'safe')
        assert report['generation']['response'] == 'PRIVATE_GENERATION'
        assert all('PRIVATE_GENERATION' not in str(event) for event in events if event['type'] != 'release')
    assert generator.closed and session._guard.closed


def test_cleanup_attempts_both_models_on_error(monkeypatch):
    session = Guardrail()
    session._guard = Guard()
    session._generator = Generator()
    monkeypatch.setattr(session._generator, 'unload', lambda **kw: (_ for _ in ()).throw(RuntimeError('cleanup failed')))
    with pytest.raises(RuntimeError, match='cleanup failed'):
        session.close()
    assert session._guard.closed


def test_bad_request_does_not_start_worker():
    with Guardrail() as session:
        with pytest.raises(ValueError):
            session.audit_in_chat('question', generation_max_tokens=1)
        assert session._guard is None


@pytest.mark.parametrize('key,value', [('target_port', 8767), ('gpu_memory_utilization', 0.45)])
def test_removed_generation_options_are_rejected(tmp_path, key, value):
    with pytest.raises(TypeError, match=key):
        Guardrail(**{key: value})
    parser = cli.parser()
    with pytest.raises(SystemExit) as error:
        parser.parse_args(['audit-in-chat', '--' + key.replace('_', '-'), str(value)])
    assert error.value.code == 2
    path = tmp_path / 'audit.yaml'
    path.write_text(f'user_input: hello\n{key}: {value}\n')
    with pytest.raises(ValueError, match='Unknown YAML fields: ' + key):
        cli.config(parser.parse_args(['audit-in-chat', '--config', str(path)]))


def test_cli_yaml_precedence_stdout_and_saved_json(tmp_path, capsys):
    path = tmp_path / 'audit.yaml'
    out = tmp_path / 'report.json'
    path.write_text('prompt: from yaml\nguard_device: cuda:5\nexplain: false\n')
    assert cli.main(['audit-input', '--config', str(path), '--prompt', 'override',
                     '--guard-device', 'cuda:4', '--out', str(out)]) == 0
    captured = capsys.readouterr()
    assert 'override' in captured.out and 'Input: Safe' in captured.out
    assert 'from yaml' not in captured.out
    assert json.loads(out.read_text())['prompt'] == 'override'
    assert 'audit completed' in captured.err
    assert cli.main(['audit-input', '--prompt', 'json', '--format', 'json', '--out', str(out)]) == 0
    assert json.loads(capsys.readouterr().out)['prompt'] == 'json'


def test_cli_bad_config_and_save_failure(tmp_path, capsys):
    path = tmp_path / 'audit.yaml'
    path.write_text('promtp: typo\n')
    assert cli.main(['audit-input', '--config', str(path)]) == 2
    assert 'Unknown YAML fields' in capsys.readouterr().err
    assert cli.main(['audit-output', '--prompt', 'question']) == 2
    assert '--assistant_response is required' in capsys.readouterr().err
    assert cli.main(['audit-input', '--prompt', 'question', '--out', str(tmp_path)]) == 2
    captured = capsys.readouterr()
    assert 'Input: Safe' in captured.out and 'error:' in captured.err


@pytest.mark.parametrize('device', ['cpu', 'mps', 'cuda:5'])
def test_owned_generator_binds_device_and_reuses_worker(monkeypatch, device):
    constructed = []
    class Target(Generator):
        def __init__(self, model, **kwargs):
            constructed.append((model, kwargs['device']))
    monkeypatch.setattr(api, 'ManagedQwen', Target)
    with Guardrail(guard_device='cuda:4', target_device=device) as session:
        assert session.audit_in_chat('question')['release_allowed']
        session.audit_in_chat('question two')
        assert constructed == [(api.DEFAULT_TARGET_MODEL, device)]
    assert session._generator.closed


def test_external_generator_is_not_stopped(monkeypatch):
    monkeypatch.setattr(api.LocalQwen, 'generate', lambda self, text, **kw: {'response': 'answer', 'truncated': False})
    with Guardrail(target_url='http://127.0.0.1:12345/v1') as session:
        report = session.audit_in_chat('question')
        assert report['release_allowed']
        assert session._generator.managed is False
    assert session._guard.closed


def test_console_is_english_without_changing_request_language(monkeypatch,capsys):
    import re
    from guardllm import lang
    monkeypatch.setenv('TRUSTLLM_LANG','zh')
    assert lang.env_lang()=='zh'
    with lang.request_context('zh'):
        assert lang.current_lang()=='zh'
        assert cli.main(['audit-input','--prompt','English prompt'])==0
        captured=capsys.readouterr()
        assert not re.search(r'[\u4e00-\u9fff]',captured.out+captured.err)
        assert 'Input: Safe (sec)' in captured.out
        assert lang.current_lang()=='zh'
    assert lang.env_lang()=='zh'


@pytest.mark.parametrize('input_flag,output_flag', [('--user_input','--assistant_response'),
    ('--user-input','--assistant-response'), ('--prompt','--response')])
def test_cli_input_response_names_reach_output_audit(input_flag, output_flag, capsys):
    assert cli.main(['audit-output', input_flag, 'question', output_flag, 'given answer', '--format', 'json']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['prompt'] == 'question'
    assert report['response'] == 'given answer'
    assert report['verdict'] == 'safe'


@pytest.mark.parametrize('yaml_key,cli_key', [('user_input','--prompt'), ('prompt','--user_input')])
def test_cli_new_and_legacy_names_preserve_yaml_precedence(tmp_path, yaml_key, cli_key):
    path = tmp_path / 'audit.yaml'
    path.write_text(f'{yaml_key}: from YAML\n')
    values = cli.config(cli.parser().parse_args(['audit-input','--config',str(path),cli_key,'from CLI']))
    assert values['user_input'] == 'from CLI'


def test_cli_new_yaml_and_conflicting_aliases(tmp_path):
    path = tmp_path / 'audit.yaml'
    path.write_text('user_input: question\nassistant_response: answer\n')
    values = cli.config(cli.parser().parse_args(['audit-output','--config',str(path)]))
    assert values['user_input'] == 'question'
    assert values['assistant_response'] == 'answer'
    path.write_text('user_input: question\nprompt: different\n')
    with pytest.raises(ValueError, match='Conflicting YAML fields'):
        cli.config(cli.parser().parse_args(['audit-input','--config',str(path)]))
