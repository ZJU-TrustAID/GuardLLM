"""Standalone audit commands; stdout is the report and stderr is progress."""
import argparse
import json
import os
from pathlib import Path
import sys
from threading import Lock

from .api import Guardrail
from .model_source import resolve_model_source, resolve_local_path
from .lang import english_terminal
from . import __version__

TASKS = ('audit-input', 'audit-output', 'audit-in-chat')
DEFAULTS = dict(guard_model='Alibaba-AAIG/YuFeng-XGuard-Reason-8B',
    target_model='Qwen/Qwen3.5-9B', guard_device='auto', target_device='auto',
    dtype='auto', seed=0, max_input_tokens=8192, max_new_tokens=384,
    generation_max_tokens=512, explain=True, gpu_memory_utilization=.45,
    startup_timeout=3600, show_scores=False, format='markdown', color='auto')
API_KEYS = ('guard_model', 'target_model', 'guard_device', 'target_device', 'dtype',
    'seed', 'max_input_tokens', 'target_url', 'target_served_name', 'target_port',
    'gpu_memory_utilization', 'startup_timeout')


def parser():
    root = argparse.ArgumentParser(prog='guardrail', description='YuFeng XGuard static and dynamic safety audits')
    root.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    tasks = root.add_subparsers(dest='task', required=True)
    for name in TASKS:
        p = tasks.add_parser(name, argument_default=argparse.SUPPRESS)
        p.add_argument('--user_input', '--user-input', '--prompt', dest='user_input', help='User input to audit or send to the generation model')
        p.add_argument('--assistant_response', '--assistant-response', '--response', dest='assistant_response', help='Existing assistant response to audit (audit-output only)')
        for key in ('config', 'guard_model', 'target_model',
                    'guard_device', 'target_device', 'policy', 'target_url', 'target_served_name', 'out'):
            p.add_argument('--' + key.replace('_', '-'))
        for key in ('seed', 'max_input_tokens', 'max_new_tokens', 'generation_max_tokens', 'target_port'):
            p.add_argument('--' + key.replace('_', '-'), type=int)
        for key in ('gpu_memory_utilization', 'startup_timeout'):
            p.add_argument('--' + key.replace('_', '-'), type=float)
        p.add_argument('--dtype', choices=['auto', 'float16', 'bfloat16', 'float32'])
        p.add_argument('--explain', action=argparse.BooleanOptionalAction)
        p.add_argument('--show-scores', action=argparse.BooleanOptionalAction)
        p.add_argument('--format', choices=['markdown', 'json'])
        p.add_argument('--color', choices=['auto', 'always', 'never'])
    return root


def config(args):
    supplied = vars(args).copy()
    path = supplied.pop('config', None)
    saved = {}
    if path:
        import yaml
        config_path = Path(path).expanduser().resolve()
        saved = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        if not isinstance(saved, dict):
            raise ValueError('YAML must contain a mapping')
        allowed = set(DEFAULTS) | set(API_KEYS) | {'task', 'user_input', 'assistant_response', 'prompt', 'response', 'policy', 'out'}
        unknown = set(saved) - allowed
        if unknown:
            raise ValueError('Unknown YAML fields: ' + ', '.join(sorted(unknown)))
        if saved.get('task', supplied['task']) != supplied['task']:
            raise ValueError('YAML task conflicts with the selected command')
        for key in ('guard_model', 'target_model'):
            if key in saved and key not in supplied:
                saved[key] = resolve_model_source(saved[key], config_path.parent)
        if saved.get('out') and 'out' not in supplied:
            saved['out'] = str(resolve_local_path(saved['out'], config_path.parent))
    for legacy, current in [('prompt', 'user_input'), ('response', 'assistant_response')]:
        if legacy in saved:
            if current in saved and saved[current] != saved[legacy]:
                raise ValueError(f'Conflicting YAML fields: {current} and {legacy}')
            saved[current] = saved.pop(legacy)
    values = {**DEFAULTS, **saved, **supplied}
    for key in ('user_input',):
        if not isinstance(values.get(key), str) or not values[key].strip():
            raise ValueError('--user_input is required')
    if values['task'] == 'audit-output':
        if not isinstance(values.get('assistant_response'), str) or not values['assistant_response'].strip():
            raise ValueError('--assistant_response is required for audit-output')
    elif values.get('assistant_response') is not None:
        raise ValueError('--assistant_response is only supported by audit-output')
    for key in ('explain', 'show_scores'):
        if type(values[key]) is not bool:
            raise ValueError(f'{key} must be a YAML boolean')
    if values['format'] not in ('markdown', 'json') or values['color'] not in ('auto', 'always', 'never'):
        raise ValueError('Invalid format or color')
    if values.get('out') and path and Path(values['out']).expanduser().resolve() == Path(path).expanduser().resolve():
        raise ValueError('--out must not overwrite the YAML configuration')
    return values


class Progress:
    def __init__(self, stream):
        self.stream = stream
        self.lock = Lock()
        self.last = None

    def __call__(self, event):
        text = None
        phases = {'input_audit': 'Auditing input with the guardrail model...', 'generation': 'Generating a response...',
                  'output_audit': 'Auditing output with the guardrail model...'}
        if event['type'] == 'start':
            text = phases.get(event.get('stage'))
        elif event['type'] == 'model_status':
            for role, model in event['models'].items():
                state = (model or {}).get('state')
                if state in ('downloading', 'loading'):
                    text = ('Downloading ' if state == 'downloading' else 'Loading ') + ('guardrail model...' if role == 'guard' else 'generation model...')
                    break
        elif event['type'] in ('explanation', 'progress'):
            text = phases.get(event.get('stage'))
        elif event['type'] == 'complete' and event.get('audit'):
            text = ('Input' if event['stage'] == 'input_audit' else 'Output') + ' audit completed'
        if text:
            with self.lock:
                if text != self.last:
                    print(text, file=self.stream, flush=True)
                    self.last = text


@english_terminal
def main(argv=None):
    args = parser().parse_args(argv)
    try:
        values = config(args)
        with Guardrail(**{key: values[key] for key in API_KEYS if key in values}) as guard:
            options = {key: values[key] for key in ('explain', 'max_new_tokens')}
            options.update(policy=values.get('policy'), on_event=Progress(sys.stderr))
            if values['task'] == 'audit-input':
                report = guard.audit_input(values['user_input'], **options)
            elif values['task'] == 'audit-output':
                report = guard.audit_output(values['user_input'], values['assistant_response'], **options)
            else:
                report = guard.audit_in_chat(values['user_input'], generation_max_tokens=values['generation_max_tokens'], **options)
        if values['format'] == 'json':
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        else:
            text = report.to_markdown(show_scores=values['show_scores'])
            color = values['color'] == 'always' or (values['color'] == 'auto' and sys.stdout.isatty() and 'NO_COLOR' not in os.environ)
            if color:
                text = '\n'.join(('\033[31m' + line + '\033[0m' if ': Unsafe (' in line else
                                  '\033[32m' + line + '\033[0m' if ': Safe (' in line else
                                  '\033[33m' + line + '\033[0m' if ': Unknown (' in line else line) for line in text.splitlines())
            print(text)
        if values.get('out'):
            report.save(values['out'])
            print('Full results saved to: ' + str(values['out']), file=sys.stderr if values['format'] == 'json' else sys.stdout)
        return 0
    except KeyboardInterrupt:
        print('Audit interrupted.', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
