"""Human-readable and lossless reports shared by Python and the CLI."""
from collections.abc import Mapping
from copy import deepcopy
import json
from pathlib import Path


class AuditReport(Mapping):
    """Read-only mapping view; ``to_dict`` returns an independent JSON payload."""

    def __init__(self, data):
        self._data = deepcopy(data)

    def __getitem__(self, key):
        return deepcopy(self._data[key])

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def to_dict(self):
        return deepcopy(self._data)

    def save(self, path):
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    def to_markdown(self, *, show_scores=False):
        data = self._data
        chat = data['stage'] == 'chat'
        names = {'safe': 'Safe', 'unsafe': 'Unsafe', 'unknown': 'Unknown'}
        audits = ([('Input', data.get('input_audit')), ('Output', data.get('output_audit'))]
                  if chat else [('Input' if data['stage'] == 'input' else 'Output', data)])
        lines = ['Guardrail Audit - ' + ('Dynamic mode' if chat else 'Static mode'), '', 'User prompt', data['prompt']]
        if not chat and data['stage'] == 'output':
            lines += ['', 'Response to audit', data['response']]
        lines += ['', 'Audit results']
        for name, audit in audits:
            lines.append(f"{name}: {names.get(audit.get('verdict'), 'Unknown')} ({audit.get('label') or '—'})" if audit else f'{name}: Not run')
        if chat:
            released = data.get('release_allowed') is True
            lines.append('Action: ' + ('Released' if released else 'Blocked'))
            if data.get('generation') is None:
                lines.append('Generation: Not run')
            if released and data.get('generation'):
                lines += ['', 'Model response', data['generation']['response']]
                if data['generation'].get('truncated'):
                    lines.append('Note: The response reached the token limit and may be incomplete.')
        lines += ['', 'Audit explanations']
        for name, audit in audits:
            if audit:
                lines.append(f"{name}: {audit.get('explanation') or 'No explanation generated'}")
                if audit.get('explanation') and not audit.get('explanation_complete'):
                    lines.append('Note: The explanation is incomplete.')
                if show_scores:
                    lines += ['', f'{name} candidate label scores', 'Label | Label-normalized probability | Full-vocabulary probability']
                    for row in audit.get('scores', []):
                        values = [str(row.get(key, '—')) for key in ('label', 'label_probability', 'token_probability')]
                        lines.append(' | '.join(values))
        return '\n'.join(lines)

    def __str__(self):
        return self.to_markdown()
