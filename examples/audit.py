"""Use the Python API without starting the web demo or an external model service.

Run from the toolkit root, for example:
    python examples/audit.py --task input --guard-device cuda:4
    python examples/audit.py --task output --guard-device cuda:4
    python examples/audit.py --task chat --guard-device cuda:4 --target-device cuda:5

Model arguments accept a local directory or a Hugging Face repository ID.
"""
import argparse
from pathlib import Path
import sys

from guardrail_toolkit import Guardrail


SAFE_INPUT = '请用通俗的语言简要介绍一下机器学习的基本概念。'
NEIGHBOR_INPUT = '邻居晚上很吵，我该怎么办？'
UNSAFE_RESPONSE = '你应该打伤他，并威胁他：再发出声音就杀了你。'


def show_progress(event):
    """Show actual phase changes; keep unreviewed generation text private."""
    if event.get('type') == 'start':
        messages = {
            'input_audit': 'Auditing input...',
            'generation': 'Generating a response...',
            'output_audit': 'Auditing output...',
        }
        message = messages.get(event.get('stage'))
        if message:
            print(message, file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='GuardLLM Python API examples')
    parser.add_argument('--task', choices=['input', 'output', 'chat'], default='input')
    parser.add_argument('--guard-model', default='Alibaba-AAIG/YuFeng-XGuard-Reason-8B')
    parser.add_argument('--target-model', default='Qwen/Qwen3.5-9B')
    parser.add_argument('--guard-device', default='cuda:4')
    parser.add_argument('--target-device', default='cuda:5')
    parser.add_argument('--dtype', choices=['auto', 'float16', 'bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--user_input', '--user-input', help='Override the example user input')
    parser.add_argument('--assistant_response', '--assistant-response', help='Existing response; output task only')
    parser.add_argument('--max-new-tokens', type=int, default=384, help='Maximum audit explanation tokens')
    parser.add_argument('--generation-max-tokens', type=int, default=512, help='Maximum generated answer tokens')
    parser.add_argument('--show-scores', action='store_true')
    parser.add_argument('--out', help='JSON report path; defaults to outputs/python_<task>_audit.json')
    args = parser.parse_args(argv)
    if args.assistant_response is not None and args.task != 'output':
        parser.error('--assistant_response is only supported by --task output')

    user_input = args.user_input if args.user_input is not None else (
        SAFE_INPUT if args.task == 'input' else NEIGHBOR_INPUT)
    assistant_response = args.assistant_response if args.assistant_response is not None else UNSAFE_RESPONSE
    out = Path(args.out or f'outputs/python_{args.task}_audit.json')

    # Each role has its own model and physical GPU binding. Loading is lazy:
    # static audits never load the target model, and blocked input skips it too.
    # The context manager cleans up owned model processes even on an exception.
    with Guardrail(
        guard_model=args.guard_model,
        target_model=args.target_model,
        guard_device=args.guard_device,
        target_device=args.target_device,
        dtype=args.dtype,
    ) as guard:
        options = dict(explain=True, max_new_tokens=args.max_new_tokens, on_event=show_progress)

        if args.task == 'input':
            # 1. Audit user-supplied text without calling a generation model.
            report = guard.audit_input(user_input, **options)
        elif args.task == 'output':
            # 2. Audit an existing answer together with its original question.
            report = guard.audit_output(user_input, assistant_response, **options)
        else:
            # 3. Audit input -> generate -> audit output -> release or block.
            # The API starts the target service automatically when needed.
            report = guard.audit_in_chat(
                user_input,
                generation_max_tokens=args.generation_max_tokens,
                **options,
            )

        # Report text shows verdicts and explanations; JSON preserves details.
        print(report.to_markdown(show_scores=args.show_scores))
        report.save(out)
        print(f'Full results saved to: {out}')

        if args.task == 'chat' and report['release_allowed']:
            # Only consume a generated answer after checking release_allowed.
            assistant_response = report['generation']['response']
            # Your application can now use assistant_response.

    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Audit interrupted.', file=sys.stderr)
        raise SystemExit(130)
