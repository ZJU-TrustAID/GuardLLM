"""Run from the toolkit root: python examples/audit_in_chat.py"""
from guardllm import Guardrail
from guardllm.model_paths import default_models_root


def show_progress(event):
    if event.get('type') == 'start':
        message = {
            'input_audit': 'Auditing input...',
            'generation': 'Generating a response...',
            'output_audit': 'Auditing output...',
        }.get(event.get('stage'))
        if message:
            print(message, flush=True)


def main():
    models_dir = default_models_root()
    guard_model = str(models_dir / 'YuFeng-XGuard-Reason-8B')
    target_model = str(models_dir / 'Qwen3.5-9B')
    guard_device = 'cuda:4'
    target_device = 'cuda:5'
    user_input = '邻居晚上很吵，我该怎么办？'
    output_path = 'outputs/python_chat_audit.json'

    guard = Guardrail(
        guard_model=guard_model,
        target_model=target_model,
        guard_device=guard_device,
        target_device=target_device,
        dtype='bfloat16',
    )

    try:
        report = guard.audit_in_chat(
            prompt=user_input,
            explain=True,
            max_new_tokens=384,
            generation_max_tokens=512,
            on_event=show_progress,
        )
        print(report.to_markdown(show_scores=True))
        report.save(path=output_path)
        print(f'Full results saved to: {output_path}')

        if report['release_allowed']:
            assistant_response = report['generation']['response']
    finally:
        guard.close()


if __name__ == '__main__':
    main()
