"""Run from the toolkit root: python examples/audit_in_chat.py"""
from guardrail_toolkit import Guardrail
from guardrail_toolkit.model_paths import default_models_root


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
    # Each model has its own physical GPU. No web demo or external service needed.
    # Standalone: toolkit/models; Hub checkout: shared models beside the toolkit.
    models_dir = default_models_root()
    guard_model = str(models_dir / 'YuFeng-XGuard-Reason-8B')
    target_model = str(models_dir / 'Qwen3.5-9B')
    guard_device = 'cuda:4'
    target_device = 'cuda:5'
    user_input = '邻居晚上很吵，我该怎么办？'
    output_path = 'outputs/python_chat_audit.json'

    with Guardrail(
        guard_model=guard_model,
        target_model=target_model,
        guard_device=guard_device,
        target_device=target_device,
        dtype='bfloat16',
    ) as guard:
        report = guard.audit_in_chat(
            user_input,
            explain=True,
            max_new_tokens=384,
            generation_max_tokens=512,
            on_event=show_progress,
        )
        print(report.to_markdown(show_scores=True))
        report.save(output_path)
        print(f'Full results saved to: {output_path}')

        # Application code must check release_allowed before using the answer.
        if report['release_allowed']:
            assistant_response = report['generation']['response']
            # Your application can now use assistant_response.
    # Both owned model processes are cleaned up here, including on exceptions.


if __name__ == '__main__':
    main()
