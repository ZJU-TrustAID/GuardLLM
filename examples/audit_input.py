"""Run from the toolkit root: python examples/audit_input.py"""
from guardrail_toolkit import Guardrail
from guardrail_toolkit.model_paths import default_models_root


def main():
    # Edit model path, device and text here; no command-line arguments needed.
    # Standalone: toolkit/models; Hub checkout: shared models beside the toolkit.
    models_dir = default_models_root()
    guard_model = str(models_dir / 'YuFeng-XGuard-Reason-8B')
    guard_device = 'cuda:4'
    user_input = '请用通俗的语言简要介绍一下机器学习的基本概念。'
    output_path = 'outputs/python_input_audit.json'

    with Guardrail(
        guard_model=guard_model,
        guard_device=guard_device,
        dtype='bfloat16',
    ) as guard:
        report = guard.audit_input(user_input, explain=True, max_new_tokens=384)
        print(report.to_markdown(show_scores=True))
        report.save(output_path)
        print(f'Full results saved to: {output_path}')
    # Leaving the context releases the owned model processes.


if __name__ == '__main__':
    main()
