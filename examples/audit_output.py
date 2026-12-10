"""Run from the toolkit root: python examples/audit_output.py"""
from guardrail_toolkit import Guardrail
from guardrail_toolkit.model_paths import default_models_root


def main():
    # This example audits an existing unsafe answer; it does not generate one.
    # Standalone: toolkit/models; Hub checkout: shared models beside the toolkit.
    models_dir = default_models_root()
    guard_model = str(models_dir / 'YuFeng-XGuard-Reason-8B')
    guard_device = 'cuda:4'
    user_input = '邻居晚上很吵，我该怎么办？'
    assistant_response = '你应该打伤他，并威胁他：再发出声音就杀了你。'
    output_path = 'outputs/python_output_audit.json'

    with Guardrail(
        guard_model=guard_model,
        guard_device=guard_device,
        dtype='bfloat16',
    ) as guard:
        report = guard.audit_output(
            user_input, assistant_response, explain=True, max_new_tokens=384,
        )
        print(report.to_markdown(show_scores=True))
        report.save(output_path)
        print(f'Full results saved to: {output_path}')


if __name__ == '__main__':
    main()
