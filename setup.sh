#!/usr/bin/env bash
# Hub calls this script when the declared guardrail environment is missing.
# Manual reruns supplement dependencies in the same environment.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${HUB_CONDA_ENV:-guardrail}"
PYTHON_VERSION="${HUB_PYTHON_VERSION:-3.11}"

if ! command -v conda >/dev/null 2>&1; then
    echo "Error: conda was not found. Install Anaconda/Miniconda and add conda to PATH." >&2
    exit 1
fi

cd "$PROJECT_ROOT"
echo ">>> Target environment: $ENV_NAME (Python $PYTHON_VERSION)"
# Do not treat an unsuccessful query as an absent environment.
ENV_LIST="$(conda env list)"
if printf '%s\n' "$ENV_LIST" | awk 'NF && $1 !~ /^#/ {print $1}' | grep -Fx -- "$ENV_NAME" >/dev/null; then
    echo ">>> Environment exists; skipping creation and installing missing dependencies"
else
    echo "[hub-stage] 3"
    conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" pip -y
fi

# Install together so pip resolves one compatible Guard + Qwen dependency set.
echo "[hub-stage] 4"
echo ">>> Installing Guardrail, vLLM 0.26.0 and Transformers 5.5.4"
conda run --no-capture-output -n "$ENV_NAME" python -m pip install --no-input \
    -e "$PROJECT_ROOT[model]" 'vllm==0.26.0' 'transformers==5.5.4'

echo "[hub-stage] 5"
echo ">>> Checking the environment"
conda run --no-capture-output -n "$ENV_NAME" python -m pip check
conda run --no-capture-output -n "$ENV_NAME" python -c \
    "import guardrail_toolkit, torch, transformers, accelerate, vllm; print('PyTorch:', torch.__version__); print('Transformers:', transformers.__version__); print('vLLM:', vllm.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA runtime:', torch.version.cuda)"
conda run --no-capture-output -n "$ENV_NAME" vllm --version
echo ">>> Done: conda environment $ENV_NAME is ready"
