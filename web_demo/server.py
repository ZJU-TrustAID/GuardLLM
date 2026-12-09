"""Launch the standalone demo using the shared model-owning launcher."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from guardrail_toolkit.launcher import main


if __name__ == "__main__":
    raise SystemExit(main(root=PROJECT_ROOT))
