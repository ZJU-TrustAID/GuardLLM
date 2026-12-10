"""Keep Hugging Face repository IDs distinct from local model paths."""

from .lang import tr
from pathlib import Path


def resolve_local_path(source: str, root: Path | None = None) -> Path:
    """Resolve a declared local path against its entry point's stable base."""
    path = Path(source).expanduser()
    if not path.is_absolute():
        path = (Path(root).expanduser().resolve() if root is not None else Path.cwd()) / path
    return path.resolve()


def resolve_model_source(source: str, root: Path | None = None) -> str:
    if not isinstance(source, str) or not source.strip():
        raise ValueError(tr("msg.model.must.be.a.hugging.face.repository.id.or.local.directory"))
    source = source.strip()
    path = resolve_local_path(source, root)
    # Explicit paths remain local even when missing; never download a typo in ./models/.
    if source.startswith((".", "~", "/")) or path.exists():
        return str(path.resolve())
    return source
