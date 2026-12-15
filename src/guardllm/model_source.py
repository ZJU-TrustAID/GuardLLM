"""Keep Hugging Face repository IDs distinct from local model paths."""

from pathlib import Path

from . import model_paths
from .lang import tr


class MissingModelFile(FileNotFoundError):
    """A local model configuration error that can be shown to the user."""


def require_local_model_file(source: str, filename: str) -> None:
    """Check explicit local sources only, just before launching their worker."""
    path = Path(source)
    if path.is_absolute() and not (path / filename).is_file():
        raise MissingModelFile(tr("msg.model.directory.is.missing.prepare.the.weights.or.update.the.conf",
                                  p0=filename, p1=path))


def resolve_local_path(source: str, root: Path | None = None) -> Path:
    """Resolve a declared local path against its entry point's stable base."""
    path = Path(source).expanduser()
    if not path.is_absolute():
        path = (Path(root).expanduser().resolve() if root is not None else Path.cwd()) / path
    return path.resolve()


def resolve_local_model(source: str, root: Path | None = None) -> Path:
    """Accept a missing flat models/name when one complete org/name exists."""
    path = resolve_local_path(source, root)
    if path.exists():
        return path
    shared = model_paths.default_models_root().resolve()
    if path.parent.name != "models" and path.parent != shared:
        return path

    # Respect the caller's path base first. Only the short models/name form
    # also searches the shared store when launched from another directory.
    bases = [path.parent]
    parts = Path(source).parts
    if len(parts) == 2 and parts[0] == "models" and shared != path.parent:
        bases.append(shared)
    for base in bases:
        if not base.is_dir():
            continue
        flat = base / path.name
        if flat.exists():
            return flat.resolve()
        matches = set()
        for org in base.iterdir():
            candidate = org / path.name
            if not org.name.startswith(".") and candidate.is_dir() and model_paths.is_complete(candidate):
                matches.add(candidate.resolve())
        if len(matches) == 1:
            return matches.pop()
        if matches:
            return path  # Ambiguous: require an explicit organization.
    return path


def resolve_model_source(source: str, root: Path | None = None) -> str:
    if not isinstance(source, str) or not source.strip():
        raise ValueError(tr("msg.model.must.be.a.hugging.face.repository.id.or.local.directory"))
    source = source.strip()
    path = resolve_local_model(source, root)
    # Explicit paths remain local even when missing; never download a typo in ./models/.
    if source.startswith((".", "~", "/", "models/")) or path.exists():
        return str(path.resolve())
    return source
