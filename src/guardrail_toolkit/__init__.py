"""Local YuFeng-XGuard inference and inspectable safety decisions."""

from .model import GuardrailResult, XGuard
from .generation import LocalQwen
from .pipeline import GuardedChat

__version__ = "1.0.3"

__all__ = ["GuardrailResult", "XGuard", "LocalQwen", "GuardedChat", "__version__"]

from .api import Guardrail
from .reports import AuditReport
__all__ += ["Guardrail", "AuditReport"]
