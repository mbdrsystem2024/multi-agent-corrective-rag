"""Общая база для независимого подключения пяти агентов."""
from .contracts import Audit, Claim, CoverageItem, Evidence, JsonModel, Requirement, Review
AGENT_IMPLEMENTATION_PENDING = True

def audit(model: JsonModel, question: str, requirements: list[Requirement], claims: list[Claim], evidence: list[Evidence], review: Review | None) -> tuple[list[Requirement], list[CoverageItem]]:
    """Общий контракт. Реализация добавляется отдельным патчем агента."""
    raise NotImplementedError('auditor.py: примените патч соответствующего агента.')
