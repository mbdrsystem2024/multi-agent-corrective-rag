"""Общая база для независимого подключения пяти агентов."""
from .contracts import Claim, Draft, Evidence, JsonModel, Requirement, Review
AGENT_IMPLEMENTATION_PENDING = True

def draft(model: JsonModel, question: str, requirements: list[Requirement], evidence: list[Evidence], prior_claims: list[Claim], review: Review | None) -> list[Claim]:
    """Общий контракт. Реализация добавляется отдельным патчем агента."""
    raise NotImplementedError('writer.py: примените патч соответствующего агента.')
