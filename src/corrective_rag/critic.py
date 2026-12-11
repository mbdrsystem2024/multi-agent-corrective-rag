"""Общая база для независимого подключения пяти агентов."""
from .contracts import Claim, Conflict, Evidence, Finding, JsonModel, Requirement, Review
AGENT_IMPLEMENTATION_PENDING = True

def review(model: JsonModel, question: str, requirements: list[Requirement], claims: list[Claim], evidence: list[Evidence], prior_review: Review | None=None) -> Review:
    """Общий контракт. Реализация добавляется отдельным патчем агента."""
    raise NotImplementedError('critic.py: примените патч соответствующего агента.')

def accepted_claims(claims: list[Claim], report: Review) -> list[Claim]:
    """Общий контракт. Реализация добавляется отдельным патчем агента."""
    raise NotImplementedError('critic.py: примените патч соответствующего агента.')
