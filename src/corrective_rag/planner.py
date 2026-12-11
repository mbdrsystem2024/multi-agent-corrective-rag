"""Общая база для независимого подключения пяти агентов."""
from .contracts import JsonModel, Plan, Requirement
AGENT_IMPLEMENTATION_PENDING = True

def plan(model: JsonModel, question: str) -> list[Requirement]:
    """Общий контракт. Реализация добавляется отдельным патчем агента."""
    raise NotImplementedError('planner.py: примените патч соответствующего агента.')
