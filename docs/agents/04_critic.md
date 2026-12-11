Доработай LLM-агент Critic проекта multi-agent-corrective-rag. Прочитай только `src/corrective_rag/contracts.py`, `critic.py`, `eval/conflict_cases.json` и справочник `prompts/prompts/types_of_contradictions.json`. Твоя зона — `src/corrective_rag/critic.py` и новый `tests/test_critic.py`.

Контракт `review(model, question, requirements, claims, evidence, prior_review=None) -> Review`. Доработай проверку оснований разрешения конфликта: подтверждённый приоритет должен опираться на фрагмент с правилом приоритета, сменой редакции или исключением для нужного случая. Удержи открытый конфликт, если основание не появилось. Проверь совместимые правила для разных групп (C08) и разных действий (C09). Сохрани существующие ID типов и поддержку обеих сторон конфликта.

Покажи одно решение и его источники. Добавь изолированные тесты. При доступном Gemini выполни `python -m eval.run_conflicts --out eval/runs/critic.json`. Запусти `python -m unittest discover -s tests -v`.
