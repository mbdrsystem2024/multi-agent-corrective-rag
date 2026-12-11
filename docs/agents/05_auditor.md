Доработай LLM-агент Completeness Auditor проекта multi-agent-corrective-rag. Прочитай только `src/corrective_rag/contracts.py`, `auditor.py` и Q020 из `data/test_questions/questions.json`. Твоя зона — `src/corrective_rag/auditor.py` и новый `tests/test_auditor.py`.

Контракт `audit(model, question, requirements, claims, evidence, review) -> tuple[list[Requirement], list[CoverageItem]]`. Доработай формирование запроса для пробела, если модель повторила исходную формулировку или вернула её пустой. Поисковый запрос должен точнее указывать на недостающее доказательство. Проверь Q020, где два аспекта — куда обращаться и кто ведёт расследование. Проигнорированный планировщиком аспект получает собственный ID. Признание недостатка данных и нерешённый конфликт не дают полного покрытия.

Покажи матрицу до перепоиска и подзапрос. Добавь изолированную проверку. Запусти `python -m unittest discover -s tests -v`.
