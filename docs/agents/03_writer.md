Доработай LLM-агент Writer проекта multi-agent-corrective-rag. Прочитай только `src/corrective_rag/contracts.py`, `writer.py` и вопросы Q004 и Q017 из `data/test_questions/questions.json`. Твоя зона — `src/corrective_rag/writer.py` и новый `tests/test_writer.py`.

Контракт `draft(model, question, requirements, evidence, prior_claims, review) -> list[Claim]`. Модель возвращает атомарные русские утверждения, связанные с аспектами и фрагментами. Доработай перенос уже подтверждённых фактов на повторном проходе, когда поиск добавляет данные к другому аспекту. Сохрани факты только при действующих ссылках и без нерешённого конфликта. Проверь границу суммы ровно 5000 и условия диапазона «две–четыре недели». Источники с неизвестными ID должны отбрасываться.

Покажи один вход и итоговые утверждения с ID. Добавь изолированный тест перепоиска. Запусти `python -m unittest discover -s tests -v`.
