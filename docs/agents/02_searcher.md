Доработай LLM-агент Searcher проекта multi-agent-corrective-rag. Прочитай только `src/corrective_rag/contracts.py`, `retrieval.py` и строки Q015, Q017, Q026, Q049 из `docs/results/retrieval-k8.json`. Твоя зона — `src/corrective_rag/retrieval.py` и новый `tests/test_searcher.py`.

Контракт `search(model, retriever, question, requirements, queries, k) -> list[Evidence]`. ChromaDB выдаёт кандидатов. LLM ранжирует по применимости, сохраняя точные ID. Улучши выдачу минимум по одному из четырёх пробелов, используя заголовки или нормализацию поисковых терминов. Представь измерение до/после на всех 50 вопросах через `python -m eval.run_corrective --retrieval-only --out eval/runs/searcher --k 8`. Сохрани ID и диапазоны строк и соблюдай лимит `k` на подзапрос. При изменении признаков индекса версионируй коллекцию.

Покажи один вход и выбор кандидатов. Добавь проверку без внешнего API. Запусти `python -m unittest discover -s tests -v`.
