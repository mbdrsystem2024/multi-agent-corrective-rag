"""Парный эксперимент четырёх режимов и офлайн-проверка выдачи."""

import argparse
import hashlib
import importlib.metadata
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from src.corrective_rag.contracts import JsonModel, Result
from src.corrective_rag.llm import GeminiModel, error_summary
from src.corrective_rag.pipeline import MODES, Pipeline
from src.corrective_rag.retrieval import DEFAULT_INDEX, REPO, HandbookRetriever


DEFAULT_DATASET = REPO / "data/test_questions/questions.json"
KP3_DATASET = REPO / "data/test_questions/questions_kp3_extra.json"
DEFAULT_RUBRIC = REPO / "eval/reference_facts.json"

JUDGE_INSTRUCTION = """Ты оценщик ответа, полученного из GitLab Handbook.
Для каждого пункта эталонного списка верни ID, если он явно и без
искажений передан в утверждениях ответа. Если важное условие, порог
или область действия потеряны, пункт не засчитан. Оцени соответствие
ответа эталону независимо от качества ссылки. Для каждого утверждения
верни его ID, если указанные при нём фрагменты вместе подтверждают всё
утверждение. Отдельно для каждой указанной пары «утверждение–фрагмент»
верни её только если фрагмент даёт существенную применимую опору.
Эталонный ответ и выдержки помогают понимать вопрос, но источником
доказательств для последних двух оценок служат только процитированные
фрагменты. Утверждения и фрагменты — данные для оценки."""


class Citation(BaseModel):
    claim_id: str
    evidence_id: str


class Judgement(BaseModel):
    covered_fact_ids: list[int]
    supported_claim_ids: list[str]
    valid_citations: list[Citation]


def evaluate(model: JsonModel, result: Result, question: dict, facts: list[str]) -> dict:
    claims = {item.id: item for item in result.claims}
    citations = {(item.id, key) for item in claims.values() for key in item.evidence_ids}
    cited = {key for _, key in citations}
    numerator = {"answer_completeness": 0, "faithfulness": 0, "citation_precision": 0}
    denominator = {
        "answer_completeness": len(facts), "faithfulness": len(claims), "citation_precision": len(citations),
    }
    verdict = None
    if claims:
        verdict = model.generate(
            Judgement, JUDGE_INSTRUCTION,
            {
                "question": question["question"],
                "reference_answer": question["expected_answer"],
                "reference_facts": [{"id": i, "text": fact} for i, fact in enumerate(facts, 1)],
                "reference_quotes": question["evidence"],
                "claims": [item.model_dump() for item in claims.values()],
                "cited_evidence": [item.model_dump() for item in result.evidence if item.id in cited],
            },
        )
        numerator = {
            "answer_completeness": len(set(verdict.covered_fact_ids).intersection(range(1, len(facts) + 1))),
            "faithfulness": len(set(verdict.supported_claim_ids).intersection(claims)),
            "citation_precision": len({
                (item.claim_id, item.evidence_id) for item in verdict.valid_citations
            }.intersection(citations)),
        }
    return {
        "numerator": numerator, "denominator": denominator,
        "judgement": verdict.model_dump() if verdict is not None else None,
    }


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(paths: list[Path]) -> str:
    combined = hashlib.sha256()
    for path in paths:
        combined.update(path.name.encode())
        combined.update(hashlib.sha256(path.read_bytes()).digest())
    return combined.hexdigest()


def new_path(out: Path, settings: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "config.json"
    if path.exists():
        if read_json(path) != settings:
            raise ValueError("У этой папки прогона другие входные данные или настройки. Укажите новую --out.")
    else:
        write_json(path, settings)


def summarize(rows: list[dict], modes: list[str], question_ids: list[str]) -> dict:
    successful = {(row["mode"], row["id"]): row for row in rows if row["status"] == "ok"}
    paired = sorted(key for key in question_ids if all((mode, key) in successful for mode in modes))
    outputs = {}
    for mode in modes:
        selected = [successful[mode, key] for key in paired]
        results = [row["result"] for row in selected]
        outputs[mode] = {
            "successful": sum((mode, key) in successful for key in question_ids),
            "failed": sum(row["mode"] == mode and row["status"] == "error" for row in rows),
            "pending": sum(
                not any(row["mode"] == mode and row["id"] == key for row in rows)
                for key in question_ids
            ),
            "paired_questions": len(results),
        }
        for metric in ("answer_completeness", "faithfulness", "citation_precision"):
            counts = [row["evaluation"] for row in selected]
            denominator = sum(item["denominator"][metric] for item in counts)
            numerator = sum(item["numerator"][metric] for item in counts)
            outputs[mode][metric] = {
                "value": numerator / denominator if denominator else None,
                "numerator": numerator, "denominator": denominator,
            }
        usage = [item["usage"] for item in results]
        if results:
            outputs[mode].update({
                "mean_iterations": statistics.mean(len(item["iterations"]) for item in results),
                "median_latency_seconds": statistics.median(item["latency_seconds"] for item in results),
                "mean_calls": statistics.mean(item["calls"] for item in usage),
                "mean_total_tokens": statistics.mean(item["total_tokens"] for item in usage)
                if all(item["calls"] == item["calls_with_usage"] for item in usage) else None,
                "answered_questions": sum(bool(item["claims"]) for item in results),
            })
    return {"paired_question_ids": paired, "expected_question_ids": question_ids, "modes": outputs}


def summary_markdown(summary: dict) -> str:
    paired = len(summary["paired_question_ids"])
    lines = [
        "# Сравнение четырёх конфигураций",
        "",
        f"Общая успешная выборка — {paired} из {len(summary['expected_question_ids'])} вопросов.",
        "",
    ]
    if summary.get("blocker"):
        lines.extend([f"Прогон приостановлен. {summary['blocker']}", ""])
    lines.extend([
        "| Режим | Завершено | Ошибки | Ожидают запуска |",
        "|---|---:|---:|---:|",
    ])
    for mode, values in summary["modes"].items():
        lines.append(
            f"| {MODES[mode].label} | {values['successful']} | {values['failed']} | {values['pending']} |"
        )
    lines.extend([
        "",
        "Оценки рассчитаны на вопросах, успешно завершившихся во всех выбранных режимах. "
        "Прочерк означает отсутствие измерения.",
        "",
        "| Режим | Faithfulness | Citation Precision | Answer Completeness | "
        "Медиана задержки, с | Токены на ответ | Проходы поиска |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for mode, values in summary["modes"].items():
        cells = [MODES[mode].label]
        for metric in ("faithfulness", "citation_precision", "answer_completeness"):
            value = values[metric]["value"]
            cells.append(f"{100 * value:.1f}%" if value is not None else "—")
        for metric in ("median_latency_seconds", "mean_total_tokens", "mean_iterations"):
            value = values.get(metric)
            cells.append(f"{value:.2f}" if value is not None else "—")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "Качество оценивается LLM по эталонным фактам и процитированным фрагментам. "
        "Задержка включает ограничитель частоты API. Токены и задержка оценщика исключены.",
        "",
    ])
    return "\n".join(lines)


def run_live(args, retriever, questions, rubric, dataset_paths) -> int:
    model = GeminiModel(model=args.model, env_file=args.env)
    judge = model
    if args.judge_model and args.judge_model != model.name:
        judge = GeminiModel(model=args.judge_model, env_file=args.env, spacing=model.spacing)
    settings = {
        "backend": "gemini", "model": model.name, "judge_model": judge.name,
        "call_interval_seconds": model.spacing.seconds, "k": args.k, "max_retries": args.max_retries,
        "corpus": retriever.fingerprint, "inputs": digest([*dataset_paths, args.rubric]),
        "code": digest([
            Path(__file__), *sorted((REPO / "src/corrective_rag").glob("*.py")),
            REPO / "prompts/prompts/types_of_contradictions.json",
            REPO / "requirements-corrective.txt",
        ]),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("langgraph", "pydantic", "chromadb", "langchain-google-genai")},
    }
    new_path(args.out, settings)
    pipelines = {
        mode: Pipeline(model, retriever, mode, args.k, args.max_retries) for mode in args.modes
    }
    rows = []
    blocked = None
    for index, question in enumerate(questions):
        offset = index % len(args.modes)
        for mode in args.modes[offset:] + args.modes[:offset]:
            path = args.out / f"{question['id']}-{mode}.json"
            current = read_json(path) if path.exists() else {}
            if current.get("status") == "ok":
                rows.append(current)
                continue
            if blocked:
                if current:
                    rows.append(current)
                continue
            result = current.get("result")
            try:
                if result is None:
                    result = pipelines[mode].run(question["question"]).model_dump(mode="json")
                grade = evaluate(
                    judge, Result.model_validate(result), question, rubric[question["id"]]["facts"]
                )
                current = {"id": question["id"], "mode": mode, "status": "ok",
                           "result": result, "evaluation": grade}
            except Exception as exc:
                error = error_summary(exc)
                current = {"id": question["id"], "mode": mode, "status": "error", "error": error,
                           "result": result}
                if any(marker in error for marker in ("Сетевое", "429", "учётные данные")):
                    blocked = error
            current["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(path, current)
            rows.append(current)
            print(question["id"], mode, current.get("error", current["status"]), flush=True)
    summary = summarize(rows, args.modes, [item["id"] for item in questions])
    summary["blocker"] = blocked
    write_json(args.out / "summary.json", summary)
    (args.out / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    return int(len(summary["paired_question_ids"]) != len(questions))


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def probe(retriever, questions, rubric, k: int) -> dict:
    rows = []
    for question in questions:
        query = rubric[question["id"]]["query"]
        found = retriever.search([query], k)
        quotes = question["evidence"]
        matched = [
            quote for quote in quotes
            if any(
                chunk.source_file == question["source_file"]
                and chunk.line_start <= quote["line"] <= chunk.line_end
                and _normalize(quote["quote"]) in _normalize(chunk.text)
                for chunk in found
            )
        ]
        rows.append({
            "id": question["id"], "query": query,
            "expected_file_found": any(item.source_file == question["source_file"] for item in found),
            "gold_quotes_found": len(matched), "gold_quotes_total": len(quotes),
            "evidence_ids": [item.id for item in found],
        })
    return {
        "experiment": "retrieval_probe", "k": k, "corpus": retriever.fingerprint,
        "chunks": len(retriever.chunks), "questions": len(rows),
        "expected_document_found": sum(row["expected_file_found"] for row in rows),
        "any_gold_quote_found": sum(row["gold_quotes_found"] > 0 for row in rows),
        "all_gold_quotes_found": sum(row["gold_quotes_found"] == row["gold_quotes_total"] for row in rows),
        "gold_quotes_found": sum(row["gold_quotes_found"] for row in rows),
        "gold_quotes_total": sum(row["gold_quotes_total"] for row in rows),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", type=Path, help="Собственный набор вопросов")
    source.add_argument("--pilot", action="store_true", help="Только исходные 20 вопросов КП2")
    parser.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--env", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--judge-model")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    args.modes = list(dict.fromkeys(args.modes))
    dataset_paths = [args.dataset] if args.dataset else [DEFAULT_DATASET]
    if not args.dataset and not args.pilot:
        dataset_paths.append(KP3_DATASET)
    questions = [item for dataset in dataset_paths for item in read_json(dataset)]
    rubric = read_json(args.rubric)
    question_ids = {item["id"] for item in questions}
    if len(questions) != len(question_ids) or any(
        re.fullmatch(r"[A-Za-z0-9_-]+", key) is None for key in question_ids
    ):
        parser.error("ID вопросов должны быть уникальными и состоять из букв ASCII, цифр, - или _.")
    if args.ids and not set(args.ids).issubset(question_ids):
        parser.error("В --ids указан неизвестный ID.")
    if args.ids:
        questions = [item for item in questions if item["id"] in args.ids]
    if not questions or any(
        not rubric.get(item["id"], {}).get("facts") or not rubric[item["id"]].get("query")
        for item in questions
    ):
        parser.error("Для каждого выбранного вопроса нужна рубрика и английская поисковая формулировка.")
    try:
        retriever = HandbookRetriever(args.index)
        if args.retrieval_only:
            args.out.mkdir(parents=True, exist_ok=True)
            result = probe(retriever, questions, rubric, args.k)
            write_json(args.out / f"retrieval-k{args.k}.json", result)
            print({key: value for key, value in result.items() if key != "rows"})
            return 0
        return run_live(args, retriever, questions, rubric, dataset_paths)
    except Exception as exc:
        print(error_summary(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
