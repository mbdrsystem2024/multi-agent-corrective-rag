import argparse
import sys
from pathlib import Path

from .llm import GeminiModel, error_summary
from .pipeline import MODES, Pipeline, answer_text
from .retrieval import DEFAULT_INDEX, HandbookRetriever


def main() -> int:
    parser = argparse.ArgumentParser(description="Corrective RAG по GitLab Handbook")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--env", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Построить индекс без API")
    ask = commands.add_parser("ask", help="Ответить с источниками")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=MODES, default="full")
    ask.add_argument("--k", type=int, default=4)
    ask.add_argument("--max-retries", type=int, default=2)
    ask.add_argument("--json", action="store_true")
    ui = commands.add_parser("ui", help="Открыть локальный веб-интерфейс")
    ui.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        if args.command == "ui":
            from .ui import serve
            serve(args.index, args.env, args.port)
            return 0
        retriever = HandbookRetriever(args.index)
        if args.command == "index":
            print(f"Индекс: {len(retriever.chunks)} фрагментов · {retriever.fingerprint}")
            return 0
        result = Pipeline(
            GeminiModel(env_file=args.env), retriever, args.mode, args.k, args.max_retries,
        ).run(args.question)
        print(result.model_dump_json(indent=2) if args.json else answer_text(result))
        return 0
    except Exception as exc:
        print(error_summary(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
