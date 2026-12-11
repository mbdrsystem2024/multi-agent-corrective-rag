"""Контроль классификации конфликтов на изолированных размеченных примерах."""

import argparse
import sys
from pathlib import Path

from src.corrective_rag.contracts import Evidence, Requirement
from src.corrective_rag.critic import review
from src.corrective_rag.llm import GeminiModel, error_summary
from src.corrective_rag.retrieval import REPO

from .run_corrective import read_json, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = read_json(REPO / "eval/conflict_cases.json")
    rows = []
    model = GeminiModel(model=args.model, env_file=args.env)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        question = case["question"]
        fragments = [
            Evidence(
                id=f"E{index}", text=item["text"], section=item["section"],
                source_file=f"{case['id']}/policy-{index}", line_start=1, line_end=1,
                url=f"https://example.com/{case['id']}/{index}",
            )
            for index, item in enumerate(case["fragments"], 1)
        ]
        try:
            report = review(model, question, [Requirement(id="R1", text=question, query=question)], [], fragments)
        except Exception as exc:
            write_json(args.out, {"model": model.name, "rows": rows, "blocker": error_summary(exc)})
            print(error_summary(exc), file=sys.stderr)
            return 1
        types = sorted({key for conflict in report.conflicts for key in conflict.types})
        expected_types = case["expected_types"]
        resolved = all(item.resolved for item in report.conflicts) if report.conflicts else None
        rows.append({
            "id": case["id"], "expected_types": expected_types, "found_types": types,
            "expected_resolved": case["expected_resolved"], "reported_resolved": resolved,
            "correct_conflict_presence": bool(report.conflicts) == bool(expected_types),
            "exact_types": set(types) == set(expected_types),
            "correct_resolution": resolved == case["expected_resolved"],
            "conflicts": [item.model_dump() for item in report.conflicts],
        })
        write_json(args.out, {"model": model.name, "rows": rows, "case_count": len(cases)})
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
