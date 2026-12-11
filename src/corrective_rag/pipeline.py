from dataclasses import dataclass
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import auditor, critic, planner, retrieval, writer
from .contracts import (
    Claim, CoverageItem, Evidence, Iteration, JsonModel, Requirement, Result,
    Retriever, Review, StopReason, Usage,
)


@dataclass(frozen=True)
class Mode:
    label: str
    critic: bool
    audit: bool


MODES = {
    "standard": Mode("Standard RAG", False, False),
    "critic": Mode("RAG + Critic", True, False),
    "auditor": Mode("RAG + Completeness Auditor", False, True),
    "full": Mode("Full Corrective RAG", True, True),
}


class State(TypedDict, total=False):
    question: str
    requirements: list[Requirement]
    queries: list[str]
    seen_queries: list[str]
    evidence: list[Evidence]
    new_evidence_ids: list[str]
    claims: list[Claim]
    draft: list[Claim]
    review: Review | None
    coverage: list[CoverageItem]
    iterations: list[Iteration]
    stop_reason: StopReason | None


def _unique_queries(queries: list[str], seen: list[str]) -> list[str]:
    known = {" ".join(query.casefold().split()) for query in seen}
    unique = []
    for query in queries:
        normalized = " ".join(query.casefold().split())
        if normalized and normalized not in known:
            unique.append(query.strip())
            known.add(normalized)
    return unique


def build_graph(model: JsonModel, retriever: Retriever, mode: Mode, k: int, max_retries: int):
    def plan_node(state: State):
        requirements = planner.plan(model, state["question"])
        if not requirements:
            raise ValueError("Planner не вернул ни одного пригодного требования. Повторите запрос.")
        return {
            "requirements": requirements,
            "queries": _unique_queries([item.query for item in requirements], []),
        }

    def search_node(state: State):
        found = {item.id: item for item in state["evidence"]}
        new = []
        candidates = retrieval.search(
            model, retriever, state["question"], state["requirements"], state["queries"], k,
        )
        for item in candidates:
            if item.id not in found:
                found[item.id] = item
                new.append(item.id)
        return {
            "evidence": list(found.values()), "new_evidence_ids": new,
            "seen_queries": state["seen_queries"] + state["queries"],
        }

    def write_node(state: State):
        claims = writer.draft(
            model, state["question"], state["requirements"], state["evidence"],
            state["draft"], state["review"],
        )
        return {"draft": claims, "claims": claims}

    def critic_node(state: State):
        report = critic.review(
            model, state["question"], state["requirements"], state["draft"], state["evidence"], state["review"],
        )
        return {"review": report, "claims": critic.accepted_claims(state["draft"], report)}

    def audit_node(state: State):
        requirements, coverage = auditor.audit(
            model, state["question"], state["requirements"],
            state["claims"], state["evidence"], state["review"],
        )
        return {"requirements": requirements, "coverage": coverage}

    def checkpoint(state: State):
        rounds = state["iterations"] + [Iteration(
            index=len(state["iterations"]) + 1, queries=state["queries"],
            new_evidence_ids=state["new_evidence_ids"], coverage=state["coverage"],
        )]
        gaps = [item for item in state["coverage"] if item.status != "full"]
        queries = _unique_queries([item.query for item in gaps], state["seen_queries"])
        update = {"iterations": rounds, "queries": queries, "stop_reason": None}
        if not mode.audit:
            update["stop_reason"] = "single_pass"
        elif not gaps:
            update["stop_reason"] = "covered"
        elif len(rounds) > max_retries:
            update["stop_reason"] = "budget"
        elif not queries:
            update["stop_reason"] = "no_new_queries"
        return update

    graph = StateGraph(State)
    graph.add_node("planner", plan_node)
    graph.add_node("searcher", search_node)
    graph.add_node("writer", write_node)
    graph.add_node("checkpoint", checkpoint)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "searcher")
    graph.add_edge("searcher", "writer")
    last_node = "writer"
    if mode.critic:
        graph.add_node("critic", critic_node)
        graph.add_edge(last_node, "critic")
        last_node = "critic"
    if mode.audit:
        graph.add_node("auditor", audit_node)
        graph.add_edge(last_node, "auditor")
        last_node = "auditor"
    graph.add_edge(last_node, "checkpoint")
    graph.add_conditional_edges(
        "checkpoint", lambda state: "end" if state["stop_reason"] else "search",
        {"end": END, "search": "searcher"},
    )
    return graph.compile()


class Pipeline:
    def __init__(
        self, model: JsonModel, retriever: Retriever, mode: str = "full",
        k: int = 4, max_retries: int = 2,
    ):
        if not 1 <= k <= 12:
            raise ValueError("k должен быть от 1 до 12.")
        if not 0 <= max_retries <= 2:
            raise ValueError("Количество перепоисков должно быть от 0 до 2.")
        if mode not in MODES:
            raise ValueError(f"Неизвестный режим: {mode}")
        self.model = model
        self.mode = mode
        self.graph = build_graph(model, retriever, MODES[mode], k, max_retries)

    def run(self, question: str) -> Result:
        question = question.strip()
        if not question:
            raise ValueError("Введите вопрос.")
        started = perf_counter()
        before = self.model.usage().model_dump()
        result = self.graph.invoke(
            {"question": question, "seen_queries": [], "evidence": [], "draft": [],
             "review": None, "coverage": [], "iterations": []},
            config={"recursion_limit": 32},
        )
        after = self.model.usage().model_dump()
        usage = Usage(**{key: after[key] - before[key] for key in before})
        return Result(
            question=question, mode=self.mode, requirements=result["requirements"],
            evidence=result["evidence"], claims=result["claims"], review=result["review"],
            coverage=result["coverage"], iterations=result["iterations"],
            stop_reason=result["stop_reason"], usage=usage, latency_seconds=perf_counter() - started,
        )


def answer_text(result: Result) -> str:
    references = {item.id: item for item in result.evidence}
    lines = []
    for claim in result.claims:
        links = " ".join(
            f"[{key}, строки {references[key].line_start}–{references[key].line_end}]"
            f"({references[key].url})"
            for key in claim.evidence_ids
        )
        lines.append(f"- {claim.text} {links}")
    if not lines:
        lines.append("Подтверждённых утверждений для ответа не найдено.")
    if result.review is not None:
        for conflict in result.review.conflicts:
            if not conflict.resolved:
                links = " ".join(f"[{key}]({references[key].url})" for key in conflict.evidence_ids)
                lines.append(f"- Нерешённое противоречие. {conflict.description} {links}")
    requirements = {item.id: item.text for item in result.requirements}
    for row in result.coverage:
        if row.status != "full":
            lines.append(f"- Открытый аспект «{requirements[row.requirement_id]}». {row.missing}")
    return "\n".join(lines)
