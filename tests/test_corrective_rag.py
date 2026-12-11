import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from eval.run_corrective import DEFAULT_DATASET, DEFAULT_RUBRIC, KP3_DATASET, evaluate, read_json, summarize
from src.corrective_rag import auditor, critic, planner, retrieval, writer
from src.corrective_rag.contracts import (
    Audit, Claim, ClaimSpec, Conflict, CoverageItem, Draft, Evidence, Finding, Plan,
    Requirement, RequirementSpec, Review, SearchSelection, Usage,
)
from src.corrective_rag.pipeline import MODES, Pipeline, answer_text
from src.corrective_rag.retrieval import REPO, HandbookRetriever
from src.corrective_rag.ui import render_result


AGENTS_READY = all(
    not getattr(module, "AGENT_IMPLEMENTATION_PENDING", False)
    for module in (planner, retrieval, writer, critic, auditor)
)


def evidence(key, text="Receipts are required for all expenses."):
    return Evidence(
        id=key, text=text, section="Travel and expenses", source_file="policies.txt",
        line_start=1, line_end=3, url="https://example.com/expenses",
    )


def spec(text="Правило для США", query="US expense receipt"):
    return RequirementSpec(text=text, query=query)


def claim(ids=None, text="В США нужен чек для расходов свыше 50 долларов."):
    return ClaimSpec(text=text, requirement_ids=["R1"], evidence_ids=ids or ["E1"])


def found(status="full", query="", evidence_ids=None, claim_ids=None, requirement_id="R1"):
    return CoverageItem(
        requirement_id=requirement_id, status=status, query=query,
        evidence_ids=["E1"] if evidence_ids is None else evidence_ids,
        claim_ids=["C1"] if claim_ids is None else claim_ids,
    )


def valid_review():
    return Review(findings=[
        Finding(claim_id="C1", verdict="supported", supported_ids=["E1"], reason="Подтверждено."),
    ], conflicts=[])


class ScriptedModel:
    def __init__(self, **responses):
        self.responses = {key: list(value) for key, value in responses.items()}
        self.calls = []

    def generate(self, schema, instruction, data):
        self.calls.append((schema.__name__, data))
        if schema is SearchSelection and schema.__name__ not in self.responses:
            return SearchSelection(selections=[
                {"query_id": item["query_id"], "evidence_ids": item["candidate_ids"][:data["k"]]}
                for item in data["queries"]
            ])
        return schema.model_validate(self.responses[schema.__name__].pop(0))

    def usage(self):
        calls = len(self.calls)
        return Usage(calls=calls, total_tokens=20 * calls, calls_with_usage=calls)


class StubRetriever:
    def __init__(self, *batches):
        self.batches = list(batches)
        self.queries = []

    def search(self, queries, k):
        self.queries.append(list(queries))
        return self.batches.pop(0)


@unittest.skipUnless(AGENTS_READY, "Agent patches have not all been integrated")
class PipelineTests(unittest.TestCase):
    def test_all_modes_through_real_langgraph(self):
        for mode, settings in MODES.items():
            with self.subTest(mode=mode):
                model = ScriptedModel(
                    Plan=[Plan(requirements=[spec()])], Draft=[Draft(claims=[claim()])],
                    Review=[valid_review()], Audit=[Audit(rows=[found()])],
                )
                result = Pipeline(model, StubRetriever([evidence("E1")]), mode).run("Нужны чеки?")
                self.assertEqual(len(result.claims), 1)
                self.assertEqual(result.stop_reason, "covered" if settings.audit else "single_pass")
                self.assertEqual(bool(result.coverage), settings.audit)
                self.assertEqual(result.review is not None, settings.critic)
                self.assertEqual(result.usage.total_tokens, 20 * (3 + settings.audit + settings.critic))

    def test_searcher_uses_llm_selection_and_rejects_ids_from_other_queries(self):
        model = ScriptedModel(SearchSelection=[SearchSelection(selections=[
            {"query_id": "S1", "evidence_ids": ["E3", "fake", "E2", "E1"]},
            {"query_id": "S2", "evidence_ids": ["E1"]},
        ])])
        retriever = StubRetriever([evidence("E1"), evidence("E2")], [evidence("E3")])
        sources = retrieval.search(model, retriever, "?", [], ["first", "second"], 1)
        self.assertEqual([item.id for item in sources], ["E2"])
        self.assertEqual(retriever.queries, [["first"], ["second"]])

    def test_omission_triggers_targeted_search_and_accumulates_evidence(self):
        second = ClaimSpec(text="Вне США чек нужен всегда.", requirement_ids=["R2"], evidence_ids=["E2"])
        model = ScriptedModel(
            Plan=[Plan(requirements=[spec()])],
            Draft=[Draft(claims=[claim()]), Draft(claims=[claim(), second])],
            Audit=[
                Audit(rows=[found()], omitted=[spec("Правило вне США", "non-US receipts")]),
                Audit(rows=[found(), found(evidence_ids=["E2"], claim_ids=["C2"], requirement_id="R2")]),
            ],
        )
        retriever = StubRetriever([evidence("E1")], [evidence("E1"), evidence("E2")])
        result = Pipeline(model, retriever, "auditor").run("Какие правила в США и вне США?")
        self.assertEqual(retriever.queries, [["US expense receipt"], ["non-US receipts"]])
        self.assertEqual(result.iterations[0].coverage[1].status, "missing")
        self.assertEqual(result.iterations[1].new_evidence_ids, ["E2"])
        self.assertEqual([item.id for item in result.evidence], ["E1", "E2"])
        self.assertEqual(result.stop_reason, "covered")
        self.assertIn("Матрица полноты", render_result(result))

    def test_unknown_evidence_cannot_create_full_coverage(self):
        model = ScriptedModel(Audit=[Audit(rows=[found(evidence_ids=["nonexistent"])])])
        _, rows = auditor.audit(
            model, "Нужны чеки?", [Requirement(id="R1", **spec().model_dump())],
            [Claim(id="C1", **claim().model_dump())], [evidence("E1")], None,
        )
        self.assertEqual(rows[0].status, "missing")
        self.assertTrue(rows[0].query)

    def test_unrecognised_claim_reference_is_dropped(self):
        model = ScriptedModel(Draft=[Draft(claims=[claim(["fake"]), claim(["E1", "fake"])])])
        claims = writer.draft(model, "?", [Requirement(id="R1", **spec().model_dump())], [evidence("E1")], [], None)
        self.assertEqual([(item.id, item.evidence_ids) for item in claims], [("C1", ["E1"])])

    def test_missing_critic_verdict_rejects_claim(self):
        model = ScriptedModel(Review=[Review(findings=[], conflicts=[])])
        claims = [Claim(id="C1", **claim().model_dump())]
        review = critic.review(
            model, "?", [Requirement(id="R1", **spec().model_dump())], claims, [evidence("E1")],
        )
        self.assertEqual(review.findings[0].verdict, "unsupported")
        self.assertEqual(critic.accepted_claims(claims, review), [])

    def test_unresolved_conflict_survives_next_pass(self):
        initial = valid_review()
        initial.conflicts.append(Conflict(
            types=["quantitative_contradictions"], requirement_ids=["R1"], claim_ids=["C1"],
            evidence_ids=["E1", "E2"], description="В документах указаны пороги 50 и 100.", resolved=False,
        ))
        model = ScriptedModel(
            Plan=[Plan(requirements=[spec()])], Draft=[Draft(claims=[claim()])] * 2,
            Review=[initial, valid_review()],
            Audit=[Audit(rows=[found(query="expense receipt threshold policy precedence")])] * 2,
        )
        retriever = StubRetriever([evidence("E1"), evidence("E2")], [])
        result = Pipeline(model, retriever).run("Какой порог?")
        self.assertEqual(result.claims, [])
        self.assertEqual(result.coverage[0].status, "missing")
        self.assertEqual(result.stop_reason, "no_new_queries")
        self.assertEqual(len(result.review.conflicts), 1)
        self.assertIn("Нерешённое противоречие", answer_text(result))

    def test_conflict_can_be_resolved_when_priority_evidence_appears(self):
        gap = Conflict(
            types=["quantitative_contradictions"], requirement_ids=["R1"], claim_ids=["C1"],
            evidence_ids=["E1", "E2"], description="Два порога.", resolved=False,
        )
        initial = valid_review().model_copy(update={"conflicts": [gap]})
        resolution = valid_review().model_copy(update={"conflicts": [gap.model_copy(update={
            "evidence_ids": ["E1", "E2", "E3"], "resolved": True,
            "resolution": "E3 явно заменяет E2, подтверждая правило E1.",
        })]})
        model = ScriptedModel(
            Plan=[Plan(requirements=[spec()])], Draft=[Draft(claims=[claim()])] * 2,
            Review=[initial, resolution],
            ResolutionChecks=[{"checks": [{
                "conflict_index": 0, "approved": True, "basis": "revision",
                "evidence_id": "E3", "quote": "Rule E1 replaces rule E2.",
                "reason": "Указана явная замена для тех же условий.",
            }]}],
            Audit=[Audit(rows=[found(query="receipt policy effective date")]), Audit(rows=[found()])],
        )
        result = Pipeline(model, StubRetriever(
            [evidence("E1"), evidence("E2")], [evidence("E3", "Rule E1 replaces rule E2.")],
        )).run("Какой порог?")
        self.assertEqual(result.stop_reason, "covered")
        self.assertEqual(len(result.claims), 1)
        self.assertTrue(all(item.resolved for item in result.review.conflicts))

    def test_two_retries_are_hard_limit_even_without_hits(self):
        model = ScriptedModel(
            Plan=[Plan(requirements=[spec()])],
            Audit=[Audit(rows=[found("missing", query=key, evidence_ids=[], claim_ids=[])])
                   for key in ("policy receipts region", "employee receipts scope", "expense reimbursement evidence")],
        )
        retriever = StubRetriever([], [], [])
        result = Pipeline(model, retriever).run("Правило без источников?")
        self.assertEqual(len(result.iterations), 3)
        self.assertEqual(result.stop_reason, "budget")
        self.assertEqual(result.coverage[0].status, "missing")

    def test_zero_budget_prevents_retrieval_retry(self):
        model = ScriptedModel(
            Plan=[Plan(requirements=[spec()])],
            Audit=[Audit(rows=[found("missing", query="retry", evidence_ids=[], claim_ids=[])])],
        )
        result = Pipeline(model, StubRetriever([]), max_retries=0).run("Где правило?")
        self.assertEqual(result.stop_reason, "budget")
        self.assertEqual(len(result.iterations), 1)


class CorpusTests(unittest.TestCase):
    def test_build_real_chroma_and_find_q003(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            index = Path(directory) / "chroma"
            retriever = HandbookRetriever(index)
            query = "expense receipt requirements for US and non-US employees"
            initial = retriever.search([query], 4)
            self.assertTrue(any(item.line_start <= 50 <= item.line_end
                                and "For Non-US Team Members, receipts are required" in item.text
                                and item.url.startswith("https://handbook.gitlab.com/") for item in initial))
            reopened = HandbookRetriever(index)
            self.assertEqual(reopened.fingerprint, retriever.fingerprint)
            self.assertEqual(reopened.collection.count(), len(retriever.chunks))
            self.assertEqual([item.id for item in reopened.search([query], 4)],
                             [item.id for item in initial])

    def test_gold_quotes_match_snapshot(self):
        questions = read_json(DEFAULT_DATASET) + read_json(KP3_DATASET)
        rubric = read_json(DEFAULT_RUBRIC)
        self.assertEqual(len(questions), 50)
        self.assertEqual({item["id"] for item in questions}, set(rubric))
        for item in questions:
            with self.subTest(question=item["id"]):
                lines = (REPO / item["source_file"]).read_text(encoding="utf-8-sig").splitlines()
                for quote in item["evidence"]:
                    self.assertIn(" ".join(quote["quote"].split()), " ".join(lines[quote["line"] - 1].split()))


class EvaluationTests(unittest.TestCase):
    def test_controlled_cases_cover_taxonomy_and_compatible_rules(self):
        cases = read_json(REPO / "eval/conflict_cases.json")
        taxonomy = read_json(REPO / "prompts/prompts/types_of_contradictions.json")
        self.assertEqual({kind for case in cases for kind in case["expected_types"]},
                         {kind["id"] for kind in taxonomy["contradiction_types"]})
        self.assertEqual(sum(not item["expected_types"] for item in cases), 3)
        self.assertEqual(len({item["id"] for item in cases}), len(cases))

    @unittest.skipUnless(AGENTS_READY, "Agent patches have not all been integrated")
    def test_missing_answers_are_zero_completeness_and_undefined_precision(self):
        model = ScriptedModel(Plan=[Plan(requirements=[spec()])])
        result = Pipeline(model, StubRetriever([]), "standard").run("Нужны чеки?")
        graded = evaluate(model, result, {}, ["требование"])
        row = {"id": "Q1", "mode": "standard", "status": "ok",
               "result": result.model_dump(), "evaluation": graded}
        summary = summarize([row], ["standard"], ["Q1"])
        self.assertEqual(summary["modes"]["standard"]["answer_completeness"]["value"], 0)
        self.assertIsNone(summary["modes"]["standard"]["citation_precision"]["value"])
        unpaired = summarize([row], ["standard", "full"], ["Q1"])
        self.assertEqual(unpaired["paired_question_ids"], [])


if __name__ == "__main__":
    unittest.main()
