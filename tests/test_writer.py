import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from corrective_rag.contracts import (
    Claim, ClaimSpec, Conflict, Draft, Evidence, Finding, Requirement, Review,
)
from corrective_rag.writer import draft


class StructuredModel:
    """Deterministic structured responses; no API, retrieval or network."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, schema, instruction, data):
        self.calls.append((schema, instruction, data))
        return schema.model_validate(self.responses.pop(0))


def evidence(key, text, line=74):
    return Evidence(
        id=key, text=text, section="Returning to Work at 50% Capacity",
        source_file="leave-types.txt", line_start=line, line_end=line,
        url=f"https://example.org/leave-types#L{line}",
    )


def spec(text, aspect="R1", source="E1"):
    return ClaimSpec(text=text, requirement_ids=[aspect], evidence_ids=[source])


def supported(claims):
    return Review(findings=[
        Finding(claim_id=c.id, verdict="supported", supported_ids=c.evidence_ids,
                reason="Подтверждено указанным фрагментом")
        for c in claims
    ], conflicts=[])


def research_example():
    question = (
        "Как устроен возврат к работе с нагрузкой 50% после родительского отпуска: "
        "сколько он обычно длится и нужно ли оформлять его в Workday?"
    )
    requirements = [
        Requirement(id="R1", text="Нагрузка и оформление", query="50% capacity Workday"),
        Requirement(id="R2", text="Срок и его корректировка", query="two to four weeks"),
    ]
    initial_evidence = evidence("E74", (
        "GitLab offers team members the option to return at 50% capacity. "
        "This program is not tracked in Workday and does not require the "
        "Absence Management team’s review or approval."
    ))
    new_evidence = evidence("E78", (
        "The standard guideline is two to four weeks at reduced capacity, "
        "though this can be adjusted based on individual needs"
    ), line=78)
    initial = Draft(claims=[
        spec("После родительского отпуска можно вернуться с нагрузкой 50%.", source="E74"),
        spec("Возврат с нагрузкой 50% не учитывается в Workday.", source="E74"),
        spec("Для программы не требуется согласование Absence Management Team.", source="E74"),
    ])
    addition = Draft(claims=[spec(
        "Обычный ориентир при нагрузке 50% — две–четыре недели; "
        "срок можно скорректировать по индивидуальным потребностям.", "R2", "E78",
    )])
    model = StructuredModel(initial.model_dump(), addition.model_dump())
    prior = draft(model, question, requirements, [initial_evidence], [], None)
    review = supported(prior)
    fragments = [initial_evidence, new_evidence]
    claims = draft(model, question, requirements, fragments, prior, review)
    return model, question, requirements, fragments, prior, claims


class WriterTests(unittest.TestCase):
    def setUp(self):
        self.requirements = [Requirement(id="R1", text="Правило", query="rule")]
        self.evidence = [evidence("E1", "An applicable rule.")]
        self.prior = Claim(id="C7", **spec("Подтверждённый факт.").model_dump())

    def run_draft(self, model, prior=None, review=None, fragments=None):
        return draft(
            model, "Вопрос", self.requirements,
            self.evidence if fragments is None else fragments,
            [self.prior] if prior is None else prior, review,
        )

    def test_research_keeps_confirmed_facts_when_model_only_adds_other_aspect(self):
        model, question, requirements, fragments, prior, claims = research_example()
        self.assertEqual(claims[:3], prior)
        self.assertEqual([c.id for c in claims], ["C1", "C2", "C3", "C4"])
        self.assertEqual(claims[-1].requirement_ids, ["R2"])
        self.assertEqual(claims[-1].evidence_ids, ["E78"])
        self.assertEqual([e.line_start for e in fragments], [74, 78])
        schema, _, data = model.calls[-1]
        self.assertIs(schema, Draft)
        self.assertEqual(data["question"], question)
        self.assertEqual(data["requirements"], [r.model_dump() for r in requirements])
        self.assertEqual(data["confirmed_claims"], [c.model_dump() for c in prior])
        self.assertEqual(len(data["evidence"]), 2)

    def test_duplicate_does_not_replace_reviewed_fact_or_its_id(self):
        repeated = spec("  подтверждённый   факт. ")
        repeated.evidence_ids = ["E1", "unknown"]
        model = StructuredModel(Draft(claims=[repeated]).model_dump())
        before = self.prior.model_dump()
        claims = self.run_draft(model, review=supported([self.prior]))
        self.assertEqual(claims, [self.prior])
        self.assertEqual(self.prior.model_dump(), before)

    def test_unconfirmed_or_rejected_facts_are_not_carried(self):
        reviews = [None, Review(findings=[], conflicts=[])]
        for verdict in ("unsupported", "contradicted"):
            reviews.append(Review(findings=[Finding(
                claim_id="C7", verdict=verdict, supported_ids=["E1"], reason="Проверка",
            )], conflicts=[]))
        contradictory = supported([self.prior])
        contradictory.findings.append(Finding(
            claim_id="C7", verdict="contradicted", reason="Другая проверка",
        ))
        reviews.append(contradictory)
        for review in reviews:
            with self.subTest(review=review):
                self.assertEqual(self.run_draft(StructuredModel({"claims": []}), review=review), [])

    def test_preserved_fact_requires_current_reviewed_citation(self):
        for citation in ("E1", "stale", "unrelated"):
            with self.subTest(citation=citation):
                review = supported([self.prior])
                review.findings[0].supported_ids = [citation]
                fragments = self.evidence if citation != "E1" else [evidence("E2", "New data")]
                self.assertEqual(self.run_draft(
                    StructuredModel({"claims": []}), review=review, fragments=fragments,
                ), [])
        review = supported([self.prior])
        review.findings[0].supported_ids = []
        self.assertEqual(self.run_draft(StructuredModel({"claims": []}), review=review), [])

    def test_only_current_supported_links_survive_and_inputs_are_unchanged(self):
        prior = self.prior.model_copy(update={
            "evidence_ids": ["E1", "stale", "E1"],
            "requirement_ids": ["R1", "unknown", "R1"],
        })
        before = prior.model_dump()
        claims = self.run_draft(
            StructuredModel({"claims": []}), prior=[prior], review=supported([prior]),
        )
        self.assertEqual(claims[0].evidence_ids, ["E1"])
        self.assertEqual(claims[0].requirement_ids, ["R1"])
        self.assertEqual(prior.model_dump(), before)
        self.assertEqual(self.run_draft(
            StructuredModel({"claims": []}),
            prior=[prior.model_copy(update={"requirement_ids": ["unknown"]})],
            review=supported([prior]),
        ), [])

    def test_unresolved_conflict_blocks_carry_by_claim_aspect_or_evidence(self):
        for scope in ({"claim_ids": ["C7"]}, {"requirement_ids": ["R1"]}, {}):
            with self.subTest(scope=scope):
                review = supported([self.prior])
                review.conflicts = [Conflict(
                    evidence_ids=["E1", "E2"], description="Спорное правило",
                    resolved=False, **scope,
                )]
                self.assertEqual(self.run_draft(StructuredModel({"claims": []}), review=review), [])

    def test_resolved_or_unrelated_conflict_allows_carry(self):
        for resolved in (True, False):
            review = supported([self.prior])
            review.conflicts = [Conflict(
                claim_ids=["C7"] if resolved else ["C99"],
                requirement_ids=["R1"] if resolved else ["R99"],
                evidence_ids=["E1", "E2"] if resolved else ["E98", "E99"],
                description="Конфликт", resolved=resolved,
                resolution="Установлен приоритет" if resolved else "",
            )]
            self.assertEqual(self.run_draft(
                StructuredModel({"claims": []}), review=review,
            ), [self.prior])

    def test_unknown_ids_and_empty_claims_are_filtered(self):
        response = Draft(claims=[
            spec("Неведомый источник", source="unknown"),
            spec("Неведомый аспект", aspect="unknown"),
            spec("   "),
            ClaimSpec(text=" Факт. ", requirement_ids=["unknown", "R1", "R1"],
                      evidence_ids=["unknown", "E1", "E1"]),
        ])
        claims = self.run_draft(StructuredModel(response.model_dump()), prior=[])
        self.assertEqual(claims, [Claim(id="C1", **spec("Факт.").model_dump())])

    def test_no_evidence_skips_model_and_drops_old_claims(self):
        model = StructuredModel()
        self.assertEqual(self.run_draft(model, fragments=[], review=supported([self.prior])), [])
        self.assertEqual(model.calls, [])

    def test_without_carried_claims_numbering_starts_at_c1(self):
        prior = self.prior.model_copy(update={"id": "C1"})
        reviews = [None, supported([prior])]
        reviews[1].conflicts = [Conflict(
            claim_ids=["C1"], evidence_ids=["E1", "E2"],
            description="Требует новой проверки", resolved=False,
        )]
        for review in reviews:
            with self.subTest(review=review):
                model = StructuredModel(Draft(claims=[spec("Новый факт.")]).model_dump())
                claims = self.run_draft(model, prior=[prior], review=review)
                self.assertEqual(claims[0].id, "C1")

    def test_merged_draft_obeys_limit_and_has_unique_stable_ids(self):
        prior = [Claim(id=f"C{i}", **spec(f"Старый факт {i}.").model_dump()) for i in range(1, 14)]
        response = Draft(claims=[spec(f"Новый факт {i}.") for i in range(14)])
        claims = self.run_draft(
            StructuredModel(response.model_dump()), prior=prior, review=supported(prior),
        )
        self.assertEqual(len(claims), 14)
        self.assertEqual(claims[:13], prior)
        self.assertEqual(claims[-1].id, "C14")
        self.assertEqual(len({c.id for c in claims}), 14)

    def test_q004_preserves_exact_5000_boundary_in_prompt_and_structured_result(self):
        question = ("Через какую систему нужно проводить расход на один предмет стоимостью "
                    "5000 долларов, а через какую — свыше 5000 долларов?")
        fragments = [evidence("E53", (
            "Expense claims for a single item up to $5,000 can be expensed via Navan. "
            ">$5,000 needs to go through the procurement process in Zip."
        ), line=53)]
        expected = [
            spec("Расход на один предмет до 5000 долларов включительно, включая ровно 5000, "
                 "можно оформить через Navan.", source="E53"),
            spec("Расход на один предмет свыше 5000 долларов проходит закупочную процедуру в Zip.",
                 source="E53"),
        ]
        model = StructuredModel(Draft(claims=expected).model_dump())
        claims = draft(model, question, self.requirements, fragments, [], None)
        self.assertEqual([c.text for c in claims], [s.text for s in expected])
        self.assertEqual([c.id for c in claims], ["C1", "C2"])
        self.assertEqual(model.calls[0][2]["evidence"], [e.model_dump() for e in fragments])
        self.assertIn("up to $5,000 включает ровно 5000", model.calls[0][1])
        self.assertIn(">$5,000 означает строго больше 5000", model.calls[0][1])

    def test_q017_range_remains_adjustable_guideline_in_prompt_and_result(self):
        model, _, _, _, _, claims = research_example()
        self.assertIn("две–четыре недели", claims[-1].text)
        self.assertIn("индивидуальным потребностям", claims[-1].text)
        self.assertIn("Обычный ориентир", claims[-1].text)
        self.assertIn("не учитывается в Workday", claims[1].text)
        instruction = model.calls[-1][1]
        self.assertIn("two to four weeks", instruction)
        self.assertIn("возможность индивидуальной корректировки срока", instruction)
        self.assertIn("Не превращай такой ориентир в обязательный минимум", instruction)


if __name__ == "__main__":
    unittest.main()
