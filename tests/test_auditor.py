import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from corrective_rag.auditor import audit
from corrective_rag.contracts import (
    Audit, Claim, Conflict, CoverageItem, Evidence, Finding, Requirement,
    RequirementSpec, Review,
)


class StructuredModelStub:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, schema, instruction, data):
        self.calls.append((schema, instruction, data))
        if schema is not Audit:
            raise AssertionError(f"Unexpected schema: {schema}")
        return schema.model_validate(self.response.model_dump())


class AuditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "data/test_questions/questions.json"
        with path.open(encoding="utf-8") as stream:
            cls.case = next(item for item in json.load(stream) if item["id"] == "Q020")

    def setUp(self):
        self.question = self.case["question"]
        self.requirements = [
            Requirement(
                id="R1", text="Куда обратиться, если не хочется говорить с нарушителем напрямую?",
                query="GitLab harassment reporting",
            ),
            Requirement(
                id="R2", text="Кто проводит расследование и от чего зависит выбор исполнителя?",
                query="GitLab harassment investigation",
            ),
        ]
        self.evidence = [Evidence(
            id=f"E{item['line']}", text=item["quote"], section=self.case["source_section"],
            source_file=self.case["source_file"], line_start=item["line"], line_end=item["line"],
            url=item["github_url"],
        ) for item in self.case["evidence"]]
        self.claim = Claim(
            id="C1", text="Можно обратиться к Chief People Officer, Team Member Relations или People Business Partner.",
            requirement_ids=["R1"], evidence_ids=["E92"],
        )
        self.review = Review(findings=[Finding(
            claim_id="C1", verdict="supported", supported_ids=["E92"], reason="Указаны получатели обращения.",
        )], conflicts=[])
        self.full = CoverageItem(
            requirement_id="R1", status="full", claim_ids=["C1"], evidence_ids=["E92"],
        )
        self.gap = "impartial investigation investigator independent third party severity circumstances"

    def run_audit(self, response, requirements=None, claims=None, evidence=None, review=None):
        model = StructuredModelStub(response)
        result = audit(
            model, self.question, self.requirements if requirements is None else requirements,
            [self.claim] if claims is None else claims,
            self.evidence[:1] if evidence is None else evidence,
            self.review if review is None else review,
        )
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.calls[0][2]["question"], self.question)
        return result

    def test_q020_repeated_or_empty_query_targets_missing_investigator(self):
        for query in ("", "   ", self.requirements[1].query,
                      " GITLAB, harassment investigation! ", self.question,
                      self.requirements[1].text, self.requirements[0].query):
            with self.subTest(query=query):
                _, rows = self.run_audit(Audit(rows=[self.full, CoverageItem(
                    requirement_id="R2", status="missing", missing=self.gap, query=query,
                )]))
                self.assertEqual([row.status for row in rows], ["full", "missing"])
                self.assertEqual(rows[0].claim_ids, ["C1"])
                self.assertEqual(rows[0].evidence_ids, ["E92"])
                self.assertEqual(rows[0].query, "")
                self.assertNotEqual(rows[1].query, self.requirements[1].query)
                self.assertIn(self.gap, rows[1].query)

    def test_q020_specific_new_query_is_preserved(self):
        query = "GitLab impartial investigation People Business Partner independent third party severity"
        _, rows = self.run_audit(Audit(rows=[self.full, CoverageItem(
            requirement_id="R2", status="missing", missing=self.gap, query=f" {query} ",
        )]))
        self.assertEqual(rows[1].query, query)

    def test_q020_research_pass_closes_only_gap(self):
        investigator = Claim(
            id="C2", text="Беспристрастное расследование ведёт People Business Partner либо независимая сторона в зависимости от серьёзности и обстоятельств жалобы.",
            requirement_ids=["R2"], evidence_ids=["E93"],
        )
        review = Review(findings=[*self.review.findings, Finding(
            claim_id="C2", verdict="supported", supported_ids=["E93"], reason="Указаны исполнитель и условия выбора.",
        )], conflicts=[])
        _, rows = self.run_audit(Audit(rows=[self.full, CoverageItem(
            requirement_id="R2", status="full", claim_ids=["C2"], evidence_ids=["E93"],
        )]), claims=[self.claim, investigator], evidence=self.evidence, review=review)
        self.assertEqual([row.status for row in rows], ["full", "full"])
        self.assertEqual(rows[1].evidence_ids, ["E93"])
        self.assertTrue(all(not row.query and not row.missing for row in rows))

    def test_omitted_investigator_gets_id_and_cannot_inherit_reporting_coverage(self):
        expanded, rows = self.run_audit(Audit(rows=[self.full, CoverageItem(
            requirement_id="R2", status="full", claim_ids=["C1"], evidence_ids=["E92"],
        )], omitted=[RequirementSpec(
            text=self.requirements[1].text,
            query="GitLab impartial investigation independent third party severity circumstances",
        )]), requirements=self.requirements[:1])
        self.assertEqual([item.id for item in expanded], ["R1", "R2"])
        self.assertEqual([row.status for row in rows], ["full", "missing"])
        self.assertEqual(rows[1].claim_ids, [])
        self.assertIn("impartial investigation", rows[1].query)

    def test_omitted_ids_do_not_collide_and_blank_or_duplicate_aspects_are_ignored(self):
        existing = self.requirements[0].model_copy(update={"id": "R3"})
        expanded, rows = self.run_audit(Audit(rows=[], omitted=[
            RequirementSpec(text="  ", query=" "),
            RequirementSpec(text=existing.text.upper(), query="duplicate"),
            RequirementSpec(text=self.requirements[1].text, query=" "),
            RequirementSpec(text=f" {self.requirements[1].text.upper()} ", query="duplicate"),
        ]), requirements=[self.requirements[0], existing])
        self.assertEqual([item.id for item in expanded], ["R1", "R3", "R4"])
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row.status == "missing" and row.query.strip() for row in rows))
        self.assertIn(self.requirements[1].text, rows[-1].query)

    def test_absent_coverage_row_has_aspect_specific_query(self):
        _, rows = self.run_audit(Audit(rows=[self.full]))
        self.assertEqual(rows[1].status, "missing")
        self.assertIn(self.requirements[1].text, rows[1].query)
        self.assertNotEqual(rows[1].query, self.requirements[1].query)

    def test_unknown_or_wrong_aspect_citations_cannot_cover_requirement(self):
        for claim_ids, evidence_ids in ((["ghost"], ["E92"]), (["C1"], ["ghost"]), (["C1"], ["E92"])):
            with self.subTest(claim_ids=claim_ids, evidence_ids=evidence_ids):
                _, rows = self.run_audit(Audit(rows=[CoverageItem(
                    requirement_id="R2", status="full", claim_ids=claim_ids, evidence_ids=evidence_ids,
                )]))
                self.assertEqual(rows[1].status, "missing")

    def test_nonexistent_evidence_is_rejected_even_when_claim_and_critic_cite_it(self):
        claim = self.claim.model_copy(update={"evidence_ids": ["ghost"]})
        review = Review(findings=[Finding(
            claim_id="C1", verdict="supported", supported_ids=["ghost"], reason="Incorrect ID.",
        )], conflicts=[])
        _, rows = self.run_audit(Audit(rows=[self.full.model_copy(update={"evidence_ids": ["ghost"]})]),
                                 claims=[claim], review=review)
        self.assertEqual(rows[0].status, "missing")
        self.assertEqual(rows[0].evidence_ids, [])

    def test_rejected_claim_or_evidence_without_critic_support_cannot_cover(self):
        for verdict, ids in (("unsupported", ["E92"]), ("contradicted", ["E92"]), ("supported", [])):
            with self.subTest(verdict=verdict, ids=ids):
                review = Review(findings=[Finding(
                    claim_id="C1", verdict=verdict, supported_ids=ids, reason="Проверка основания.",
                )], conflicts=[])
                _, rows = self.run_audit(Audit(rows=[self.full]), review=review)
                self.assertEqual(rows[0].status, "missing")

    def test_acknowledged_lack_of_data_is_not_an_answer(self):
        for text in ("Недостаточно данных, чтобы установить исполнителя.",
                     "В источниках нет информации о расследовании.",
                     "Не удалось определить, кто проводит расследование.",
                     "Неизвестно, кто проводит расследование.",
                     "Фрагменты не содержат сведений об исполнителе."):
            with self.subTest(text=text):
                claim = self.claim.model_copy(update={"text": text})
                _, rows = self.run_audit(Audit(rows=[self.full]), claims=[claim])
                self.assertEqual(rows[0].status, "missing")
                self.assertEqual(rows[0].claim_ids, [])

    def test_row_cannot_claim_full_while_acknowledging_missing_information(self):
        _, rows = self.run_audit(Audit(rows=[self.full.model_copy(update={
            "missing": "Недостаточно данных об одном из условий.",
        })]))
        self.assertEqual(rows[0].status, "partial")
        self.assertTrue(rows[0].query)

    def test_negative_policy_statement_is_still_an_answer(self):
        claim = self.claim.model_copy(update={
            "text": "Разговаривать с нарушителем напрямую не обязательно; можно обратиться к People Business Partner.",
        })
        _, rows = self.run_audit(Audit(rows=[self.full]), claims=[claim])
        self.assertEqual(rows[0].status, "full")

    def test_unresolved_conflict_is_not_full_even_if_only_linked_by_claim_or_evidence(self):
        for links in ({"requirement_ids": ["R1"]}, {"claim_ids": ["C1"]}, {}):
            with self.subTest(links=links):
                review = Review(findings=self.review.findings, conflicts=[Conflict(
                    evidence_ids=["E92", "E93"], description="Конфликт правил.", resolved=False, **links,
                )])
                _, rows = self.run_audit(Audit(rows=[self.full]), evidence=self.evidence, review=review)
                self.assertEqual(rows[0].status, "partial")
                self.assertIn("приоритета", rows[0].missing)
                self.assertIn("приоритета", rows[0].query)

    def test_resolved_conflict_does_not_block_supported_answer(self):
        review = Review(findings=self.review.findings, conflicts=[Conflict(
            requirement_ids=["R1"], evidence_ids=["E92", "E93"],
            description="Конфликт разрешён.", resolved=True, resolution="Есть правило приоритета.",
        )])
        _, rows = self.run_audit(Audit(rows=[self.full]), review=review)
        self.assertEqual(rows[0].status, "full")

    def test_without_review_existing_evidence_can_cover(self):
        model = StructuredModelStub(Audit(rows=[self.full]))
        _, rows = audit(model, self.question, self.requirements, [self.claim], self.evidence, None)
        self.assertEqual(rows[0].status, "full")


if __name__ == "__main__":
    unittest.main()
