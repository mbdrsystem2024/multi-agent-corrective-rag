import json
import unittest
from pathlib import Path

from src.corrective_rag.contracts import Claim, Conflict, Evidence, Finding, Requirement, Review
from src.corrective_rag.critic import accepted_claims, review


ROOT = Path(__file__).resolve().parents[1]
CASES = {row["id"]: row for row in json.loads(
    (ROOT / "eval/conflict_cases.json").read_text(encoding="utf-8")
)}


class StructuredModel:
    """No API, environment variables, retrieval or network access."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, schema, instruction, data):
        self.calls.append((schema, instruction, data))
        if not self.responses:
            raise AssertionError("Unexpected model call")
        return schema.model_validate(self.responses.pop(0))


def evidence(key, text, section="Правила", **metadata):
    return Evidence(
        id=key, text=text, section=section, source_file="rules.md",
        line_start=1, line_end=2, url="https://example.test/rules", **metadata,
    )


class CriticTests(unittest.TestCase):
    def setUp(self):
        self.requirements = [Requirement(id="r1", text="Лимит компенсации", query="monitor limit")]
        self.claims = [Claim(
            id="c1", text="Максимальная компенсация — 300 долларов.",
            requirement_ids=["r1"], evidence_ids=["e2"],
        )]
        self.sources = [
            evidence("e1", "Для сотрудника в США лимит компенсации за монитор — 200 долларов."),
            evidence("e2", "Для сотрудника в США лимит компенсации за монитор — 300 долларов."),
        ]

    def conflict(self, **changes):
        data = dict(
            types=["quantitative_contradictions"], requirement_ids=["r1"],
            claim_ids=["c1"], evidence_ids=["e1", "e2"],
            description="e1: 200 долларов; e2: 300 долларов для одной группы.",
            resolved=True, resolution="e2 имеет приоритет над e1.",
        )
        data.update(changes)
        return Conflict(**data)

    def response(self, conflict=None):
        return Review(
            findings=[Finding(claim_id="c1", verdict="supported", supported_ids=["e2"], reason="Лимит в e2.")],
            conflicts=[conflict if conflict is not None else self.conflict()],
        ).model_dump()

    def check(self, **changes):
        data = dict(
            conflict_index=0, approved=True, basis="priority", evidence_id="e3",
            quote="Политика Б имеет приоритет над политикой А для компенсации мониторов в США.",
            reason="Правило прямо выбирает политику Б для того же расхода и группы.",
        )
        data.update(changes)
        return {"checks": [data]}

    def run_review(self, model, sources=None, prior=None):
        return review(
            model, "Каков лимит компенсации за монитор в США?", self.requirements,
            self.claims, self.sources if sources is None else sources, prior,
        )

    def test_new_priority_fragment_resolves_old_conflict_and_keeps_both_sides(self):
        prior = Review(findings=[], conflicts=[self.conflict(resolved=False, resolution="")])
        rule = evidence("e3", self.check()["checks"][0]["quote"])
        model = StructuredModel(self.response(), self.check())
        snapshots = ([item.model_dump() for item in self.sources], prior.model_dump())
        report = self.run_review(model, self.sources + [rule], prior)
        self.assertEqual(len(report.conflicts), 1)
        issue = report.conflicts[0]
        self.assertTrue(issue.resolved)
        self.assertEqual(issue.evidence_ids, ["e1", "e2", "e3"])
        self.assertIn(rule.text, issue.resolution)
        self.assertEqual([item.id for item in accepted_claims(self.claims, report)], ["c1"])
        self.assertEqual(model.calls[0][2]["prior_unresolved_conflicts"][0]["evidence_ids"], ["e1", "e2"])
        self.assertEqual(snapshots, ([item.model_dump() for item in self.sources], prior.model_dump()))

    def test_unsupported_choice_stays_open_and_blocks_supported_claim(self):
        model = StructuredModel(self.response(), self.check(approved=False, basis="none", evidence_id="", quote=""))
        report = self.run_review(model)
        self.assertFalse(report.conflicts[0].resolved)
        self.assertEqual(report.conflicts[0].evidence_ids, ["e1", "e2"])
        self.assertEqual(accepted_claims(self.claims, report), [])

    def test_date_title_and_authority_do_not_supply_priority(self):
        sources = [self.sources[0], self.sources[1].model_copy(update={
            "section": "Новая корпоративная политика 2026", "effective_date": "2026-01-01",
            "authority": "board",
        })]
        model = StructuredModel(self.response(), self.check(
            evidence_id="e2", quote=sources[1].text,
        ))
        self.assertFalse(self.run_review(model, sources).conflicts[0].resolved)

    def test_unknown_source_fabricated_quote_and_quote_without_rule_are_rejected(self):
        rule = evidence("e3", self.check()["checks"][0]["quote"])
        invalid = [
            self.check(evidence_id="unknown"),
            self.check(quote=rule.text + " Это выдуманное продолжение."),
            self.check(quote=""),
            self.check(evidence_id="e2", quote=self.sources[1].text),
            self.check(approved=False),
            self.check(basis="none"),
        ]
        for check in invalid:
            with self.subTest(check=check):
                model = StructuredModel(self.response(), check)
                self.assertFalse(self.run_review(model, self.sources + [rule]).conflicts[0].resolved)

    def test_priority_or_exception_for_other_scope_does_not_resolve_conflict(self):
        for text, basis in [
            ("Политика Б имеет приоритет над политикой А только для сотрудников Канады.", "priority"),
            ("Исключение из политики А действует только для оплаты дороги.", "exception"),
            ("Этот раздел заменяет редакцию инструкции по выплате премий.", "revision"),
        ]:
            with self.subTest(basis=basis):
                rule = evidence("e3", text)
                model = StructuredModel(self.response(), self.check(
                    approved=False, basis=basis, quote=text,
                    reason="Другая страна или действие; к компенсации монитора в США не относится.",
                ))
                self.assertFalse(self.run_review(model, self.sources + [rule]).conflicts[0].resolved)
                self.assertIn("тот же субъект", model.calls[1][1])

    def test_missing_duplicate_or_wrong_index_verification_leaves_conflict_open(self):
        check = self.check()["checks"][0]
        rule = evidence("e3", check["quote"])
        for checks in [[], [dict(check, conflict_index=99)], [check, check], [check, dict(check, approved=False)]]:
            with self.subTest(checks=checks):
                model = StructuredModel(self.response(), {"checks": checks})
                self.assertFalse(self.run_review(model, self.sources + [rule]).conflicts[0].resolved)

    def test_resolution_must_name_both_exact_source_ids(self):
        rule = evidence("e3", self.check()["checks"][0]["quote"])
        for resolution in ["Политика Б важнее.", "e2 имеет приоритет над e10.", "e1 верен."]:
            with self.subTest(resolution=resolution):
                model = StructuredModel(self.response(self.conflict(resolution=resolution)), self.check())
                self.assertFalse(self.run_review(model, self.sources + [rule]).conflicts[0].resolved)

    def test_c01_revision_and_c02_hierarchy_have_explicit_grounding(self):
        for key, basis, source_number in [("C01", "revision", 2), ("C02", "priority", 1)]:
            with self.subTest(case=key):
                case = CASES[key]
                sources = [evidence(f"e{i}", part["text"], part["section"])
                           for i, part in enumerate(case["fragments"], 1)]
                conflict = self.conflict(types=case["expected_types"])
                quote = sources[source_number - 1].text.split(". ")[0] + "."
                model = StructuredModel(self.response(conflict), self.check(
                    basis=basis, evidence_id=f"e{source_number}", quote=quote,
                ))
                report = review(model, case["question"], self.requirements, self.claims, sources)
                self.assertTrue(report.conflicts[0].resolved)
                self.assertEqual(report.conflicts[0].types, case["expected_types"])
                self.assertEqual(report.conflicts[0].evidence_ids, ["e1", "e2"])
                self.assertIn(quote, report.conflicts[0].resolution)

    def test_explicit_exception_for_needed_case_is_valid(self):
        text = "В порядке исключения из политики А для компенсации мониторов сотрудникам США применяется лимит политики Б."
        model = StructuredModel(self.response(), self.check(basis="exception", quote=text))
        self.assertTrue(self.run_review(model, self.sources + [evidence("e3", text)]).conflicts[0].resolved)

    def test_c03_through_c07_stay_open_with_original_type_ids_and_both_sides(self):
        for key in ["C03", "C04", "C05", "C06", "C07"]:
            with self.subTest(case=key):
                case = CASES[key]
                sources = [evidence(f"e{i}", part["text"], part["section"])
                           for i, part in enumerate(case["fragments"], 1)]
                conflict = self.conflict(types=case["expected_types"], resolved=False, resolution="")
                model = StructuredModel(self.response(conflict))
                report = review(model, case["question"], self.requirements, self.claims, sources)
                self.assertFalse(report.conflicts[0].resolved)
                self.assertEqual(report.conflicts[0].types, case["expected_types"])
                self.assertEqual(report.conflicts[0].evidence_ids, ["e1", "e2"])
                self.assertEqual(len(model.calls), 1)

    def test_c08_c09_c10_compatible_rules_allow_both_claims(self):
        for key in ["C08", "C09", "C10"]:
            with self.subTest(case=key):
                case = CASES[key]
                sources = [evidence(f"e{i}", part["text"], part["section"])
                           for i, part in enumerate(case["fragments"], 1)]
                claims = [Claim(id=f"c{i}", text=item.text, requirement_ids=["r1"], evidence_ids=[item.id])
                          for i, item in enumerate(sources, 1)]
                model = StructuredModel({
                    "findings": [dict(claim_id=item.id, verdict="supported", supported_ids=item.evidence_ids, reason="Своя область применения.")
                                 for item in claims], "conflicts": [],
                })
                report = review(model, case["question"], self.requirements, claims, sources)
                self.assertEqual(report.conflicts, [])
                self.assertEqual(accepted_claims(claims, report), claims)
                self.assertIn("США и Канады", model.calls[0][1])
                self.assertIn("срок подачи отчёта и срок одобрения", model.calls[0][1])
                self.assertEqual(len(model.calls), 1)

    def test_open_conflict_survives_omission_and_empty_retrieval(self):
        prior = Review(findings=[], conflicts=[self.conflict(resolved=False, resolution="")])
        for sources in [self.sources, []]:
            with self.subTest(empty=not sources):
                model = StructuredModel(dict(findings=[], conflicts=[])) if sources else StructuredModel()
                report = self.run_review(model, sources, prior)
                self.assertEqual(len(report.conflicts), 1)
                self.assertFalse(report.conflicts[0].resolved)
                self.assertEqual(report.conflicts[0].evidence_ids, ["e1", "e2"])
                self.assertEqual(report.conflicts[0].requirement_ids, ["r1"])
                self.assertEqual(accepted_claims(self.claims, report), [])

    def test_prior_conflict_is_not_closed_by_losing_one_side(self):
        prior = Review(findings=[], conflicts=[self.conflict(resolved=False, resolution="")])
        rule = evidence("e3", self.check()["checks"][0]["quote"])
        proposal = self.conflict(evidence_ids=["e2", "e3"], resolution="e2 и e3 подтверждают новый лимит.")
        model = StructuredModel(self.response(proposal), self.check())
        report = self.run_review(model, self.sources + [rule], prior)
        self.assertTrue(any(not item.resolved and {"e1", "e2"}.issubset(item.evidence_ids) for item in report.conflicts))
        self.assertEqual(accepted_claims(self.claims, report), [])

    def test_old_claim_ids_are_remapped_by_sources_on_retry(self):
        prior = Review(findings=[], conflicts=[self.conflict(
            resolved=False, resolution="", requirement_ids=[], claim_ids=["old-c1"],
        )])
        model = StructuredModel(dict(findings=[], conflicts=[]))
        report = self.run_review(model, prior=prior)
        self.assertEqual(report.conflicts[0].claim_ids, ["c1"])
        self.assertEqual(report.conflicts[0].requirement_ids, ["r1"])

        rule = evidence("e3", self.check()["checks"][0]["quote"])
        model = StructuredModel(self.response(), self.check())
        resolved = self.run_review(model, self.sources + [rule], prior)
        self.assertEqual(len(resolved.conflicts), 1)
        self.assertTrue(resolved.conflicts[0].resolved)

    def test_unknown_ids_are_filtered_and_findings_require_current_sources(self):
        claims = [self.claims[0].model_copy(update={"evidence_ids": ["unknown"]})]
        conflict = self.conflict(
            types=["quantitative_contradictions", "invented", "quantitative_contradictions"],
            claim_ids=["c1", "ghost"], requirement_ids=["r1", "ghost"],
            evidence_ids=["e1", "e2", "unknown", "e1"], resolved=False,
        )
        response = self.response(conflict)
        response["findings"][0]["supported_ids"] = ["unknown"]
        model = StructuredModel(response)
        report = review(model, "Лимит?", self.requirements, claims, self.sources)
        self.assertEqual(report.findings[0].verdict, "unsupported")
        self.assertEqual(report.findings[0].supported_ids, [])
        self.assertEqual(report.conflicts[0].types, ["quantitative_contradictions"])
        self.assertEqual(report.conflicts[0].evidence_ids, ["e1", "e2"])
        self.assertEqual(report.conflicts[0].claim_ids, ["c1"])
        self.assertEqual(report.conflicts[0].requirement_ids, ["r1"])

    def test_one_valid_side_cannot_form_conflict(self):
        model = StructuredModel(self.response(self.conflict(evidence_ids=["e1", "unknown"])))
        self.assertEqual(self.run_review(model).conflicts, [])
        self.assertEqual(len(model.calls), 1)


if __name__ == "__main__":
    unittest.main()
