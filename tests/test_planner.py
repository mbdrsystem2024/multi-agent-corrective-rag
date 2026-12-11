"""Isolated Planner checks: structured responses, no API calls or credentials.

The examples check Python processing and preservation of supplied aspects;
they do not measure whether a live LLM follows the decomposition instruction.
"""

import unittest

from src.corrective_rag.contracts import Plan, Requirement, Usage
from src.corrective_rag.planner import plan


class StructuredModelStub:
    def __init__(self, requirements):
        self.response = Plan.model_validate({"requirements": requirements})
        self.calls = []

    def generate(self, schema, instruction, data):
        self.calls.append((schema, instruction, data))
        if schema is not Plan:
            raise AssertionError("Planner must request a structured Plan")
        return self.response

    def usage(self):
        return Usage()


# Selected questions copied verbatim from questions.json. These neutral plans
# contain search aspects, not the reference answers from the dataset.
EXAMPLES = {
    "Q003": (
        "Какие требования к чекам по рабочим расходам действуют для сотрудников GitLab в США и за пределами США?",
        [
            {
                "text": "Требования к чекам по рабочим расходам для сотрудников в США",
                "query": "GitLab US team members expense receipt requirements",
            },
            {
                "text": "Требования к чекам по рабочим расходам для сотрудников за пределами США",
                "query": "GitLab non-US team members expense receipt requirements",
            },
        ],
    ),
    "Q009": (
        "Есть ли в GitLab годовой лимит на оплачиваемый отпуск PTO и какие согласования нужны для отпуска дольше 25 календарных дней подряд?",
        [
            {
                "text": "Наличие годового лимита на оплачиваемый отпуск PTO",
                "query": "GitLab PTO annual limit",
            },
            {
                "text": "Согласования отпуска PTO дольше 25 календарных дней подряд",
                "query": "GitLab PTO more than 25 consecutive calendar days approvals",
            },
        ],
    ),
    "Q014": (
        "Что должен сделать сотрудник GitLab при больничном на три последовательных дня и нужна ли справка от врача?",
        [
            {
                "text": "Действия сотрудника при больничном на три последовательных дня",
                "query": "GitLab sick leave three consecutive days reporting procedure",
            },
            {
                "text": "Необходимость справки от врача при больничном на три последовательных дня",
                "query": "GitLab sick leave three consecutive days doctor note requirement",
            },
        ],
    ),
}


class PlannerTests(unittest.TestCase):
    def test_compound_questions_preserve_separate_aspects_and_context(self):
        for question_id, (question, aspects) in EXAMPLES.items():
            with self.subTest(question_id=question_id):
                model = StructuredModelStub(aspects)

                result = plan(model, question)

                self.assertEqual(
                    result,
                    [Requirement(id=f"R{i}", **aspect)
                     for i, aspect in enumerate(aspects, 1)],
                )
                self.assertEqual(len(model.calls), 1)
                schema, instruction, data = model.calls[0]
                self.assertIs(schema, Plan)
                self.assertTrue(instruction.strip())
                self.assertEqual(data, {"question": question})

    def test_normalization_and_duplicates_do_not_consume_ids(self):
        model = StructuredModelStub([
            {"text": " \n\t ", "query": "irrelevant"},
            {"text": "  Правило\n для США\t", "query": "  GitLab\n US  receipts "},
            {"text": "ПРАВИЛО ДЛЯ США", "query": "alternate receipt query"},
            {"text": "Правило за пределами США", "query": " \t\n "},
            {"text": "Правило за пределами США", "query": "GitLab non-US receipts"},
            {"text": "правило за пределами сша", "query": "duplicate"},
        ])

        result = plan(model, "Вопрос")

        self.assertEqual(result, [
            Requirement(id="R1", text="Правило для США", query="GitLab US receipts"),
            Requirement(id="R2", text="Правило за пределами США", query="GitLab non-US receipts"),
        ])
        # Normalization must not mutate the structured model response.
        self.assertEqual(model.response.requirements[1].text, "  Правило\n для США\t")

    def test_shared_query_does_not_merge_distinct_requirements(self):
        aspects = EXAMPLES["Q014"][1]
        model = StructuredModelStub([
            {"text": aspect["text"], "query": "GitLab sick leave three consecutive days"}
            for aspect in aspects
        ])

        result = plan(model, EXAMPLES["Q014"][0])

        self.assertEqual([r.text for r in result], [a["text"] for a in aspects])
        self.assertEqual([r.id for r in result], ["R1", "R2"])

    def test_all_blank_parts_return_no_requirements(self):
        model = StructuredModelStub([
            {"text": " \t ", "query": "valid query"},
            {"text": "Требование", "query": "\n "},
        ])

        self.assertEqual(plan(model, "Вопрос"), [])

    def test_six_aspects_receive_contiguous_ids(self):
        model = StructuredModelStub([
            {"text": f"Аспект {i}", "query": f"GitLab policy aspect {i}"}
            for i in range(1, 7)
        ])

        self.assertEqual([r.id for r in plan(model, "Вопрос")],
                         [f"R{i}" for i in range(1, 7)])


if __name__ == "__main__":
    unittest.main()
