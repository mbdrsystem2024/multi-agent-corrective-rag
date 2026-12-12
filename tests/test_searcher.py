import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.corrective_rag import retrieval
from src.corrective_rag.contracts import (
    Evidence, EvidenceSelection, Requirement, SearchSelection,
)


def evidence(chunk_id, line_start=3):
    return Evidence(
        id=chunk_id, text=f"Exact source text for {chunk_id}.",
        section="Policy / Scope", source_file="data/raw/policy.txt",
        line_start=line_start, line_end=line_start + 2,
        url="https://example.test/policy", effective_date="2026-01-01",
        authority="People Group",
    )


class StubRetriever:
    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = []

    def search(self, queries, k):
        self.calls.append((list(queries), k))
        return self.candidates.get(queries[0], [])[:k]


class StructuredModelStub:
    def __init__(self, selections):
        self.response = SearchSelection(selections=[
            EvidenceSelection(query_id=query_id, evidence_ids=ids)
            for query_id, ids in selections
        ])
        self.calls = []

    def generate(self, schema, instruction, data):
        if schema is not SearchSelection:
            raise AssertionError("Searcher must request structured SearchSelection.")
        self.calls.append((instruction, data))
        return self.response


class SearcherTests(unittest.TestCase):
    def test_selection_keeps_exact_ids_lines_and_per_query_limit(self):
        chunks = {key: evidence(f"policy.txt:{key}", key * 10) for key in range(1, 7)}
        retriever = StubRetriever({
            "first": [chunks[key] for key in (1, 2, 3)],
            "second": [chunks[key] for key in (3, 4, 5, 6)],
        })
        model = StructuredModelStub([
            ("S1", ["policy.txt:4", "invented:1", "policy.txt:2",
                    "policy.txt:2", "policy.txt:1", "policy.txt:3"]),
            ("S2", ["policy.txt:6", "policy.txt:3", "policy.txt:5"]),
            ("S99", ["policy.txt:5"]),
        ])
        requirement = Requirement(id="R1", text="Check policy scope", query="first")

        result = retrieval.search(
            model, retriever, "Which policy applies?", [requirement],
            ["first", "second"], 2,
        )

        self.assertEqual([item.id for item in result], [
            "policy.txt:2", "policy.txt:1", "policy.txt:6", "policy.txt:3",
        ])
        for actual, key in zip(result, (2, 1, 6, 3), strict=True):
            self.assertIs(actual, chunks[key])
            self.assertEqual(actual.model_dump(), chunks[key].model_dump())
        self.assertEqual(retriever.calls, [(["first"], 4), (["second"], 4)])
        self.assertEqual(len(model.calls), 1)
        data = model.calls[0][1]
        self.assertEqual(data["question"], "Which policy applies?")
        self.assertEqual(data["requirements"], [requirement.model_dump()])
        self.assertEqual(data["k"], 2)
        self.assertEqual(data["queries"][0]["candidate_ids"], [
            "policy.txt:1", "policy.txt:2", "policy.txt:3",
        ])
        self.assertEqual(
            {item["id"] for item in data["evidence"]},
            {item.id for item in chunks.values()},
        )

    def test_empty_candidates_skip_model(self):
        for queries in ([], ["missing"]):
            with self.subTest(queries=queries):
                model = StructuredModelStub([])
                self.assertEqual(
                    retrieval.search(model, StubRetriever({}), "Question", [], queries, 8), [],
                )
                self.assertEqual(model.calls, [])

    def test_model_can_reject_all_candidates(self):
        retriever = StubRetriever({"query": [evidence("policy.txt:1")]})
        model = StructuredModelStub([("S1", [])])
        self.assertEqual(retrieval.search(model, retriever, "Question", [], ["query"], 8), [])
        self.assertEqual(len(model.calls), 1)

    def test_candidate_pool_is_bounded(self):
        retriever = StubRetriever({"query": [evidence(f"policy.txt:{i}") for i in range(30)]})
        model = StructuredModelStub([])
        retrieval.search(model, retriever, "Question", [], ["query"], 20)
        self.assertEqual(retriever.calls, [(["query"], 16)])
        self.assertEqual(len(model.calls[0][1]["evidence"]), 16)

    def test_invalid_k_is_rejected_before_retrieval_or_model(self):
        for k in (0, -1):
            with self.subTest(k=k):
                retriever = StubRetriever({})
                model = StructuredModelStub([])
                with self.assertRaises(ValueError):
                    retrieval.search(model, retriever, "Question", [], ["query"], k)
                self.assertEqual(retriever.calls, [])
                self.assertEqual(model.calls, [])


class NormalizedIndexTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        raw = self.root / "data/raw"
        raw.mkdir(parents=True)
        (raw / "workspace.txt").write_text(
            "Co-working Reimbursement\n\nCosts are covered during leave.\n"
            "Submit the receipt for approval.\n", encoding="utf-8",
        )
        (raw / "hardware.txt").write_text(
            "Equipment\n\nHardware purchases require approval.\n", encoding="utf-8",
        )
        with (raw / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["file", "page_url"])
            writer.writeheader()
            for name in ("workspace", "hardware"):
                writer.writerow({"file": f"{name}.txt", "page_url": f"https://example.test/{name}"})
        self.index = self.root / "index"
        # Exercise real Chroma queries in memory so Windows file locks cannot
        # interfere with cleanup of the temporary corpus.
        self.client = retrieval.chromadb.EphemeralClient()
        client_patch = patch.object(retrieval.chromadb, "PersistentClient", return_value=self.client)
        client_patch.start()
        self.addCleanup(client_patch.stop)

    def test_real_chroma_finds_normalized_heading_and_keeps_citations(self):
        retriever = retrieval.HandbookRetriever(self.index, self.root)
        for query in (
            "reimbursing coworking", "reimbursed co-working",
            "CO WORKING REIMBURSEMENTS", "reimburse co\u2011working",
        ):
            with self.subTest(query=query):
                found = retriever.search([query], 1)
                self.assertEqual(len(found), 1)
                item = found[0]
                self.assertEqual(item.id, "workspace.txt:1")
                self.assertEqual(item.source_file, "data/raw/workspace.txt")
                self.assertEqual(item.section, "Co-working Reimbursement")
                self.assertEqual((item.line_start, item.line_end), (3, 4))
                self.assertEqual(item.text, "Costs are covered during leave.\nSubmit the receipt for approval.")
                self.assertEqual(item.url, "https://example.test/workspace")
        self.assertEqual(retriever.search(["unknownxyz"], 1), [])

        model = StructuredModelStub([("S1", ["workspace.txt:1"])])
        requirement = Requirement(
            id="R1", text="Find the coworking reimbursement policy",
            query="reimbursing coworking approval",
        )
        selected = retrieval.search(
            model, retriever, "How is coworking reimbursed?", [requirement],
            [requirement.query], 1,
        )
        self.assertEqual([item.id for item in selected], ["workspace.txt:1"])
        self.assertEqual(set(model.calls[0][1]["queries"][0]["candidate_ids"]), {
            "workspace.txt:1", "hardware.txt:1",
        })
        self.assertIs(selected[0], retriever.chunks["workspace.txt:1"])

    def test_index_version_uses_new_collection_without_changing_evidence(self):
        with patch.object(retrieval, "INDEX_VERSION", "lexical-v2"):
            old = retrieval.HandbookRetriever(self.index, self.root)
        current = retrieval.HandbookRetriever(self.index, self.root)
        self.assertNotEqual(current.collection.name, old.collection.name)
        self.assertNotEqual(current.fingerprint, old.fingerprint)
        self.assertEqual(current.chunks, old.chunks)
        self.assertEqual(current.collection.count(), len(current.chunks))


if __name__ == "__main__":
    unittest.main()
