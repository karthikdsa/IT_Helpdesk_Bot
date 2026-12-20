import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda
from langsmith import tracing_context

from evals.run_evals import Scores, metrics, retrieval
from src import ROOT
from src.chains import Answer, Chains, Claim, Grade, Plan, make_chains
from src.graph import build_graph, turn
from src.ingest import build
from src.retriever import load


class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(tracing_context(enabled=False))
        tmp = cls.enterClassContext(TemporaryDirectory())
        path = Path(tmp) / "kb.zip"
        fake = DeterministicFakeEmbedding(size=32)
        build(ROOT / "data", path, fake, "fake")
        cls.search = load(path, 3, fake, "fake")

    def setUp(self):
        def plan(inputs):
            msg = inputs["message"]
            route = {"IT-1001": "status", "draft": "draft"}.get(msg, "search")
            if msg == "again?" and "NW-809" in inputs["history"]:
                msg = "NW-809"
            return Plan(route=route, ticket_id="IT-1001", question=msg)

        def grade(inputs):
            relevant = "NW-809" in inputs["question"] and "NW-809" in inputs["passage"]
            return Grade(relevant=relevant, reason="Match by error code")

        def answer(inputs):
            cid = "vpn.md#0" if "bad" not in inputs["question"] else "mail.md#0"
            return Answer(
                claims=[
                    Claim(
                        statement="Select West.",
                        chunk_id=cid,
                        quote="select the West gateway",
                    )
                ]
            )

        self.chains = Chains(
            RunnableLambda(plan),
            RunnableLambda(lambda _: "NW-809"),
            RunnableLambda(grade),
            RunnableLambda(answer),
        )
        self.graph = build_graph(self.search, self.chains)

    def test_bind_openai(self):
        with patch.dict("os.environ", OPENAI_API_KEY="offline-test-placeholder"):
            self.assertIsInstance(make_chains(), Chains)

    def test_labels_and_retrieval(self):
        cases = json.loads((ROOT / "evals/dataset.json").read_text(encoding="utf-8"))
        for case in cases:
            self.assertTrue(set(case["expected"]) <= {d.id for d in self.search.docs})
        self.assertEqual(self.search.invoke("NW-809")[0].id, "vpn.md#0")
        self.assertEqual(retrieval(["a", "c"], {"a", "b"}, 2)["f1@2"], 0.5)

    def test_history_and_isolation(self):
        state = turn(self.graph, "NW-809", "one")
        self.assertIn("[vpn.md#0]", state["response"])
        self.assertEqual(turn(self.graph, "again?", "one")["outcome"], "answered")
        isolated = turn(self.graph, "again?", "two")
        self.assertEqual(len(isolated["attempts"]), 3)
        self.assertEqual(isolated["outcome"], "escalated")
        self.assertIn("not submitted", isolated["response"])
        self.assertEqual(turn(self.graph, "NW-809", "two")["retry_count"], 0)

    def test_invalid_citation_and_tools(self):
        graph = build_graph(self.search, self.chains, max_retries=0)
        state = turn(graph, "bad NW-809", "test")
        self.assertEqual(state["outcome"], "escalated")
        self.assertEqual(len(state["attempts"]), 1)
        self.assertIn("In progress", turn(graph, "IT-1001", "test")["response"])
        self.assertEqual(turn(graph, "draft", "test")["attempts"], [])

    def test_metrics(self):
        judge = RunnableLambda(
            lambda _: Scores(groundedness=1, completeness=0.5, answer_relevance=1)
        )
        case = {"expected": ["vpn.md#0"], "question": "NW-809", "reference": "West"}
        state = turn(self.graph, "NW-809", "session")
        self.assertEqual(metrics(case, state, judge, 3)["completeness"], 0.5)
        self.assertEqual(
            metrics({"expected": []}, state, judge, 3)["hallucination_rate"], 1
        )
        state = turn(self.graph, "unknown", "session")
        self.assertEqual(metrics(case, state, judge, 3)["false_escalation_rate"], 1)

    def test_retry_success(self):
        from langchain_core.documents import Document
        from langchain_core.retrievers import BaseRetriever

        backend = self.search

        class MissOnce(BaseRetriever):
            def _get_relevant_documents(self, query: str) -> list[Document]:
                return backend.invoke(query) if query == "NW-809" else []

        graph = build_graph(MissOnce(), self.chains)
        state = turn(graph, "VPN NW-809", "retry")
        self.assertEqual(state["retry_count"], 1)
        self.assertEqual(state["outcome"], "answered")
        self.assertEqual(state["question"], "VPN NW-809")

    def test_evaluation_runner(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from evals import run_evals

        output = StringIO()
        with (
            patch.object(run_evals, "load", return_value=self.search),
            patch.object(run_evals, "build_graph", return_value=self.graph),
            patch.object(run_evals, "ChatOpenAI") as model,
            redirect_stdout(output),
        ):
            model.return_value.with_structured_output.return_value = RunnableLambda(
                lambda _: Scores(groundedness=1, completeness=1, answer_relevance=1)
            )
            run_evals.main()
        self.assertIn('"hallucination_rate"', output.getvalue())
        self.assertIn('"false_escalation_rate"', output.getvalue())
