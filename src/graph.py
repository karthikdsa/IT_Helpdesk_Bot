import json
import logging
import re
from typing import Literal, TypedDict
from uuid import uuid4
from langfuse.langchain import CallbackHandler
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from openai import OpenAIError

from . import MAX_RETRIES
from .chains import Answer, Chains, evidence, make_chains
from .retriever import load
from .tools import check_ticket_status, create_escalation_ticket, search_tool


class Attempt(TypedDict):
    query: str
    ids: list[str]
    reasons: dict[str, str]


class State(TypedDict, total=False):
    message: str
    history: list[tuple[str, str]]
    route: Literal["search", "status", "draft"]
    ticket_id: str
    question: str
    query: str
    retry_count: int
    attempts: list[Attempt]
    docs: list[Document]
    passed: list[Document]
    response: str
    outcome: Literal["answered", "escalated", "status", "draft"]


def render(answer: Answer, docs: list[Document]) -> str:
    sources = {d.metadata["chunk_id"]: d.page_content for d in docs}
    lines = []
    for claim in answer.claims:
        quote = claim.quote.strip()
        statement = claim.statement.strip()
        if (
            not quote
            or quote not in sources.get(claim.chunk_id, "")
            or not statement
            or "[" in statement
            or "]" in statement
        ):
            return ""
        lines.append(f"{statement} [{claim.chunk_id}]")
    return "\n".join(lines)


def build_graph(
    retriever: BaseRetriever | None = None,
    chains: Chains | None = None,
    max_retries: int = MAX_RETRIES,
) -> CompiledStateGraph:
    if max_retries < 0:
        raise ValueError("max_retries must be nonnegative")
    c = chains or make_chains()
    search = search_tool(retriever if retriever is not None else load())
    lookup = RunnableLambda(lambda s: {"query": s["query"]}) | search

    def plan(s: State) -> State:
        history = s.get("history", [])
        p = c.plan.invoke({"history": json.dumps(history), "message": s["message"]})
        ticket = p.ticket_id.upper()
        if (
            not re.fullmatch(r"IT-\d+", ticket)
            or ticket not in (s["message"] + json.dumps(history)).upper()
        ):
            ticket = ""
        question = p.question.strip() or s["message"]
        return {
            "route": p.route,
            "question": question,
            "query": question,
            "ticket_id": ticket,
            "retry_count": 0,
            "attempts": [],
            "docs": [],
            "passed": [],
            "response": "",
        }

    def retrieve(s: State) -> State:
        return {"docs": lookup.invoke(s)}

    def grade(s: State) -> State:
        docs = s["docs"]
        grades = c.grade.batch(
            [{"question": s["question"], "passage": evidence([d])} for d in docs],
            config={"max_concurrency": 4},
        )
        reasons = {
            d.metadata["chunk_id"]: g.reason for d, g in zip(docs, grades, strict=True)
        }
        attempt: Attempt = {
            "query": s["query"],
            "ids": list(reasons),
            "reasons": reasons,
        }
        return {
            "passed": [d for d, g in zip(docs, grades) if g.relevant],
            "attempts": [*s["attempts"], attempt],
        }

    def retry(s: State) -> State:
        query = c.retry.invoke(
            {"question": s["question"], "attempts": json.dumps(s["attempts"])}
        )
        return {
            "query": query.strip() or s["question"],
            "retry_count": s["retry_count"] + 1,
        }

    def answer(s: State) -> State:
        result = c.answer.invoke(
            {"question": s["question"], "context": evidence(s["passed"])}
        )
        response = render(result, s["passed"])
        return (
            {"response": response, "outcome": "answered"}
            if response
            else {"response": ""}
        )

    def fallback(s: State) -> str:
        return "retry" if s["retry_count"] < max_retries else "draft"

    def draft(s: State) -> State:
        checks = [
            f"{a['query']} -> {', '.join(a['ids']) or 'no matches'}"
            for a in s["attempts"]
        ]
        summary = (
            "Insufficient verified evidence. " + " | ".join(checks)
            if checks
            else "User requested a draft directly."
        )
        return {
            "response": create_escalation_ticket.invoke(
                {"issue": s["question"], "summary": summary}
            ),
            "outcome": "escalated" if checks else "draft",
        }

    def status(s: State) -> State:
        return {
            "response": check_ticket_status.invoke({"ticket_id": s["ticket_id"]}),
            "outcome": "status",
        }

    def remember(s: State) -> State:
        return {"history": [*s.get("history", []), (s["message"], s["response"])][-6:]}

    graph = StateGraph(State)
    for node in (plan, retrieve, grade, retry, answer, draft, status, remember):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges(
        "plan",
        lambda s: s["route"],
        {"search": "retrieve", "draft": "draft", "status": "status"},
    )
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        lambda s: "answer" if s["passed"] else fallback(s),
        ["answer", "retry", "draft"],
    )
    graph.add_edge("retry", "retrieve")
    graph.add_conditional_edges(
        "answer",
        lambda s: "remember" if s["response"] else fallback(s),
        ["remember", "retry", "draft"],
    )
    for name in ("draft", "status"):
        graph.add_edge(name, "remember")
    graph.add_edge("remember", END)
    return graph.compile(checkpointer=InMemorySaver()).with_config(
        recursion_limit=12 + 4 * max_retries
    )


def turn(graph: CompiledStateGraph, message: str, thread: str) -> State:
    return graph.invoke(
        {"message": message},
        config={
            "configurable": {"thread_id": thread},
            "callbacks": [CallbackHandler()],
            "metadata": {"langfuse_session_id": thread},
        },
    )


def main() -> None:
    graph = build_graph()
    thread = uuid4().hex
    while True:
        try:
            message = input("IT> ").strip()
            if message.lower() in {"/quit", "/exit"}:
                break
            if message == "/new":
                thread = uuid4().hex
            elif message:
                print(turn(graph, message, thread)["response"])
        except (KeyboardInterrupt, EOFError):
            break
        except (OpenAIError, OutputParserException, ValueError) as error:
            logging.getLogger(__name__).error(
                "Support request failed (%s). Please retry.", type(error).__name__
            )


if __name__ == "__main__":
    main()
