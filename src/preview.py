"""Offline sample article browser for installations awaiting credentials."""

import re

from langchain_core.documents import Document
from langsmith import tracing_context

from . import ROOT
from .graph import State
from .tools import check_ticket_status, create_escalation_ticket

TOPICS = {
    "vpn": r"vpn|nw-809",
    "print": r"print(?:er|ing)?|pr-42",
    "loaner": r"laptops?|loaners?",
    "mfa": r"mfa|multi-factor|second factor",
    "mail": r"mailbox(?:es)?",
}


def preview(message: str, previous: list[Document]) -> State:
    """Show verbatim sample articles only. Unknown codes get a draft."""
    query = message.casefold()
    ticket = re.search(r"\bit-\d+\b", query)
    result: State = {"passed": [], "attempts": []}
    with tracing_context(enabled=False):
        direct = bool(
            re.search(r"\b(draft|escalate|create|open|raise)\b", query)
            and ("ticket" in query or "escalate" in query)
        )
        if not direct and (ticket or "ticket status" in query):
            result["response"] = check_ticket_status.invoke(
                {"ticket_id": ticket.group().upper() if ticket else ""}
            )
            result["outcome"] = "status"
            return result

        codes = set(re.findall(r"\b[a-z]+-\d+\b", query))
        if not direct and codes <= {"nw-809", "pr-42"}:
            for topic, pattern in TOPICS.items():
                path = ROOT / "data" / f"{topic}.md"
                if re.search(rf"\b(?:{pattern})\b", query) and path.is_file():
                    cid = f"{path.name}#0"
                    result["passed"].append(
                        Document(
                            page_content=path.read_text(encoding="utf-8").strip()[
                                :1000
                            ],
                            metadata={"chunk_id": cid, "source": path.name},
                        )
                    )
            if not result["passed"] and re.search(r"\b(it|that|again|them)\b", query):
                result["passed"] = previous
        if result["passed"]:
            result["outcome"] = "answered"
            result["response"] = "\n\n".join(
                f"{d.page_content} [{d.metadata['chunk_id']}]" for d in result["passed"]
            )
        else:
            result["outcome"] = "draft" if direct else "escalated"
            result["response"] = create_escalation_ticket.invoke(
                {
                    "issue": message,
                    "summary": "Requested directly."
                    if direct
                    else "No matching sample article.",
                }
            )
    return result
