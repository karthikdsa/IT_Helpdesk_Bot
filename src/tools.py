from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, tool


def search_tool(retriever: BaseRetriever) -> BaseTool:
    @tool
    def search_kb(query: str) -> list[Document]:
        """Retrieve ranked knowledge base passages for a standalone query."""
        return retriever.invoke(query)

    return search_kb


@tool
def check_ticket_status(ticket_id: str) -> str:
    """Look up a fictional support ticket by ID."""
    statuses = {"IT-1001": "In progress", "IT-1002": "Resolved"}
    if not ticket_id:
        return "Please provide a ticket ID such as IT-1001."
    return f"Demo status for {ticket_id}: {statuses.get(ticket_id, 'Unknown ticket')}"


@tool
def create_escalation_ticket(issue: str, summary: str) -> str:
    """Prepare a local ticket draft. Never submit it."""
    return f"Ticket draft (not submitted)\nIssue: {issue}\nChecks: {summary}"
