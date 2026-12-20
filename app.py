"""Run with streamlit run app.py from the project root."""

import logging
import os
from html import escape
from uuid import uuid4

import streamlit as st
from openai import AuthenticationError, RateLimitError

from src import INDEX, ROOT
from src.graph import State, build_graph, turn
from src.preview import preview

st.set_page_config(
    page_title="ITSKA · IT support",
    page_icon=":material/support_agent:",
    initial_sidebar_state="expanded",
)
st.html(ROOT / "ui.css")
session = st.session_state
live = bool(os.getenv("OPENAI_API_KEY", "").strip()) and INDEX.is_file()
examples = [
    ("vpn_lock", "Fix a VPN error", "How do I fix VPN error NW-809?"),
    ("laptop_mac", "Borrow a laptop", "How do I reserve a loaner laptop?"),
    ("verified_user", "Understand MFA", "Why do I need multi-factor authentication?"),
    ("confirmation_number", "Check a ticket", "What is the status of ticket IT-1001?"),
]


def new_chat() -> None:
    session.active = uuid4().hex
    session.chats[session.active] = []


if "chats" not in session or session.live != live:
    session.live = live
    session.chats = {}
    session.pop("graph", None)
    new_chat()


def plain(text: str) -> None:
    st.html(f'<div class="message">{escape(text)}</div>')


def display(result: State, key: str) -> None:
    with st.chat_message("assistant", avatar=":material/support_agent:"):
        kind = result["outcome"]
        if kind == "escalated":
            st.warning(
                "I couldn't verify an answer. Review the draft below before sharing it."
            )
        elif kind == "answered":
            st.caption("Knowledge base" if live else "Matching sample article")
        plain(result["response"])
        if kind in {"draft", "escalated"}:
            st.download_button(
                "Download draft",
                result["response"],
                "it-ticket.txt",
                mime="text/plain",
                key=key,
                icon=":material/download:",
            )
        cited = [
            d
            for d in result["passed"]
            if f"[{d.metadata['chunk_id']}]" in result["response"]
        ]
        if cited:
            with st.expander(
                f"View sources ({len(cited)})", icon=":material/library_books:"
            ):
                for doc in cited:
                    st.code(doc.metadata["chunk_id"], language=None)
                    plain(doc.page_content)
        if result["attempts"]:
            with st.expander("Search history", icon=":material/manage_search:"):
                for i, attempt in enumerate(result["attempts"], 1):
                    plain(f"{i}. {attempt['query']}")
                    st.caption(f"{len(attempt['ids'])} passages checked")


with st.sidebar:
    st.html('<div class="brand"><span>i</span> ITSKA</div>')
    st.button(
        "New chat",
        icon=":material/add:",
        type="primary",
        width="stretch",
        on_click=new_chat,
        disabled=not session.chats[session.active],
    )
    st.space("small")
    st.caption("RECENT CHATS")
    recent = [k for k, rows in session.chats.items() if rows]
    if not recent:
        st.caption("Your chats will appear here.")
    for thread in reversed(recent):
        label = (
            "".join(
                c if c.isalnum() or c in " -?." else " "
                for c in session.chats[thread][0][0]
            ).strip()
            or "Conversation"
        )
        if st.button(
            label[:34] + ("…" if len(label) > 34 else ""),
            icon=":material/chat_bubble_outline:",
            key=thread,
            type="secondary" if thread == session.active else "tertiary",
            width="stretch",
        ):
            session.active = thread
            st.rerun()
    st.divider()
    if live:
        st.badge(
            "Knowledge base connected", icon=":material/check_circle:", color="green"
        )
    else:
        st.badge("Offline preview", icon=":material/visibility:", color="orange")
        st.caption("Try the sample articles with keyword search. AI is off.")
        with st.expander("Connect the assistant"):
            st.write(
                "Set OPENAI_API_KEY in .env, build the index, then restart Streamlit."
            )
            st.code("python -m src.ingest", language="bash")
    st.caption("Ticket status is simulated. Drafts are never submitted.")
    st.caption("Avoid entering passwords or one-time codes.")


rows = session.chats[session.active]
question = None
if not rows:
    st.html("""
    <div class="welcome">
      <svg width="78" height="78" viewBox="0 0 80 80" aria-hidden="true">
        <circle cx="40" cy="40" r="39" fill="#f1efff"/>
        <path d="M22 43V37a18 18 0 0136 0v14q0 10-15 10" fill="none" stroke="#5946d9" stroke-width="4" stroke-linecap="round"/>
        <rect x="17" y="36" width="12" height="19" rx="5" fill="#5946d9"/>
        <rect x="51" y="36" width="12" height="19" rx="5" fill="#5946d9"/>
        <rect x="35" y="57" width="12" height="7" rx="3.5" fill="#5946d9"/>
      </svg>
      <h1>How can I help with IT?</h1>
      <p>Describe an issue, look up a policy, or check a support ticket.</p>
    </div>""")
    with st.container(key="suggestions"):
        for pair in (examples[:2], examples[2:]):
            for col, (icon, title, prompt) in zip(st.columns(2), pair, strict=True):
                if col.button(
                    f"**{title}**\n\n{prompt}",
                    icon=f":material/{icon}:",
                    width="stretch",
                ):
                    question = prompt
else:
    for i, (message, result) in enumerate(rows):
        with st.chat_message("user", avatar=":material/person:"):
            plain(message)
        display(result, f"{session.active}-{i}")

typed = st.chat_input("Ask IT support or paste an error code…", max_chars=3000)
if typed:
    question = typed.strip()
if question:
    with st.chat_message("user", avatar=":material/person:"):
        plain(question)
    with st.spinner("Checking IT support resources…"):
        try:
            if live:
                if "graph" not in session:
                    session.graph = build_graph()
                response = turn(session.graph, question, session.active)
            else:
                response = preview(question, rows[-1][1]["passed"] if rows else [])
        except AuthenticationError:
            st.error(
                "OpenAI authentication failed. Check the server key and restart the app."
            )
        except RateLimitError:
            st.error(
                "The model is at its usage limit. Try again later or check your quota."
            )
        except Exception as exc:  # noqa: BLE001 - avoid leaking provider payloads into the UI
            logging.getLogger(__name__).error(
                "Support request failed (%s)", type(exc).__name__
            )
            st.error(
                "Request failed. Check the connection and knowledge index, then retry."
            )
        else:
            rows.append((question, response))
            st.rerun()
