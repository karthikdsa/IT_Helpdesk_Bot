# ITSKA

[Complete code, module by module](SOURCE.md)

## Run in PowerShell

Use Python 3.11+ and uv. Python 3.12 was tested. Run these commands from the repository root.

```powershell
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set OPENAI_API_KEY in .env. Leave LANGSMITH_TRACING=false for local development. For tracing, set it to true and supply LANGSMITH_API_KEY and LANGSMITH_PROJECT. Model calls send content to OpenAI. Tracing can also send inputs, documents, history, and outputs to LangSmith. Use approved data and configure redaction before enabling tracing.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.ingest
.\.venv\Scripts\python.exe -m src.graph
```

Try “How do I reserve a loaner laptop?” followed by “When do I have to return it?” Also try “What is the status of IT-1001?” and “What is the home internet allowance?” Use /new for a new thread and /quit to exit.

```powershell
.\.venv\Scripts\python.exe -m evals.run_evals
```

Tests use deterministic embeddings, temporary files and local stand-ins. Ingestion, the CLI and evaluation require OpenAI credentials and incur usage charges. Evaluation emits one JSON record per case and a final macro average. If tracing is enabled, inspect itska-eval-case runs for inputs, outputs, scores, and child spans. Set JUDGE_MODEL to select a separate evaluator.

## Evaluation conventions

- The seven fictional examples cover error codes, concepts, a seeded follow-up, multiple sources and missing information. Each gets an isolated thread.
- Retrieval uses the final pre-grade ranking on answerable cases. Precision divides hits by K, recall by the number of gold IDs, and F1 is their harmonic mean. No search counts as zero. With one gold ID at K=3, perfect recall yields precision 1/3.
- A structured model judge scores support from cited evidence, coverage of reference facts and relevance on [0, 1]. Answerable cases without answers receive zeros. Review model judgments manually before setting thresholds.
- Hallucination rate conservatively counts every substantive KB answer on an unanswerable case. Safe escalation specifically tracks exhausted searches. False escalation counts ticket drafts on answerable cases.
- Use the sample data unchanged for the supplied labels. Rebuild after editing the corpus, splitter or embedding model. Update labels when source paths or character offsets change.

## Design and deployment

- The LCEL lookup and prompt pipelines are separate so LangGraph can inspect each grade, retry and route tools. Rewrites change the search string while grading and generation use the original resolved question. Two retries allow three retrieval attempts.
- Equal-weight reciprocal rank fusion combines up to 4K candidates per retriever without calibrating distances. BM25 ignores nonpositive scores, so common terms and tiny corpora can rely on dense search. The JSON corpus rebuilds BM25 at startup. Only load trusted local FAISS snapshots.
- Supply build_graph(retriever=...) with a BaseRetriever that returns Documents containing source and chunk_id. A parent lookup can map child hits back to labeled parents. A self-query wrapper can apply validated metadata filters to both rankings. A multi-query wrapper can fuse several Hybrid results by chunk_id. Apply authorization before returning any passages.
- IDs use relative path and zero-based character offset. The renderer checks that each quote occurs in a passed chunk. This does not prove that the statement follows from the quote.
- The CLI keeps six turns in the prompt. InMemorySaver keeps checkpoints in process memory. Use a durable checkpointer with retention and authenticated thread ownership for a shared service. Ticket status is fictional and drafts are never submitted. Integrate an authorized ticket backend with idempotency before enabling writes.
- langchain-community 0.4.2 emits a sunset warning. Loader and vector-store usage is isolated in ingest.py and retriever.py. Review migration options before upgrading the lock.

## Streamlit interface

Run from the project root after installing requirements.txt.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. Without a configured OpenAI key and index, the app offers an offline keyword preview of the five sample files in data/. It displays matching text verbatim and uses the ticket stubs. To use the full graph, set OPENAI_API_KEY in .env, run the ingestion command above, and restart Streamlit. Restart after rebuilding an index.

Each browser session has its own graph. New chat creates a separate thread. Select an earlier conversation in the sidebar to resume it. Reloading the browser may discard session history. Expand sources to read cited passages and search history to inspect retrieval attempts. Download ticket drafts as text for review. Ticket actions are simulated. Keep this local unless authentication and document access controls are in place.
