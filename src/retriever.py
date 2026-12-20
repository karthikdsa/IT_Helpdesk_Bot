"""Inject any BaseRetriever into the graph, including wrappers around Hybrid."""

import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import faiss
import numpy as np
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi

from . import EMBEDDING_MODEL, INDEX, TOP_K


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+(?:[.-]\w+)*", text.casefold())


class Hybrid(BaseRetriever):
    dense: BaseRetriever
    lexical: BM25Okapi
    docs: list[Document]
    k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        semantic = self.dense.invoke(
            query, config={"callbacks": run_manager.get_child()}
        )
        scores = self.lexical.get_scores(tokens(query))
        keywords = [
            self.docs[i]
            for i in np.argsort(-scores, kind="stable")[: 4 * self.k]
            if scores[i] > 0
        ]
        weights: Counter[str] = Counter()
        by_id = {}
        for ranking in (semantic, keywords):
            for rank, doc in enumerate(ranking, 1):
                cid = doc.metadata["chunk_id"]
                by_id[cid] = doc
                weights[cid] += 1 / (60 + rank)
        return [by_id[cid] for cid, _ in weights.most_common(self.k)]


def load(
    path: Path = INDEX,
    k: int = TOP_K,
    embeddings: Embeddings | None = None,
    model: str = EMBEDDING_MODEL,
) -> Hybrid:
    if k < 1:
        raise ValueError("k must be positive")
    with ZipFile(path) as archive:
        corpus = json.loads(archive.read("corpus.json"))
        if corpus["model"] != model:
            raise ValueError("Embedding model changed. Run python -m src.ingest")
        index = faiss.deserialize_index(
            np.frombuffer(archive.read("dense.faiss"), dtype="uint8")
        )
    docs = [
        Document(
            id=row["metadata"]["chunk_id"],
            page_content=row["text"],
            metadata=row["metadata"],
        )
        for row in corpus["rows"]
    ]
    mapping = {i: d.metadata["chunk_id"] for i, d in enumerate(docs)}
    if index.ntotal != len(docs) or len(set(mapping.values())) != len(docs):
        raise ValueError("Invalid index snapshot")
    store = FAISS(
        embeddings or OpenAIEmbeddings(model=model),
        index,
        InMemoryDocstore(dict(zip(mapping.values(), docs, strict=True))),
        mapping,
    )
    return Hybrid(
        dense=store.as_retriever(search_kwargs={"k": 4 * k}),
        lexical=BM25Okapi([tokens(d.page_content) or [""] for d in docs]),
        docs=docs,
        k=k,
    )
