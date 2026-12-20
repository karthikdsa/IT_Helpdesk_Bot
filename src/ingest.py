"""Build a single atomic snapshot from trusted local documents."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import faiss
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import EMBEDDING_MODEL, INDEX, ROOT


def chunks(directory: Path) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, add_start_index=True
    )
    result = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        source = path.relative_to(directory).as_posix()
        docs = TextLoader(str(path), encoding="utf-8").load()
        for part in splitter.split_documents(docs):
            start = part.metadata["start_index"]
            cid = f"{source}#{start}"
            result.append(
                Document(
                    id=cid,
                    page_content=part.page_content,
                    metadata={"source": source, "chunk_id": cid, "start": start},
                )
            )
    if not result:
        raise ValueError(f"No nonempty Markdown or text files in {directory}")
    return result


def build(
    directory: Path, target: Path, embeddings: Embeddings, model: str = EMBEDDING_MODEL
) -> int:
    docs = chunks(directory)
    store = FAISS.from_documents(
        docs, embeddings, ids=[d.metadata["chunk_id"] for d in docs]
    )
    corpus = {
        "model": model,
        "rows": [{"text": d.page_content, "metadata": d.metadata} for d in docs],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        with ZipFile(staging, "w") as archive:
            archive.writestr("corpus.json", json.dumps(corpus, ensure_ascii=False))
            archive.writestr(
                "dense.faiss", faiss.serialize_index(store.index).tobytes()
            )
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return len(docs)


if __name__ == "__main__":
    count = build(ROOT / "data", INDEX, OpenAIEmbeddings(model=EMBEDDING_MODEL))
    print(f"Indexed {count} chunks in {INDEX}")
