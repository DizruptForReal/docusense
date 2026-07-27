"""Document ingestion pipeline.

Loads PDF and plain-text files from a source directory, splits them into
overlapping chunks, generates OpenAI embeddings, and upserts the resulting
vectors into a Pinecone serverless index along with rich source metadata.

Can be run as a CLI (both forms are equivalent — see the root `ingest.py`
shim for the first):

    python ingest.py --source ./docs/
    python -m app.ingest --source ./docs/

or imported and called programmatically from the FastAPI service.
"""

from __future__ import annotations

import argparse
import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from app.config import configure_logging, get_settings

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


@lru_cache(maxsize=1)
def get_pinecone_client() -> Pinecone:
    """Return a cached Pinecone client.

    Cached because constructing a client sets up a connection pool; building
    a fresh one per request (as /health used to) burns sockets and adds
    latency to what should be the cheapest endpoint in the service.
    """
    return Pinecone(api_key=get_settings().pinecone_api_key)


def ensure_index() -> None:
    """Create the Pinecone serverless index if it does not already exist.

    Idempotent — safe to call on every ingestion run or service startup.
    """
    settings = get_settings()
    pc = get_pinecone_client()

    existing = {idx["name"] for idx in pc.list_indexes()}
    if settings.pinecone_index_name in existing:
        logger.info(
            "pinecone_index_exists",
            extra={"index": settings.pinecone_index_name},
        )
        return

    logger.info(
        "creating_pinecone_index",
        extra={
            "index": settings.pinecone_index_name,
            "dimension": settings.pinecone_dimension,
            "metric": settings.pinecone_metric,
        },
    )
    pc.create_index(
        name=settings.pinecone_index_name,
        dimension=settings.pinecone_dimension,
        metric=settings.pinecone_metric,
        spec=ServerlessSpec(
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
        ),
    )

    # Block until the index is ready to accept upserts.
    while not pc.describe_index(settings.pinecone_index_name).status["ready"]:
        time.sleep(1)


def _load_file(path: Path) -> list[Document]:
    """Load a single file into a list of LangChain Documents.

    PDFs become one Document per page (page number preserved in metadata).
    Text/markdown files become a single Document.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(path)).load()
    if suffix in {".txt", ".md"}:
        return TextLoader(str(path), encoding="utf-8").load()
    raise ValueError(f"Unsupported file type: {suffix}")


def _iter_source_files(source: Path) -> Iterable[Path]:
    """Yield supported files from a directory (recursive) or a single file."""
    if source.is_file():
        yield source
        return
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks suitable for embedding.

    Chunk size and overlap come from settings (defaults: 512 / 64), chosen
    to balance recall (smaller = more precise hits) and context (larger =
    fewer fragmented answers) for general-purpose Q&A.
    """
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    return splitter.split_documents(docs)


def _enrich_metadata(chunks: list[Document], source_path: Path) -> list[Document]:
    """Attach normalised source metadata to every chunk.

    Downstream the API surfaces this verbatim as citations, so the schema
    matters: stable keys, no None values (Pinecone rejects nulls).
    """
    enriched: list[Document] = []
    for i, chunk in enumerate(chunks):
        # PyPDFLoader numbers pages from 0. Normalise to 1-based here so that
        # `page > 0` reliably means "this chunk has a real page number" —
        # non-paged sources (.txt/.md) keep the -1 sentinel.
        page = chunk.metadata.get("page")
        meta = {
            "source": source_path.name,
            "source_path": str(source_path),
            "chunk_index": i,
            "page": int(page) + 1 if page is not None else -1,
            "start_index": int(chunk.metadata.get("start_index", 0)),
        }
        enriched.append(Document(page_content=chunk.page_content, metadata=meta))
    return enriched


def _delete_existing_chunks(index: Any, source_name: str) -> int:
    """Delete every vector previously ingested from `source_name`.

    Pinecone serverless does not support delete-by-metadata-filter, so this
    pages vector IDs by the `<filename>#` prefix and deletes them in batches.
    Without this, re-ingesting a file appends a second copy of every chunk:
    the index inflates and duplicate chunks crowd each other out of top-k.

    Returns the number of vectors removed (0 on a fresh index).
    """
    namespace = get_settings().pinecone_namespace
    prefix = f"{source_name}#"
    deleted = 0
    try:
        for id_batch in index.list(prefix=prefix, namespace=namespace):
            ids = list(id_batch)
            if not ids:
                continue
            index.delete(ids=ids, namespace=namespace)
            deleted += len(ids)
    except Exception:  # noqa: BLE001 — a brand-new index has nothing to clean.
        logger.warning("prefix_cleanup_skipped", extra={"source": source_name})
    return deleted


def ingest_path(source: Path) -> dict:
    """Ingest all supported files under `source` into Pinecone.

    Re-ingesting a file replaces its existing vectors rather than duplicating
    them, so running this repeatedly over the same corpus is safe.

    Returns a summary dict (files processed, chunks upserted) suitable for
    logging or returning from the /ingest endpoint.
    """
    settings = get_settings()
    ensure_index()
    index = get_pinecone_client().Index(settings.pinecone_index_name)

    embeddings = OpenAIEmbeddings(
        api_key=settings.openai_api_key,
        model=settings.openai_embedding_model,
    )
    vector_store = PineconeVectorStore(
        index_name=settings.pinecone_index_name,
        embedding=embeddings,
        namespace=settings.pinecone_namespace,
        pinecone_api_key=settings.pinecone_api_key,
    )

    total_files = 0
    total_chunks = 0

    for file_path in _iter_source_files(source):
        try:
            raw_docs = _load_file(file_path)
        except Exception:  # noqa: BLE001 — log and continue with remaining files
            logger.exception("failed_to_load", extra={"file": str(file_path)})
            continue

        chunks = chunk_documents(raw_docs)
        chunks = _enrich_metadata(chunks, file_path)
        if not chunks:
            logger.warning("no_chunks_produced", extra={"file": str(file_path)})
            continue

        # Clear this file's previous vectors first. Deterministic IDs alone
        # aren't enough: if a re-run produces fewer chunks (or chunk_size
        # changed), the leftover tail would linger and still be retrievable.
        removed = _delete_existing_chunks(index, file_path.name)
        if removed:
            logger.info(
                "replaced_existing_chunks",
                extra={"file": file_path.name, "removed": removed},
            )

        # `#` separator matches the prefix used by _delete_existing_chunks.
        ids = [f"{file_path.name}#{i}" for i in range(len(chunks))]
        vector_store.add_documents(documents=chunks, ids=ids)

        total_files += 1
        total_chunks += len(chunks)
        logger.info(
            "ingested_file",
            extra={"file": file_path.name, "chunks": len(chunks)},
        )

    summary = {"files": total_files, "chunks": total_chunks}
    logger.info("ingest_complete", extra=summary)
    return summary


def main() -> None:
    """CLI entry point — `python ingest.py --source ./docs/`."""
    parser = argparse.ArgumentParser(description="Ingest documents into Pinecone.")
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to a file or directory of PDFs / text files.",
    )
    args = parser.parse_args()

    configure_logging()
    if not args.source.exists():
        raise SystemExit(f"Source path does not exist: {args.source}")

    summary = ingest_path(args.source)
    print(f"Ingested {summary['files']} file(s) -> {summary['chunks']} chunks")


if __name__ == "__main__":
    main()
