"""FastAPI service exposing the DocuSense RAG pipeline.

Endpoints:
    GET  /health   — liveness + Pinecone connectivity probe.
    POST /query    — grounded Q&A over the indexed corpus.
    POST /ingest   — upload a PDF/text file and index it on the fly.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import configure_logging, get_settings
from app.ingest import (
    SUPPORTED_SUFFIXES,
    ensure_index,
    get_pinecone_client,
    ingest_path,
)
from app.rag import answer_question

logger = logging.getLogger(__name__)


# --- Pydantic request/response models -------------------------------------


class QueryRequest(BaseModel):
    """Body for POST /query."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    """One citation in a query response."""

    source: str
    chunk_index: int
    page: int | None
    score: float | None
    snippet: str


class QueryResponse(BaseModel):
    """Body of POST /query response."""

    answer: str
    sources: list[Source]
    grounded: bool
    latency_ms: int


class HealthResponse(BaseModel):
    """Body of GET /health response."""

    status: str
    pinecone: dict


class IngestResponse(BaseModel):
    """Body of POST /ingest response."""

    files: int
    chunks: int


# --- Lifespan -------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: configure logging and ensure the Pinecone index exists."""
    configure_logging()
    logger.info("app_startup")
    try:
        ensure_index()
    except Exception:  # noqa: BLE001 — log but don't crash; /health will report.
        logger.exception("startup_index_check_failed")
    yield
    logger.info("app_shutdown")


app = FastAPI(
    title="DocuSense",
    description="RAG-powered Q&A over a private document corpus.",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Endpoints ------------------------------------------------------------


def _pinecone_stats() -> dict:
    """Fetch index statistics from Pinecone.

    Blocking network call — invoke via `asyncio.to_thread`, never directly
    from a coroutine.
    """
    settings = get_settings()
    index = get_pinecone_client().Index(settings.pinecone_index_name)
    return index.describe_index_stats()


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness + Pinecone connectivity probe.

    Returns `status: ok` only when we can successfully call
    `describe_index_stats()` on the configured index. Anything else
    surfaces as a 503 so orchestrators (k8s, ECS, Compose) can act on it.
    """
    settings = get_settings()
    try:
        # Off-loaded to a worker thread: the Pinecone SDK is synchronous, and
        # a slow or unreachable index would otherwise stall the event loop —
        # freezing every in-flight /query behind a health probe.
        stats = await asyncio.to_thread(_pinecone_stats)
        return HealthResponse(
            status="ok",
            pinecone={
                "index": settings.pinecone_index_name,
                "namespace": settings.pinecone_namespace,
                "total_vector_count": stats.get("total_vector_count", 0),
                "dimension": stats.get("dimension", settings.pinecone_dimension),
            },
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("health_check_failed")
        raise HTTPException(
            status_code=503,
            detail=f"Pinecone unreachable: {type(exc).__name__}",
        )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest) -> QueryResponse:
    """Answer a natural-language question grounded in the indexed corpus."""
    start = time.perf_counter()
    try:
        result = await answer_question(req.question, top_k=req.top_k)
    except Exception as exc:  # noqa: BLE001
        logger.exception("query_failed")
        # Never leak internals (stack traces, API keys, raw provider errors).
        raise HTTPException(
            status_code=500,
            detail=f"Query failed: {type(exc).__name__}",
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        grounded=result["grounded"],
        latency_ms=latency_ms,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    """Index a single uploaded file (PDF / TXT / MD) into Pinecone."""
    if not file.filename:
        raise HTTPException(status_code=422, detail="Missing filename.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(SUPPORTED_SUFFIXES)}.",
        )

    # Write the upload into a temp *directory* under its original basename.
    # ingest.py derives citation metadata from the filename, so a
    # NamedTemporaryFile would make every citation read "tmp8f3a1c.pdf".
    # Path(...).name strips any directory components a client may have sent,
    # so a crafted filename like "../../etc/passwd" can't escape the tempdir.
    safe_name = Path(file.filename).name

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        with tmp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        try:
            # Ingestion is blocking and network-heavy (embedding calls +
            # upserts). Run it off the event loop or a single large PDF
            # freezes every concurrent /query for its full duration.
            summary = await asyncio.to_thread(ingest_path, tmp_path)
        except Exception as exc:  # noqa: BLE001
            logger.exception("ingest_failed")
            raise HTTPException(
                status_code=500,
                detail=f"Ingestion failed: {type(exc).__name__}",
            )

    return IngestResponse(**summary)


# --- Generic error handler so non-HTTPException errors still log JSON-ly --


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request, exc: Exception) -> JSONResponse:
    """Catch-all so unexpected errors are still logged + returned as JSON."""
    logger.exception("unhandled_exception", extra={"error_type": type(exc).__name__})
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error."},
    )
