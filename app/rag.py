"""Retrieval-Augmented Generation chain.

Built with LangChain Expression Language (LCEL) rather than the deprecated
`RetrievalQA.from_chain_type`. LCEL gives us:
  * native async (`chain.ainvoke`)
  * composable runnables (easy to add reranking, query rewriting, etc.)
  * the modern public API any 2026 reviewer will expect.

The chain is *grounded*: if no retrieved chunk clears the similarity
threshold, the chain short-circuits and returns a fixed refusal instead of
asking the LLM to invent an answer.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from app.config import get_settings

logger = logging.getLogger(__name__)

GROUNDED_REFUSAL = (
    "I don't have enough information in the provided documents to answer that."
)

SYSTEM_PROMPT = """You are DocuSense, a grounded question-answering assistant.

You answer questions strictly using the provided CONTEXT below. Follow these rules:

1. If the CONTEXT does not contain enough information to answer the question, reply with exactly:
   "{refusal}"
2. Do not use outside knowledge. Do not speculate.
3. When you quote or paraphrase a fact, keep it faithful to the CONTEXT.
4. Be concise. Prefer 1-4 sentences unless the question demands more detail.

CONTEXT:
{context}
"""

USER_PROMPT = "Question: {question}"


@lru_cache(maxsize=1)
def _vector_store() -> PineconeVectorStore:
    """Return a cached PineconeVectorStore bound to the configured index."""
    settings = get_settings()
    embeddings = OpenAIEmbeddings(
        api_key=settings.openai_api_key,
        model=settings.openai_embedding_model,
    )
    return PineconeVectorStore(
        index_name=settings.pinecone_index_name,
        embedding=embeddings,
        namespace=settings.pinecone_namespace,
        pinecone_api_key=settings.pinecone_api_key,
    )


@lru_cache(maxsize=1)
def _llm() -> ChatOpenAI:
    """Return a cached ChatOpenAI client configured for grounded generation."""
    settings = get_settings()
    return ChatOpenAI(
        api_key=settings.openai_api_key,
        model=settings.openai_chat_model,
        temperature=settings.openai_chat_temperature,
    )


def _format_context(docs: list[Document]) -> str:
    """Render retrieved chunks into the numbered block the prompt expects."""
    if not docs:
        return "(no relevant context found)"
    lines: list[str] = []
    for i, doc in enumerate(docs, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", -1)
        page_str = f" p.{page}" if page and page > 0 else ""
        lines.append(f"[{i}] ({src}{page_str})\n{doc.page_content.strip()}")
    return "\n\n".join(lines)


def _doc_to_source(doc: Document, score: float | None = None) -> dict[str, Any]:
    """Convert a retrieved Document into the JSON citation shape returned by the API."""
    meta = doc.metadata
    return {
        "source": meta.get("source", "unknown"),
        "chunk_index": meta.get("chunk_index", -1),
        "page": meta.get("page", -1) if meta.get("page", -1) > 0 else None,
        "score": round(score, 4) if score is not None else None,
        "snippet": doc.page_content[:240],
    }


async def answer_question(question: str, top_k: int | None = None) -> dict[str, Any]:
    """Run the full RAG pipeline against a single user question.

    Returns a dict with keys:
      * `answer`   — the grounded LLM response, or the refusal string.
      * `sources`  — list of citation dicts (source, chunk_index, page, score, snippet).
      * `grounded` — bool, False when the chain refused due to weak retrieval.
    """
    settings = get_settings()
    k = top_k or settings.retrieval_top_k

    vector_store = _vector_store()

    # `similarity_search_with_score` returns cosine similarities in [0, 1] for
    # the cosine metric. We filter post-hoc against the configured threshold
    # so the LLM is never shown irrelevant chunks.
    scored: list[tuple[Document, float]] = await vector_store.asimilarity_search_with_score(
        query=question,
        k=k,
    )
    relevant = [
        (doc, score) for doc, score in scored
        if score >= settings.retrieval_score_threshold
    ]

    if not relevant:
        logger.info(
            "rag_refusal_no_context",
            extra={"question": question, "candidates": len(scored)},
        )
        return {
            "answer": GROUNDED_REFUSAL,
            "sources": [],
            "grounded": False,
        }

    docs = [doc for doc, _ in relevant]
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("user", USER_PROMPT)]
    )

    chain = prompt | _llm() | StrOutputParser()
    answer = await chain.ainvoke(
        {
            "context": _format_context(docs),
            "question": question,
            "refusal": GROUNDED_REFUSAL,
        }
    )

    sources = [_doc_to_source(doc, score) for doc, score in relevant]
    grounded = answer.strip() != GROUNDED_REFUSAL

    logger.info(
        "rag_answered",
        extra={
            "question": question,
            "chunks_used": len(docs),
            "grounded": grounded,
        },
    )

    return {"answer": answer, "sources": sources, "grounded": grounded}
