"""
FAISS-based RAG retriever for the IT Incident Resolution Advisory Agent.

Loads knowledge/FINAL KNOWLEDGE SOURCE.docx into section-aware chunks,
embeds them with sentence-transformers/all-MiniLM-L6-v2, stores/loads
the local FAISS index at knowledge/src/faiss_index, handles missing or
corrupted indexes by rebuilding cleanly, scores relevance, and supports
at most one query rewrite when initial retrieval is insufficient.
"""

from __future__ import annotations

import os
import re
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from docx import Document as WordDocument
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from decision_logic import normalize_service


# --------------------------------------------------
# 1. PATHS & THRESHOLDS
# --------------------------------------------------

SRC_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = SRC_DIR.parent

GUIDE_PATH = KNOWLEDGE_DIR / "FINAL KNOWLEDGE SOURCE.docx"
INDEX_PATH = SRC_DIR / "faiss_index"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# L2 distance thresholds for normalized MiniLM embeddings (lower = more similar).
RELEVANT_SCORE_THRESHOLD = 1.15
PARTIAL_SCORE_THRESHOLD = 1.25

_VECTOR_STORE_CACHE: dict[str, FAISS] = {}


def clear_retriever_cache() -> None:
    """Clear in-memory embedding and FAISS vector store caches."""
    _VECTOR_STORE_CACHE.clear()
    create_embeddings.cache_clear()


# --------------------------------------------------
# 2. LOAD KNOWLEDGE DOCUMENT (SECTION-AWARE)
# --------------------------------------------------

def load_knowledge_document(guide_path: Path | None = None) -> list[Document]:
    """Load FINAL KNOWLEDGE SOURCE.docx into section-level Documents with metadata."""
    path = Path(guide_path) if guide_path else GUIDE_PATH
    if not path.exists():
        raise FileNotFoundError(f"Knowledge document not found: {path}")

    word_doc = WordDocument(path)
    paragraphs = [p.text.strip() for p in word_doc.paragraphs if p.text.strip()]
    if not paragraphs:
        raise ValueError("The knowledge document is empty.")

    service_heading = re.compile(r"^\d+\.\s*(.+?)\s+TROUBLESHOOTING$", re.I)
    problem_heading = re.compile(r"^(\d+\.\d+)\s+Problem:\s*(.+)$", re.I)
    top_heading = re.compile(r"^(\d+\.\s+.+)$")
    sub_heading = re.compile(r"^(\d+\.\d+\s+.+)$")

    docs: list[Document] = []
    current_service = "General"
    current_section = "Overview"
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": path.name,
                        "service": current_service,
                        "section": current_section,
                    },
                )
            )
        buffer.clear()

    for line in paragraphs:
        s_match = service_heading.match(line)
        p_match = problem_heading.match(line)
        t_match = top_heading.match(line)
        sub_match = sub_heading.match(line)

        if s_match:
            flush()
            current_service = normalize_service(s_match.group(1).strip())
            current_section = line
            buffer.append(line)
        elif p_match:
            flush()
            current_section = line
            buffer.append(line)
        elif t_match:
            flush()
            current_service = "General"
            current_section = line
            buffer.append(line)
        elif sub_match:
            flush()
            current_section = line
            buffer.append(line)
        else:
            buffer.append(line)

    flush()
    return docs


# --------------------------------------------------
# 3. SPLIT DOCUMENT INTO CHUNKS
# --------------------------------------------------

def split_document(documents: list[Document]) -> list[Document]:
    """Split section documents into chunks while preserving section metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(documents)
    # Prefix chunk text with its section title if split removed the header,
    # so semantic search stays anchored to the right service/problem.
    enriched: list[Document] = []
    for chunk in chunks:
        section = chunk.metadata.get("section", "")
        content = chunk.page_content
        if section and section not in content:
            content = f"{section}\n{content}"
        enriched.append(
            Document(page_content=content, metadata=dict(chunk.metadata))
        )
    return enriched


# --------------------------------------------------
# 4. CREATE EMBEDDINGS
# --------------------------------------------------

@lru_cache(maxsize=1)
def create_embeddings() -> HuggingFaceEmbeddings:
    """Create and cache the HuggingFace embedding model (offline-first if cached)."""
    try:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


# --------------------------------------------------
# 5. BUILD OR LOAD FAISS INDEX (SAFE REBUILD)
# --------------------------------------------------

def rebuild_vector_store(
    index_path: Path | None = None,
    guide_path: Path | None = None,
) -> FAISS:
    """Build a fresh FAISS index cleanly without duplicating or corrupting data."""
    target_index = Path(index_path) if index_path else INDEX_PATH
    embeddings = create_embeddings()
    documents = load_knowledge_document(guide_path=guide_path)
    chunks = split_document(documents)

    if target_index.exists():
        shutil.rmtree(target_index, ignore_errors=True)
    target_index.mkdir(parents=True, exist_ok=True)

    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(target_index))
    _VECTOR_STORE_CACHE[str(target_index.resolve())] = vector_store
    return vector_store


def get_vector_store(
    index_path: Path | None = None,
    guide_path: Path | None = None,
    force_rebuild: bool = False,
) -> tuple[FAISS, dict[str, Any]]:
    """Load the FAISS index or rebuild it automatically if missing or corrupted."""
    target_index = Path(index_path) if index_path else INDEX_PATH
    cache_key = str(target_index.resolve())

    if force_rebuild:
        store = rebuild_vector_store(index_path=target_index, guide_path=guide_path)
        return store, {"rebuilt": True, "reason": "forced_rebuild"}

    if cache_key in _VECTOR_STORE_CACHE:
        return _VECTOR_STORE_CACHE[cache_key], {"rebuilt": False, "reason": "memory_cache"}

    embeddings = create_embeddings()
    faiss_file = target_index / "index.faiss"
    pkl_file = target_index / "index.pkl"

    if faiss_file.is_file() and pkl_file.is_file():
        try:
            vector_store = FAISS.load_local(
                str(target_index),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            # Smoke-check index integrity against docstore.
            if vector_store.index.ntotal <= 0:
                raise ValueError("FAISS index contains zero vectors.")
            _VECTOR_STORE_CACHE[cache_key] = vector_store
            return vector_store, {"rebuilt": False, "reason": "loaded_from_disk"}
        except Exception as exc:
            store = rebuild_vector_store(index_path=target_index, guide_path=guide_path)
            return store, {
                "rebuilt": True,
                "reason": f"corrupted_index_rebuilt: {exc}",
            }

    store = rebuild_vector_store(index_path=target_index, guide_path=guide_path)
    return store, {"rebuilt": True, "reason": "missing_index_created"}


# --------------------------------------------------
# 6. RELEVANCE ASSESSMENT & RETRIEVAL
# --------------------------------------------------

def _classify_relevance(
    chunks: list[dict[str, Any]],
    service: str = "",
) -> tuple[str, list[dict[str, Any]]]:
    """Classify retrieval quality as relevant, partially_relevant, or insufficient."""
    if not chunks:
        return "insufficient", []

    norm_service = normalize_service(service).casefold() if service else ""
    usable: list[dict[str, Any]] = []

    for chunk in chunks:
        score = float(chunk.get("score", 99.0))
        chunk_service = str(chunk.get("service", "")).casefold()
        is_general = chunk_service in {"", "general"}
        service_matches = (chunk_service == norm_service) if norm_service else (not is_general)

        if score <= RELEVANT_SCORE_THRESHOLD and service_matches:
            usable.append({**chunk, "relevance": "relevant"})
        elif score <= PARTIAL_SCORE_THRESHOLD and service_matches:
            usable.append({**chunk, "relevance": "partially_relevant"})

    if any(c["relevance"] == "relevant" for c in usable):
        return "relevant", usable
    if usable:
        return "partially_relevant", usable
    return "insufficient", []


def _default_rewrite_query(
    query: str,
    service: str = "",
    operating_system: str = "",
) -> str:
    """Deterministic fallback query expansion when initial FAISS retrieval is weak."""
    parts = [p for p in (service, operating_system, query, "troubleshooting problem steps") if p]
    return " ".join(parts).strip()


def retrieve_guidance(
    query: str,
    k: int = 4,
    index_path: Path | None = None,
    guide_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Backwards-compatible FAISS similarity search returning chunk dictionaries."""
    vector_store, _ = get_vector_store(index_path=index_path, guide_path=guide_path)
    results = vector_store.similarity_search_with_score(query, k=k)
    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", GUIDE_PATH.name),
            "service": doc.metadata.get("service", ""),
            "section": doc.metadata.get("section", ""),
            "score": float(score),
        }
        for doc, score in results
    ]


def retrieve_evidence(
    query: str,
    service: str = "",
    operating_system: str = "",
    k: int = 4,
    rewrite_fn: Callable[[str, str, str], str] | None = None,
    index_path: Path | None = None,
    guide_path: Path | None = None,
) -> dict[str, Any]:
    """
    Retrieve FAISS evidence with relevance assessment and at most 1 query rewrite.

    Returns structured evidence metadata so the graph and UI know whether
    chunks are relevant, partially_relevant, or insufficient, and whether
    the FAISS index had to be rebuilt.
    """
    if not str(query or "").strip():
        return {
            "status": "insufficient",
            "relevance": "insufficient",
            "query_used": "",
            "rewritten_query": None,
            "rewrite_attempted": False,
            "chunks": [],
            "raw_top_score": None,
            "index_info": {},
            "source": f"knowledge/{GUIDE_PATH.name}",
            "message": "Empty query provided for FAISS evidence retrieval.",
        }

    vector_store, index_info = get_vector_store(
        index_path=index_path, guide_path=guide_path
    )

    def _run_search(q: str) -> list[dict[str, Any]]:
        results = vector_store.similarity_search_with_score(q, k=k)
        return [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", GUIDE_PATH.name),
                "service": doc.metadata.get("service", ""),
                "section": doc.metadata.get("section", ""),
                "score": float(score),
            }
            for doc, score in results
        ]

    initial_chunks = _run_search(query)
    relevance, usable_chunks = _classify_relevance(initial_chunks, service=service)
    raw_top_score = initial_chunks[0]["score"] if initial_chunks else None

    rewrite_attempted = False
    rewritten_query = None
    query_used = query

    # Allow at most one query rewrite when initial retrieval is insufficient.
    if relevance == "insufficient":
        rewrite_attempted = True
        rewriter = rewrite_fn or _default_rewrite_query
        candidate_query = str(rewriter(query, service, operating_system) or "").strip()
        if candidate_query and candidate_query.casefold() != query.strip().casefold():
            rewritten_query = candidate_query
            retry_chunks = _run_search(rewritten_query)
            retry_rel, retry_usable = _classify_relevance(retry_chunks, service=service)
            if retry_rel != "insufficient" or (
                retry_chunks and (raw_top_score is None or retry_chunks[0]["score"] < raw_top_score)
            ):
                relevance = retry_rel
                usable_chunks = retry_usable
                query_used = rewritten_query
                if retry_chunks:
                    raw_top_score = retry_chunks[0]["score"]

    return {
        "status": relevance,
        "relevance": relevance,
        "query_used": query_used,
        "rewritten_query": rewritten_query,
        "rewrite_attempted": rewrite_attempted,
        "chunks": usable_chunks,
        "raw_top_score": raw_top_score,
        "index_info": index_info,
        "source": f"knowledge/{GUIDE_PATH.name}",
        "message": (
            "Relevant FAISS evidence retrieved from FINAL KNOWLEDGE SOURCE.docx."
            if relevance == "relevant"
            else "Partially relevant FAISS evidence retrieved; verify before relying on it."
            if relevance == "partially_relevant"
            else "Retrieved chunks did not meet relevance threshold; no actions recommended from irrelevant chunks."
        ),
    }


if __name__ == "__main__":
    # Rebuild index once with section-aware chunking and run quick verification.
    print("Rebuilding section-aware FAISS index...")
    rebuild_vector_store()
    for q, svc in [
        ("My printer appears offline on Windows", "Printer"),
        ("Cannot connect to office Wi-Fi", "Wi-Fi"),
        ("SAP ERP database crash", "SAP"),
    ]:
        ev = retrieve_evidence(q, service=svc, operating_system="Windows")
        print(f"\nQuery: {q} | Relevance: {ev['relevance']} | Top score: {ev['raw_top_score']} | Chunks: {len(ev['chunks'])}")
        for c in ev["chunks"][:2]:
            print("  -", c["section"], f"(score={c['score']:.3f})")
