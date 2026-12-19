from functools import lru_cache
import math
import re
import requests

from .config import (
    AI_ENABLED,
    AI_PROVIDER,
    OLLAMA_API_KEY,
    OLLAMA_EMBED_MODEL,
    OLLAMA_HOST,
    RAG_COLLECTION,
    RAG_DB,
)


# ============================================================
# REUSABLE HTTP SESSION
# ============================================================

_session = requests.Session()


# ============================================================
# CHROMA CACHE
# ============================================================

_client = None
_collection = None


def _get_collection():
    """
    Load ChromaDB only once.
    """
    global _client, _collection

    if _collection is None:
        import chromadb

        _client = chromadb.PersistentClient(
            path=str(RAG_DB)
        )
        _collection = _client.get_collection(
            RAG_COLLECTION
        )

    return _collection


# ============================================================
# EMBEDDING
# ============================================================

@lru_cache(maxsize=128)
def embed(text: str):
    """
    Generate an embedding using the configured Ollama endpoint.
    (ChromaDB collection `insurance_policy` uses 768-dim nomic-embed-text vectors.)
    """
    text = str(text).strip()
    if not text:
        return []

    if not AI_ENABLED or AI_PROVIDER != "ollama" or not OLLAMA_HOST:
        raise RuntimeError(
            "Embedding service is disabled or not using Ollama."
        )

    headers = (
        {"Authorization": f"Bearer {OLLAMA_API_KEY}"}
        if OLLAMA_API_KEY
        else {}
    )
    try:
        response = _session.post(
            f"{OLLAMA_HOST}/api/embeddings",
            json={
                "model": OLLAMA_EMBED_MODEL,
                "prompt": text,
            },
            headers=headers,
            timeout=(2, 10),
        )
        if not response.ok:
            detail = ""
            try:
                detail = str((response.json() or {}).get("error") or "").strip()
            except Exception:
                detail = ""
            if response.status_code == 404 or "not found" in detail.lower():
                raise RuntimeError(
                    f"Ollama embedding model '{OLLAMA_EMBED_MODEL}' is not installed. "
                    f"Run 'ollama pull {OLLAMA_EMBED_MODEL}'."
                )
            raise RuntimeError(f"Ollama embeddings returned HTTP {response.status_code}.")
    except RuntimeError:
        raise
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Unable to reach Ollama embeddings at {OLLAMA_HOST}: {type(exc).__name__}"
        ) from exc

    data = response.json()
    embedding = data.get("embedding")
    if not embedding:
        raise RuntimeError("Ollama returned an empty embedding.")
    return embedding


def _keyword_retrieve(query: str, k: int = 3):
    """
    Score ChromaDB policy chunks using TF-IDF + phrase weighting when
    Ollama vector embeddings are not active (e.g., xAI Grok or OpenAI mode).
    """
    stop = {"the", "and", "for", "with", "this", "that", "what", "when", "why", "how", "should", "before", "claim"}
    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", str(query).lower())
        if tok not in stop
    ]
    docs = list_policy_documents(limit=100)
    if not docs:
        return []

    n_docs = len(docs)
    haystacks = [
        f"{doc.get('rule_name', '')} {doc.get('category', '')} {doc.get('text', '')}".lower()
        for doc in docs
    ]
    df = {
        tok: sum(1 for h in haystacks if tok in h)
        for tok in set(tokens)
    }

    phrases = ("prior authorization", "medical necessity", "documentation", "eligibility", "out-of-network", "duplicate", "submission", "denial risk")
    q_low = str(query).lower()

    scored = []
    for idx, doc in enumerate(docs):
        h = haystacks[idx]
        score = 0.0
        for tok in tokens:
            tf = len(re.findall(rf"\b{re.escape(tok)}", h))
            if tf:
                idf = math.log((n_docs + 1) / (df[tok] + 1)) + 1.0
                score += (1.0 + math.log(tf)) * idf
        for ph in phrases:
            if ph in q_low and ph in h:
                score += 2.5
        scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    top = [doc for score, doc in scored[:k] if score > 0] or [d for _, d in scored[:k]]

    return [
        {
            "text": doc["text"],
            "metadata": {
                "source": doc.get("source"),
                "page": doc.get("page"),
                "retrieval": "chroma-tfidf",
            },
            "distance": None,
        }
        for doc in top[:k]
    ]


# ============================================================
# RAG RETRIEVAL
# ============================================================

def retrieve(query: str, k: int = 3):
    """
    Retrieve the most relevant policy chunks.
    Falls back to keyword matching over the local ChromaDB policy store
    when embedding generation is disabled or unavailable.
    """
    query = str(query).strip()
    if not query:
        return []

    k = max(1, min(int(k), 3))

    if AI_PROVIDER == "ollama" and OLLAMA_HOST:
        try:
            collection = _get_collection()
            embedding = embed(query)
            result = collection.query(
                query_embeddings=[embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            print(f"[Claimy RAG WARNING] Semantic retrieval fallback ({type(exc).__name__}): {exc}", flush=True)
            return _keyword_retrieve(query, k=k)
    else:
        return _keyword_retrieve(query, k=k)

    documents = result.get("documents") or [[]]
    metadatas = result.get("metadatas") or [[]]
    distances = result.get("distances") or [[]]

    docs = documents[0] if documents else []
    metas = metadatas[0] if metadatas else []
    dists = distances[0] if distances else []

    rows = []
    for index, document in enumerate(docs):
        if not document:
            continue
        metadata = metas[index] if index < len(metas) and metas[index] else {}
        distance = dists[index] if index < len(dists) else None
        rows.append({
            "text": str(document),
            "metadata": metadata,
            "distance": distance,
        })

    return rows


# ============================================================
# FAST RAG AVAILABILITY CHECK
# ============================================================

def rag_available() -> bool:
    """Check whether the Chroma collection can be opened."""
    try:
        collection = _get_collection()
        collection.count()
        return True
    except Exception:
        return False


# ============================================================
# POLICY DOCUMENT LIST
# ============================================================

def list_policy_documents(limit=100):
    collection = _get_collection()
    result = collection.get(include=["documents", "metadatas"])

    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    rows = []
    seen = set()
    limit = max(1, min(int(limit), 200))

    for i, text in enumerate(documents[:limit]):
        meta = metadatas[i] if i < len(metadatas) and metadatas[i] else {}
        source = str(
            meta.get("source")
            or meta.get("file_name")
            or "RAG document"
        )
        page = meta.get("page", meta.get("page_label"))
        key = (source, page, text)
        if key in seen:
            continue
        seen.add(key)

        first_line = next(
            (line.strip() for line in str(text).splitlines() if line.strip()),
            "Policy evidence",
        )
        low = str(text).lower()
        if "authorization" in low:
            category = "Authorization"
        elif "eligib" in low:
            category = "Eligibility"
        elif "documentation" in low:
            category = "Documentation"
        elif "coverage" in low:
            category = "Coverage"
        elif "medical necessity" in low:
            category = "Medical necessity"
        else:
            category = "General policy"

        rows.append({
            "rule_name": first_line[:120],
            "category": category,
            "source": source.replace("documents/", ""),
            "page": page,
            "status": "RAG indexed",
            "text": str(text)[:1200],
        })

    return rows
