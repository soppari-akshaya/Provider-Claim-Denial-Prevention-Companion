from pathlib import Path
import hashlib
import os
import requests
import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader


# ============================================================
# PATHS
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
load_dotenv(PROJECT_ROOT / ".env")

DOCUMENTS_DIR = PROJECT_ROOT / "rag" / "documents"
RAG_DB = Path(os.getenv("RAG_DB_PATH", str(PROJECT_ROOT / "rag" / "chroma_db")))

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
COLLECTION_NAME = os.getenv("RAG_COLLECTION", "insurance_policy")


# ============================================================
# SETTINGS
# ============================================================

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


# ============================================================
# OLLAMA EMBEDDING
# ============================================================

session = requests.Session()


def embed(text: str):

    response = session.post(
        f"{OLLAMA_HOST}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": text
        },
        timeout=(5, 60)
    )

    response.raise_for_status()

    data = response.json()

    embedding = data.get("embedding")

    if not embedding:
        raise RuntimeError(
            "Ollama returned an empty embedding."
        )

    return embedding


# ============================================================
# TEXT CHUNKING
# ============================================================

def chunk_text(text):

    text = " ".join(
        str(text).replace("\x00", " ").split()
    )

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = min(
            start + CHUNK_SIZE,
            len(text)
        )

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


# ============================================================
# READ PDF DOCUMENTS
# ============================================================

def load_documents():

    all_chunks = []

    pdf_files = sorted(
        DOCUMENTS_DIR.glob("*.pdf")
    )

    if not pdf_files:
        raise RuntimeError(
            f"No PDF files found in {DOCUMENTS_DIR}"
        )

    print()
    print("Policy documents:")
    print("-" * 60)

    for pdf_path in pdf_files:

        print(f"Reading: {pdf_path.name}")

        reader = PdfReader(str(pdf_path))

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            text = page.extract_text() or ""

            chunks = chunk_text(text)

            for chunk_index, chunk in enumerate(chunks):

                all_chunks.append({
                    "text": chunk,
                    "source": pdf_path.name,
                    "page": page_number,
                    "chunk": chunk_index
                })

    print("-" * 60)
    print(f"Total chunks: {len(all_chunks)}")

    return all_chunks


# ============================================================
# BUILD CHROMA DATABASE
# ============================================================

def main():

    print()
    print("=" * 60)
    print("CLAIMGUARD AI - RAG DATABASE BUILDER")
    print("=" * 60)

    # Check Ollama
    print()
    print("Checking Ollama...")

    response = session.get(
        f"{OLLAMA_HOST}/api/tags",
        timeout=5
    )

    response.raise_for_status()

    models = {
        str(m.get("name", "")).split(":")[0]
        for m in response.json().get("models", [])
    }

    if EMBED_MODEL not in models:

        raise RuntimeError(
            f"{EMBED_MODEL} is not installed in Ollama.\n"
            f"Run: ollama pull {EMBED_MODEL}"
        )

    print(f"✓ Ollama available")
    print(f"✓ Embedding model: {EMBED_MODEL}")

    # Load documents
    records = load_documents()

    if not records:
        raise RuntimeError(
            "No text could be extracted from the PDFs."
        )

    # Create DB
    print()
    print("Creating ChromaDB...")

    RAG_DB.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(RAG_DB)
    )

    # Delete old collection if it exists
    try:

        client.delete_collection(
            COLLECTION_NAME
        )

        print("✓ Removed old RAG collection")

    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description":
                "ClaimGuard insurance policy knowledge base"
        }
    )

    # Add embeddings
    print()
    print("Generating embeddings...")
    print("This can take a few minutes.")

    for index, record in enumerate(records):

        text = record["text"]

        print(
            f"\rEmbedding {index + 1}/{len(records)}",
            end="",
            flush=True
        )

        embedding = embed(text)

        raw_id = (
            f"{record['source']}-"
            f"{record['page']}-"
            f"{record['chunk']}"
        )

        doc_id = hashlib.sha256(
            raw_id.encode("utf-8")
        ).hexdigest()

        collection.add(
            ids=[doc_id],
            documents=[text],
            embeddings=[embedding],
            metadatas=[{
                "source": record["source"],
                "page": record["page"],
                "chunk": record["chunk"]
            }]
        )

    print()
    print()
    print("=" * 60)
    print("RAG BUILD COMPLETE")
    print("=" * 60)
    print(f"Database: {RAG_DB}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Documents indexed: {collection.count()}")
    print("=" * 60)


if __name__ == "__main__":
    main()