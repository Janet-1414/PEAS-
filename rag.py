"""
rag.py — Retrieval layer for the PEAS Funder-Fit Assessment tool.

Fixed-size chunking + OpenAI embeddings + in-memory cosine-similarity store.

Design notes (for interview discussion):
- Chunking: fixed-size, word-count based (~600 words, 75-word overlap).
  Chosen for speed of implementation given a 24h build window. With only 3
  source documents, section-based chunking would be more interpretable and
  is the natural next iteration, but overlap here mitigates the main
  downside (facts split across a chunk boundary).
- Embedding model: OpenAI text-embedding-3-small — cheap, fast, good
  enough for a 3-document corpus. Would revisit at scale.
- Vector store: a plain in-memory numpy array with cosine similarity —
  not ChromaDB. For a ~25-chunk corpus this is functionally identical to
  a vector database (same math, same retrieval quality) with none of the
  install risk: ChromaDB pulls in onnxruntime and other C-extension
  dependencies that can require slow source builds on newer Python
  versions. At real organisational scale (many more documents, persistence
  across restarts, concurrent users) I'd move this to Chroma or a managed
  store like Pinecone — this is a deliberate "right-sized for a 24h
  prototype" choice, not a ceiling on the approach.
- Metadata: every chunk keeps its source document name, so every fact
  the model uses can be traced back to "Annual Report" / "Candidate
  Pack" / "Pitch Deck" — this is what makes the output's grounding
  checkable rather than asserted.
"""

import os
import json
import numpy as np
from openai import OpenAI

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CACHE_PATH = os.path.join(os.path.dirname(__file__), "embedding_cache.json")

# Word-count based fixed-size chunking (~4 chars/token, so ~800 tokens ≈ 600 words).
CHUNK_SIZE_WORDS = 600
CHUNK_OVERLAP_WORDS = 75
EMBED_MODEL = "text-embedding-3-small"

SOURCE_FILES = {
    "annual_report_2024.txt": "PEAS Global Impact Report & Audited Accounts 2024 (primary source — use for figures)",
    "candidate_pack_2026.txt": "AI Innovation Officer Candidate Pack 2026 (strategic vision, AI ambition)",
    "partnership_pitch_deck.txt": "PEAS Partnership Pitch Deck (external narrative/framing — not a source of live statistics)",
}


def chunk_text(text, chunk_size=CHUNK_SIZE_WORDS, overlap=CHUNK_OVERLAP_WORDS):
    """Fixed-size word chunking with overlap. No external dependencies."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def get_openai_client(api_key=None):
    return OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))


def embed_texts(client, texts):
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


class InMemoryCollection:
    """Minimal stand-in for a vector DB collection: holds chunk text, source
    metadata, and embeddings as a numpy matrix; retrieves by cosine similarity."""

    def __init__(self, texts, metadatas, embeddings):
        self.texts = texts
        self.metadatas = metadatas
        self.embeddings = np.array(embeddings, dtype=np.float32)
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        self._normalized = self.embeddings / norms

    def count(self):
        return len(self.texts)

    def query(self, query_embedding, top_k=8):
        q = np.array(query_embedding, dtype=np.float32)
        q_norm = q / (np.linalg.norm(q) or 1e-10)
        similarities = self._normalized @ q_norm  # cosine similarity, higher = more similar
        top_k = min(top_k, len(self.texts))
        top_indices = np.argsort(-similarities)[:top_k]
        results = []
        for i in top_indices:
            results.append({
                "text": self.texts[i],
                "source": self.metadatas[i]["source"],
                "source_description": self.metadatas[i]["source_description"],
                "distance": float(1 - similarities[i]),  # cosine distance, lower = more similar
            })
        return results


def build_or_load_collection(client, force_rebuild=False):
    """Build the in-memory collection from source docs, caching embeddings to
    disk so repeat runs (e.g. Streamlit re-executing the script) don't
    re-embed every time."""

    if not force_rebuild and os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            cached = json.load(f)
        return InMemoryCollection(cached["texts"], cached["metadatas"], cached["embeddings"])

    all_chunks, all_metadatas = [], []
    for filename, description in SOURCE_FILES.items():
        path = os.path.join(DATA_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = chunk_text(text)
        for chunk in chunks:
            all_chunks.append(chunk)
            all_metadatas.append({"source": filename, "source_description": description})

    # Embed in batches to stay well under request size limits
    all_embeddings = []
    batch_size = 100
    for start in range(0, len(all_chunks), batch_size):
        batch = all_chunks[start:start + batch_size]
        all_embeddings.extend(embed_texts(client, batch))

    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump({"texts": all_chunks, "metadatas": all_metadatas, "embeddings": all_embeddings}, f)

    return InMemoryCollection(all_chunks, all_metadatas, all_embeddings)


def retrieve_relevant_chunks(client, collection, query, top_k=8):
    """Embed the query (funder priorities) and pull the most relevant PEAS chunks."""
    query_embedding = embed_texts(client, [query])[0]
    return collection.query(query_embedding, top_k=top_k)
