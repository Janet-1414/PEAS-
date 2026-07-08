"""
funder_pdf.py — Extracts and intelligently filters text from an uploaded
funder profile PDF (e.g. a funder's annual report, grant guidelines PDF, or
strategy document).

For small PDFs, the full extracted text is used directly. For larger PDFs
(where dumping everything into the prompt would be wasteful or risk burying
the actually-relevant sections), the text is chunked the same way the PEAS
source docs are, embedded, and only the chunks most relevant to "funding
priorities / eligibility / guidelines" are kept — real retrieval on the
funder side of the pipeline, not just the PEAS side, and not a blind
character-count truncation that could cut off the important part.

Same "review before use" philosophy as funder_fetch.py: the result lands in
the editable priorities textarea, not straight into analysis.
"""

import io
from pypdf import PdfReader
from rag import chunk_text, embed_texts, InMemoryCollection

# Below this many chunks, just use the whole document — filtering adds no
# value and costs an extra embedding round trip for no real benefit.
CHUNK_COUNT_THRESHOLD = 10
RELEVANCE_QUERY = (
    "funding priorities, eligibility criteria, grant guidelines, geographic focus, "
    "application process, grant size, what this funder supports"
)
TOP_K_RELEVANT_CHUNKS = 10
HARD_CHAR_CAP = 200000  # safety net against pathological PDFs, not a normal-case limit


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract raw text from PDF bytes (e.g. from a Streamlit file_uploader).
    Raises ValueError if no extractable text is found (e.g. a scanned PDF
    with no text layer) — caller should catch and show a friendly message.
    """
    reader = PdfReader(io.BytesIO(file_bytes))

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError(
                "This PDF is password-protected and couldn't be read. "
                "Paste the guidelines text manually instead."
            )

    pages_text = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text.strip())

    combined = "\n\n".join(pages_text)

    if not combined.strip():
        raise ValueError(
            "No readable text found in that PDF — it may be a scanned document "
            "with no text layer. Paste the guidelines text manually instead."
        )

    if len(combined) > HARD_CHAR_CAP:
        combined = combined[:HARD_CHAR_CAP]

    return combined


def extract_relevant_priorities(client, file_bytes: bytes) -> dict:
    """
    Full pipeline: extract text, chunk if large, retrieve the most relevant
    chunks. Returns a dict with the text to show the user and metadata about
    whether filtering happened, so the UI can be honest about what it did.
    """
    raw_text = extract_text_from_pdf(file_bytes)
    chunks = chunk_text(raw_text)

    if len(chunks) <= CHUNK_COUNT_THRESHOLD:
        return {"text": raw_text, "filtered": False, "total_chunks": len(chunks), "chunks_used": len(chunks)}

    metadatas = [{"source": "uploaded_pdf", "source_description": "Uploaded funder PDF"} for _ in chunks]
    embeddings = []
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        embeddings.extend(embed_texts(client, chunks[start:start + batch_size]))

    collection = InMemoryCollection(chunks, metadatas, embeddings)
    query_embedding = embed_texts(client, [RELEVANCE_QUERY])[0]
    results = collection.query(query_embedding, top_k=TOP_K_RELEVANT_CHUNKS)

    relevant_text = "\n\n---\n\n".join(r["text"] for r in results)
    return {
        "text": relevant_text,
        "filtered": True,
        "total_chunks": len(chunks),
        "chunks_used": len(results),
    }
