# backend/summarizer.py
from transformers import pipeline
import math

_SUMMARIZER = None


def _get_summarizer():
    global _SUMMARIZER
    if _SUMMARIZER is None:
        # Use a reliable summarization model; keep this configurable if needed
        _SUMMARIZER = pipeline("summarization", model="facebook/bart-base")
    return _SUMMARIZER


def _chunk_text(text: str, max_chunk_chars: int = 2000, overlap: int = 200):
    """Yield chunks of text with given max size and overlap (by characters).

    This is a simple heuristic-based chunker. For better results you can use
    sentence/token-based splitters.
    """
    if not text:
        return []
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + max_chunk_chars
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def summarize_text(text: str, max_length: int = 200, min_length: int = 50) -> str:
    """
    Summarize the input text. For long documents, chunk the text, summarize each
    chunk, then combine the chunk summaries and summarize again to produce a
    concise overall summary.
    """
    if not text or not text.strip():
        return ""

    summarizer = _get_summarizer()
    try:
        # If text is long, split into chunks, summarize each, then summarize the summaries
        if len(text) > 3000:
            chunks = _chunk_text(text, max_chunk_chars=2200, overlap=300)
            chunk_summaries = []
            for ch in chunks:
                out = summarizer(ch, max_length=max_length, min_length=min_length, do_sample=False)
                chunk_summaries.append(out[0].get("summary_text", "").strip())

            # Combine chunk summaries and summarize again (second pass)
            combined = "\n\n".join(chunk_summaries)
            out = summarizer(combined, max_length=max_length, min_length=min_length, do_sample=False)
            return out[0].get("summary_text", "").strip()

        # Short text: summarize directly
        out = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
        return out[0].get("summary_text", "").strip()

    except Exception as e:
        print("⚠️ Summarizer failed, returning truncated text. Error:", e)
        return text[:max_length] + ("..." if len(text) > max_length else "")
