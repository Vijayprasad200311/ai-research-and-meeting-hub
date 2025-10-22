# backend/unified_query.py
import re
import os
from backend.vector_store import load_vectorstore
from backend.qa_engine import answer_query  # expects (context, question)
from langchain_huggingface import HuggingFaceEmbeddings

def _extract_project_name(text: str):
    """
    Conservative deterministic project title extraction.
    Returns a list of candidates ranked by confidence.
    """
    if not text or not text.strip():
        return []

    # patterns favor multi-word capitalized names and quoted phrases
    patterns = [
        # Capitalized forms (keep these)
        r"(?:project(?:\s*(?:title|name)?\s*(?:is|called|named|:|-)\s*))['\"]?([A-Z][A-Za-z0-9 &'\-]{3,80})['\"]?",
        r"['\"]([A-Z][A-Za-z0-9 &'\-]{3,80})['\"]\s+(?:project|AI project)",
        r"([A-Z][A-Za-z0-9 &'\-]{3,80})\s+(?:project|module|engine|system)",
        r"(?:called|named)\s+['\"]?([A-Z][A-Za-z0-9 &'\-]{3,80})['\"]?",
        # Lowercase or free-form captures following common phrases (e.g., 'this project is cooking recipes')
        # allow an optional comma/colon/dash after 'is' and capture up to newline
        r"\bthis project is\s*[:\-,]?\s*([^\n]{2,80})",
        r"\bfor this project is\s*[:\-,]?\s*([^\n]{2,80})",
        r"\brandom content poll for this project is\s*[:\-,]?\s*([^\n]{2,80})",
        r"\bproject is\s*[:\-,]?\s*([^\n]{2,80})",
        r"\bcalled\s*[:\-,]?\s*([^\n]{2,80})",
    ]

    candidates = []
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.MULTILINE):
            cand = m.group(1).strip()
            # sanitize: remove surrounding quotes and trailing punctuation
            # remove surrounding whitespace then any surrounding single/double quotes
            cand = cand.strip().strip('"\'').rstrip('.,:;')
            if len(cand) < 2:
                continue
            low = cand.lower()
            # avoid garbage words
            if any(token == low or token in low for token in ("around", "this", "it")):
                continue
            # prefer multi-word names; allow single-word if it looks like a product name
            if len(cand.split()) == 1 and not re.search(r"(ai|engine|chef|recommender|transformer|module)$", cand, flags=re.I):
                # accept single-word if it's quoted or contains a dash
                if not (cand.startswith('"') or '-' in cand or len(cand) > 6):
                    continue
            candidates.append(cand)

    # Also try to find capitalized multiword sequences heuristically
    for m in re.finditer(r"\b([A-Z][a-z]{2,}\s+[A-Z][A-Za-z0-9'\-]{2,}(?:\s+[A-Z][A-Za-z0-9'\-]{2,})?)\b", text):
        cand = m.group(1).strip()
        if cand.lower() not in [c.lower() for c in candidates]:
            candidates.append(cand)

    # Deduplicate while preserving order
    seen = set()
    out = []
    for c in candidates:
        key = c.lower()
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _answer_from_context_general(question: str, context: str, history: list = None) -> str:
    """
    Use the existing qa_engine.answer_query(context, question) correctly.
    If the result is empty or looks like garbage, return a standard fallback.
    """
    try:
        resp = answer_query(context, question, history)
        print("\n🧾 Raw LLM response:", repr(resp))

        if not resp or len(resp.strip()) == 0:
            return "Not mentioned in meeting notes."

        resp_str = resp.strip()
        print("🧾 Normalized LLM response:", repr(resp_str))

        # simple guard against tiny garbage outputs
        if len(resp_str.split()) <= 2 and resp_str.lower() in ("api", "ok", "yes", "no", "n/a"):
            return "Not mentioned in meeting notes."

        return resp_str
    except Exception as e:
        print("⚠️ Error calling answer_query:", e)
        return "Not mentioned in meeting notes."


def unified_query(query: str, source: str = "both", history: list = None):
    """
    Unified query handler for meetings + papers.
    Works for title queries (deterministic) and general queries (FLAN-T5).
    """
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # load vectorstores (raise if missing)
    meeting_vs = load_vectorstore("vector_store/meeting_transcript", embeddings=embeddings)
    paper_vs = load_vectorstore("vector_store/research_papers", embeddings=embeddings)

    meeting_answer = ""
    paper_answer = ""

    # detect title-like queries (robust): check for presence of both 'project' and 'name'
    qlow = query.lower()
    is_title_query = False
    if ("project" in qlow and "name" in qlow) or "project title" in qlow or "project called" in qlow or "what is the name" in qlow:
        is_title_query = True
    else:
        # fallback regex for other common phrasings
        if re.search(r"\b(name of( the)? project|what is .*project called|project is called|what is .*project name)\b", qlow):
            is_title_query = True

    # ---------------- Meetings ----------------
    if source in ("both", "meetings"):
        # retrieve a decent number of chunks for context
        m_docs = meeting_vs.similarity_search(query, k=1)
        # debug print
        print("\n🔎 Retrieved meeting snippets (top {}):".format(min(10, len(m_docs))))
        for i, d in enumerate(m_docs, start=1):
            txt = getattr(d, "page_content", d) if hasattr(d, "page_content") else str(d)
            snippet = txt[:300].replace("\n", " ")
            print(f"[{i}] {snippet}{'...' if len(txt) > 300 else ''}")

        meeting_context = m_docs[0].page_content if m_docs else ""

        if is_title_query:
            candidates = _extract_project_name(meeting_context)
            print("\n✅ Deterministic extraction candidates:", candidates)
            if candidates:
                # Rank candidates by frequency in the retrieved meeting context (case-insensitive)
                def _rank_by_freq(cands, text):
                    lower = text.lower()
                    freqs = []
                    for c in cands:
                        cnt = lower.count(c.lower())
                        freqs.append((cnt, len(c.split()), c))
                    # sort by count desc then by word-length desc (prefer longer names)
                    freqs.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    return [t[2] for t in freqs if t[0] > 0]

                ranked = _rank_by_freq(candidates, meeting_context)
                if ranked:
                    meeting_answer = ranked[0]
                else:
                    # If none verbatim in retrieved snippets, try raw transcript frequency
                    transcript_path = os.path.join(os.getcwd(), "data", "meeting.txt")
                    raw_candidates = []
                    raw = ""
                    if os.path.exists(transcript_path):
                        try:
                            raw = open(transcript_path, "r", encoding="utf-8").read()
                            raw_candidates = _extract_project_name(raw)
                            print("\nℹ️ Fallback raw transcript candidates:", raw_candidates)
                        except Exception as e:
                            print("⚠️ Could not read raw transcript for fallback:", e)

                    ranked_raw = _rank_by_freq(raw_candidates, raw) if raw_candidates else []
                    if ranked_raw:
                        meeting_answer = ranked_raw[0]
                    else:
                        # try strict LLM extraction and validate presence
                        extract_question = (
                            "What is the name of the project discussed in the meeting? "
                            "Return only the exact project name. "
                            "If no clear project name is mentioned, reply: 'I don't know based on the meeting notes.'"
                        )
                        lll = _answer_from_context_general(extract_question, meeting_context, history)
                        # accept LLM only if it appears verbatim in context or raw
                        if lll and (lll in meeting_context or (raw and lll in raw)):
                            meeting_answer = lll
                        else:
                            meeting_answer = "Not mentioned in meeting notes."
            else:
                # Try raw transcript as a last-resort deterministic source
                transcript_path = os.path.join(os.getcwd(), "data", "meeting.txt")
                raw_candidates = []
                if os.path.exists(transcript_path):
                    try:
                        raw = open(transcript_path, "r", encoding="utf-8").read()
                        raw_candidates = _extract_project_name(raw)
                        print("\nℹ️ Fallback raw transcript candidates:", raw_candidates)
                    except Exception as e:
                        print("⚠️ Could not read raw transcript for fallback:", e)

                if raw_candidates:
                    verified_raw = [c for c in raw_candidates if c in raw]
                    meeting_answer = verified_raw[0] if verified_raw else raw_candidates[0]
                else:
                    # if deterministic fails, fall back to LLM but call answer_query properly
                    meeting_answer = _answer_from_context_general(query, meeting_context, history)
        else:
            # general question -> let the LLM answer using context and query separately
            meeting_answer = _answer_from_context_general(query, meeting_context)

    # ---------------- Papers ----------------
    if source in ("both", "papers"):
        # Retrieve multiple top-matching chunks from papers to give the LLM more context
        p_docs = paper_vs.similarity_search(query, k=3)
        print("\n🔎 Retrieved paper snippets (top {}):".format(min(10, len(p_docs))))
        for i, d in enumerate(p_docs, start=1):
            txt = getattr(d, "page_content", d) if hasattr(d, "page_content") else str(d)
            snippet = txt[:300].replace("\n", " ")
            print(f"[{i}] {snippet}{'...' if len(txt) > 300 else ''}")

        # Combine the top chunks with separators to provide clearer context to the model
        paper_context = "\n\n---\n\n".join([getattr(d, 'page_content', str(d)) for d in p_docs]) if p_docs else ""
        paper_answer = _answer_from_context_general(query, paper_context, history)

    # ---------------- Output formatting ----------------
    if source == "meetings":
        return f"📌 From Meetings:\n{meeting_answer}\n"
    elif source == "papers":
        return f"📄 From Research Papers:\n{paper_answer}\n"
    else:
        return f"""📌 From Meetings:
{meeting_answer}

📄 From Research Papers:
{paper_answer}
"""
