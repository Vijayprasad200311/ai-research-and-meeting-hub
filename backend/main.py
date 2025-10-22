# backend/main.py
import os
from backend.meeting_pipeline import process_meeting_transcript
from backend.pdf_pipeline import process_pdf
from backend.unified_query import unified_query

def run_project():
    print("🎤 Processing meeting audio or transcript...")
    summary, actions = process_meeting_transcript("data/meeting.txt", is_audio=False)

    print("\n📄 Processing research papers...")
    pdf_path = "data/sample_research_paper.pdf"
    if os.path.exists(pdf_path):
        process_pdf(pdf_path)
    else:
        print("⚠️ No research paper found in data/ folder.")

    print("\n✅ All data processed and stored in vector DBs.")
    print("\n💬 You can now ask unified questions (across meetings + research papers).")

    history = []
    while True:
        q = input("\n🔍 Ask a question (or type 'exit'): ").strip()
        if not q:
            continue
        if q.lower() == "exit":
            break

        history.append({"role": "user", "content": q})

        # Allow the user to request a specific source by prefixing the query:
        #   meetings: who did X
        #   papers: how do we ...
        source = "both"
        lower = q.lower()
        if lower.startswith("meetings:"):
            source = "meetings"
            q = q[len("meetings:"):].strip()
        elif lower.startswith("papers:"):
            source = "papers"
            q = q[len("papers:"):].strip()

        answer = unified_query(q, source=source, history=history)
        print("\n🤖 Unified Answer:\n", answer)

        history.append({"role": "assistant", "content": answer})

if __name__ == "__main__":
    run_project()
