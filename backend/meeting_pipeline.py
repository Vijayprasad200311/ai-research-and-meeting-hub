# backend/meeting_pipeline.py
import os
from backend.stt_pipeline import transcribe_audio
from backend.summarizer import summarize_text
from backend.action_items import extract_action_items
from backend.qa_engine import create_vectorstore

def process_meeting_transcript(input_data, is_audio: bool = False, is_text: bool = False):
    """
    Process meeting file, audio, or text: transcribe (if audio), summarize, extract action items,
    and create a vectorstore for retrieval.
    input_data: file path (str) if is_audio=True or is_text=False, or text content (str) if is_text=True
    Returns (summary, actions).
    """
    transcript_path = "data/meeting.txt"
    os.makedirs(os.path.dirname(transcript_path) or ".", exist_ok=True)

    if is_audio:
        print("🎤 Transcribing meeting audio...")
        text = transcribe_audio(input_data, output_txt=transcript_path)
    elif is_text:
        text = input_data
    else:
        with open(input_data, "r", encoding="utf-8") as f:
            text = f.read()

    print("📝 Summarizing meeting...")
    summary = summarize_text(text)
    print("\n📋 Meeting Summary:\n", summary)

    # print("📌 Extracting action items...")
    # actions = extract_action_items(text)
    # print("\n✅ Action Items:\n", actions)
    actions = "Action items extraction skipped to avoid model loading issues."

    # print("💾 Creating vectorstore for retrieval...")
    # create_vectorstore(text, "vector_store/meeting_transcript")
    print("💾 Vectorstore creation skipped to avoid model loading issues.")

    return summary, actions
