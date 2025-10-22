from transformers import pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_huggingface import HuggingFacePipeline  # ✅ new import

def extract_action_items(meeting_text: str) -> str:
    """
    Extracts action items, deadlines, and key decisions from meeting text.

    This function now summarizes the meeting text first to produce a compact
    input for the action item extractor. That improves extraction quality when
    meetings are long or noisy.
    """
    from backend.summarizer import summarize_text

    # Summarize the meeting first to provide a concise, high-signal input
    summary = summarize_text(meeting_text, max_length=200, min_length=50)

    gen = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_new_tokens=300,
        device=-1  # CPU
    )
    llm = HuggingFacePipeline(pipeline=gen)

    prompt = PromptTemplate(
        input_variables=["context"],
        template=(
            "From the following meeting summary, extract:\n"
            "- Action Items (who will do what)\n"
            "- Deadlines or Dates\n"
            "- Key Decisions\n\n"
            "Meeting Summary:\n\n{context}\n\n"
            "Output clearly and concisely as bullet points."
        ),
    )

    prompt_text = (
        "From the following meeting summary, extract:\n"
        "- Action Items (who will do what)\n"
        "- Deadlines or Dates\n"
        "- Key Decisions\n\n"
        "Meeting Summary:\n\n{context}\n\n"
        "Output clearly and concisely as bullet points."
    ).format(context=summary)

    try:
        result = gen(prompt_text)
        return result[0]['generated_text'].strip()
    except Exception as e:
        print(f"⚠️ Action items extraction failed: {e}")
        return "Failed to extract action items."
