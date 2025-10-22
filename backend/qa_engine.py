# backend/qa_engine.py
import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# -------------------------------
# ✅ Embedding Model (lazy loading)
# -------------------------------
embeddings = None

def _load_embeddings():
    global embeddings
    if embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        print("✅ Embeddings loaded successfully!")

# -------------------------------
# ✅ Load FLAN-T5 manually (CPU-safe)
# -------------------------------
MODEL_NAME = "google/flan-t5-small"
device = torch.device("cpu")

# Global variables for lazy loading
tokenizer = None
model = None

def _load_model():
    global tokenizer, model, MODEL_NAME
    if tokenizer is None or model is None:
        print("🔹 Loading FLAN-T5 model on CPU...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
            print("✅ Model loaded successfully!\n")
        except Exception as e:
            print(f"❌ Failed to load model '{MODEL_NAME}': {e}")
            # Try a safe fallback (base) if small failed
            try:
                fallback = "google/flan-t5-base"
                if MODEL_NAME != fallback:
                    print(f"Trying fallback model: {fallback}")
                    MODEL_NAME = fallback
                    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
                    print("✅ Fallback model loaded successfully!\n")
            except Exception as e2:
                print(f"❌ Fallback also failed: {e2}")

# -------------------------------
# ✅ Vectorstore Creation
# -------------------------------
def create_vectorstore(text, save_path):
    _load_embeddings()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    # Use larger chunks with overlap for meeting transcripts so retrieval has
    # enough context. This is a simple sliding-window chunker; for best
    # results use sentence or token-based splitting.
    chunk_size = 1500
    overlap = 300
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i:i+chunk_size])
        i += chunk_size - overlap
    store = FAISS.from_texts(chunks, embeddings)
    store.save_local(save_path)
    print(f"💾 Vectorstore saved at: {save_path}")

def load_vectorstore(path):
    _load_embeddings()
    store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    print(f"✅ Vectorstore loaded from: {path}")
    return store

# -------------------------------
# ✅ Generate Answer Manually
# -------------------------------
def answer_query(context, question, history=None):
    _load_model()  # Lazy load the model
    
    history_str = ""
    if history:
        recent_history = history[-5:]  # last 5 messages
        history_str = "Conversation history:\n" + "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent_history]) + "\n\n"

    # Simple, direct prompt that works well with FLAN-T5
    prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
    # Balanced generation for FLAN-T5
    outputs = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
        num_beams=2,
        early_stopping=True,
    )
    result = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    
    # Post-process to check if answer is grounded in context
    result_lower = result.lower()
    context_lower = context.lower()
    
    # Check if key terms from answer appear in context
    answer_words = set(result_lower.split())
    context_words = set(context_lower.split())
    overlap = len(answer_words.intersection(context_words))
    overlap_ratio = overlap / len(answer_words) if answer_words else 0
    
    # If answer has low overlap with context, it's likely hallucinating
    if overlap_ratio < 0.3 and len(result.split()) > 3:
        return "Not found in the provided context."
    
    # Additional check: if answer contains generic AI/ML terms but context doesn't discuss them specifically
    generic_terms = ["artificial intelligence", "machine learning", "ai", "ml", "neural network", "deep learning"]
    if any(term in result_lower for term in generic_terms):
        if not any(term in context_lower for term in generic_terms):
            return "Not found in the provided context."
    
    return result

# -------------------------------
# ✅ High-level QA Function
# -------------------------------
def query_meeting(question, vectorstore_path):
    store = load_vectorstore(vectorstore_path)
    docs = store.similarity_search(question, k=2)
    context = "\n".join([d.page_content for d in docs])
    answer = answer_query(context, question)
    return answer
