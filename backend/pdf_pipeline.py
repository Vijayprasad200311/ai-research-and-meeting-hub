# backend/pdf_pipeline.py
import os
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from backend.vector_store import save_vectorstore
from langchain_huggingface import HuggingFaceEmbeddings


def process_pdf(file_path: str, save_dir: str = "vector_store/research_papers"):
    """
    Extract text from a PDF, chunk it and save to a vectorstore.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    doc = fitz.open(file_path)
    text = []
    for page in doc:
        page_text = page.get_text()
        if page_text:
            text.append(page_text)
    doc.close()

    full_text = "\n".join(text).strip()
    if not full_text:
        raise ValueError("No extractable text found in PDF.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(full_text)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    os.makedirs(save_dir, exist_ok=True)
    save_vectorstore(chunks, embeddings=embeddings, path=save_dir)

    print("✅ Research paper processed and saved!")
