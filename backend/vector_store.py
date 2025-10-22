# backend/vector_store.py
import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document

# Default path for FAISS folder (contains index + vectors)
DEFAULT_VECTOR_PATH = "vector_store/faiss_index"

def save_vectorstore(docs, embeddings=None, path: str = DEFAULT_VECTOR_PATH):
    """
    Save a FAISS vectorstore from `docs`.
    - docs: list[str] or list[Document]
    - embeddings: optional HuggingFaceEmbeddings instance
    - path: folder where FAISS index will be saved
    """
    # Ensure path folder exists
    os.makedirs(path, exist_ok=True)

    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Try to create vectorstore from Documents first, otherwise from raw texts
    try:
        vectorstore = FAISS.from_documents(docs, embeddings)
    except Exception:
        # docs may be plain strings
        vectorstore = FAISS.from_texts(docs, embeddings)

    vectorstore.save_local(path)
    print(f"💾 Vectorstore saved at: {path}")
    return vectorstore


def load_vectorstore(path: str = DEFAULT_VECTOR_PATH, embeddings=None):
    """
    Load an existing FAISS vectorstore from disk.
    """
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if not os.path.exists(path):
        raise FileNotFoundError(f"No vector store found at '{path}'. Create one first with save_vectorstore().")

    vectorstore = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    print(f"✅ Vectorstore loaded from: {path}")
    return vectorstore
