#!/usr/bin/env python3
# debug_qa.py - Debug script for Q&A issues
import sys
import os
sys.path.append(os.path.dirname(__file__))

from backend.unified_query import unified_query

def test_qa():
    print("🧪 Testing Q&A with papers...")

    # Test questions that should be answerable from the PDF
    test_questions = [
        "What is the main topic of the research paper?",
        "What methodology is used in the paper?",
        "Who are the authors of the paper?",
        "What are the key findings?",
        "papers: What is machine learning?",
        "papers: Explain artificial intelligence"
    ]

    for question in test_questions:
        print(f"\n🔍 Question: {question}")
        try:
            # Simulate the paper retrieval logic
            from backend.vector_store import load_vectorstore
            from langchain_huggingface import HuggingFaceEmbeddings
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            paper_vs = load_vectorstore("vector_store/research_papers", embeddings=embeddings)
            p_docs = paper_vs.similarity_search(question, k=3)
            paper_context = "\n\n---\n\n".join([getattr(d, 'page_content', str(d)) for d in p_docs]) if p_docs else ""
            print(f"\n📄 Full context passed to model ({len(paper_context)} chars):")
            print(repr(paper_context[:1000]) + "..." if len(paper_context) > 1000 else repr(paper_context))

            answer = unified_query(question, source="papers")
            print(f"🤖 Answer: {answer}")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_qa()