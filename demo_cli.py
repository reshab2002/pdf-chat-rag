"""
Quick terminal smoke test — indexes the sample PDF and asks it a few
questions. Works with zero API keys (TF-IDF fallback); set OPENAI_API_KEY
first if you want real generated answers instead.

Run with: python demo_cli.py
"""
from dotenv import load_dotenv
load_dotenv()  # picks up GOOGLE_API_KEY / OPENAI_API_KEY from a .env file, if presen
from src.pdf_loader import load_and_split_pdf
from src.vector_store import build_vector_store
from src.qa_chain import answer_question

PDF_PATH = "sample_docs/company_handbook.pdf"

print(f"Loading and chunking {PDF_PATH} ...")
chunks = load_and_split_pdf(PDF_PATH)
print(f"Split into {len(chunks)} chunks")

print("Building FAISS index...")
store = build_vector_store(chunks)

questions = [
    "How many days of PTO do employees get?",
    "What's the remote work policy?",
    "Do I need approval for a $50 expense?",
]

for q in questions:
    result = answer_question(store, q)
    print(f"\nQ: {q}")
    print(result["answer"])
    print("Sources:", result["sources"])
