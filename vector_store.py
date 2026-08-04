"""
Builds and queries a FAISS vector store over PDF chunks.

Embedding provider is picked automatically:
  - OPENAI_API_KEY set  -> OpenAIEmbeddings (real semantic embeddings)
  - not set             -> local TF-IDF fallback (no API key, no cost,
                            works instantly, but keyword-based rather than
                            truly semantic)
Either way the returned object is a standard LangChain FAISS store, so
everything downstream (qa_chain.py) is identical regardless of which
embeddings backend is active.
"""
import os
from langchain_community.vectorstores import FAISS
from .embeddings_fallback import TfidfEmbeddings


def get_embeddings(documents_for_fallback_fit: list[str] = None):
    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model="text-embedding-3-small")

    if documents_for_fallback_fit is None:
        raise ValueError("TF-IDF fallback embeddings need the corpus text to fit on.")
    return TfidfEmbeddings(documents_for_fallback_fit)


def build_vector_store(chunks) -> FAISS:
    texts = [c.page_content for c in chunks]
    embeddings = get_embeddings(documents_for_fallback_fit=texts)
    return FAISS.from_documents(chunks, embeddings)


def save_vector_store(store: FAISS, path: str):
    store.save_local(path)


def load_vector_store(path: str, texts_for_fallback_fit: list[str] = None) -> FAISS:
    embeddings = get_embeddings(documents_for_fallback_fit=texts_for_fallback_fit)
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
