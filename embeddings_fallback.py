"""
A local, no-API-key embeddings provider used when OPENAI_API_KEY isn't set.
Implements LangChain's Embeddings interface (embed_documents/embed_query)
backed by TF-IDF, so the rest of the app (FAISS store, retrieval chain)
doesn't need to know or care which embedding provider is behind it.

This is deliberately lightweight (no torch/sentence-transformers download)
so the whole project is runnable in seconds with zero setup. Swap in
HuggingFaceEmbeddings (sentence-transformers) for real semantic embeddings
if you want better retrieval quality without paying for OpenAI — the
interface is identical either way.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_core.embeddings import Embeddings


class TfidfEmbeddings(Embeddings):
    def __init__(self, documents: list[str]):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        # Fit once on the full corpus so every document/query shares the
        # same vocabulary and vector space.
        self.vectorizer.fit(documents)
        self._dim = len(self.vectorizer.vocabulary_)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        matrix = self.vectorizer.transform(texts)
        return matrix.toarray().tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self.vectorizer.transform([text])
        return vec.toarray()[0].tolist()
