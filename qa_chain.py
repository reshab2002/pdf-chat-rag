"""
Retrieval + generation over the FAISS store. Retrieves the top-k most
relevant chunks for a question, then either:
  - asks an OpenAI chat model to answer using only those chunks (if
    OPENAI_API_KEY is set), or
  - falls back to returning the most relevant chunk(s) verbatim with their
    page numbers, so the app is still useful with zero API keys.

Every answer includes its source chunks/pages — the whole point of RAG
over "just ask the LLM" is that you can verify where an answer came from.
"""
import os
from langchain_community.vectorstores import FAISS


SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about the uploaded "
    "document(s). Answer using ONLY the context below. If the answer isn't "
    "in the context, say you don't know rather than guessing.\n\nContext:\n{context}"
)


def _format_context(docs) -> str:
    blocks = []
    for doc in docs:
        page = doc.metadata.get("page", "?")
        source = doc.metadata.get("source", "document")
        blocks.append(f"[{source}, page {page}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def _answer_with_llm(question: str, docs) -> str:
    from langchain_openai import ChatOpenAI

    context = _format_context(docs)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
        {"role": "user", "content": question},
    ]
    response = llm.invoke(messages)
    return response.content


def _answer_with_fallback(docs) -> str:
    """No LLM configured: return the most relevant chunk(s) directly."""
    if not docs:
        return "I couldn't find anything relevant to that question in the document."
    lines = ["I don't have an LLM configured to summarize this, but here's the most relevant excerpt:\n"]
    for doc in docs[:2]:
        page = doc.metadata.get("page", "?")
        lines.append(f"(page {page}): {doc.page_content.strip()}\n")
    return "\n".join(lines)


def answer_question(vector_store: FAISS, question: str, top_k: int = 4) -> dict:
    retrieved_docs = vector_store.similarity_search(question, k=top_k)

    if os.environ.get("OPENAI_API_KEY") and retrieved_docs:
        answer = _answer_with_llm(question, retrieved_docs)
    else:
        answer = _answer_with_fallback(retrieved_docs)

    sources = [
        {"source": d.metadata.get("source"), "page": d.metadata.get("page")}
        for d in retrieved_docs
    ]
    return {"answer": answer, "sources": sources}
