# Chat with PDFs (RAG)

Upload PDFs, ask questions, get answers grounded in — and cited to — the
actual document content. Built with LangChain, FAISS, and the OpenAI API.

## How it works
1. **Load & chunk** (`src/pdf_loader.py`) — each PDF is split into
   overlapping ~1000-character chunks. The overlap matters: without it, a
   sentence that happens to fall across a chunk boundary becomes
   unretrievable.
2. **Embed & index** (`src/vector_store.py`) — every chunk is embedded and
   stored in a FAISS vector index for fast similarity search.
3. **Retrieve** (`src/qa_chain.py`) — a question gets embedded the same
   way, and FAISS returns the top-k most similar chunks.
4. **Generate** — those chunks (with their source page numbers) are handed
   to an LLM with an explicit instruction to answer *only* from that
   context, or say it doesn't know. This is the actual point of RAG over
   just asking an LLM directly: the answer is traceable back to a specific
   page, and the model isn't relying on (possibly wrong) memorized
   knowledge about your document.

## Runs with zero API keys
The embeddings provider and the answer generator both auto-detect
`OPENAI_API_KEY`:
- **Set** → real OpenAI embeddings (`text-embedding-3-small`) + GPT-generated
  answers.
- **Not set** → a local TF-IDF embeddings fallback (`src/embeddings_fallback.py`)
  and the raw most-relevant excerpt(s) instead of a generated answer.

This means you can clone the repo and run `python demo_cli.py` immediately
to confirm everything works, then add a key later for the real experience.
Worth knowing for an interview: this is a deliberate illustration that
*retrieval* is what makes RAG actually work (grounding, avoiding
hallucination) — *generation* is a layer on top, not the core mechanism.

## Setup
```bash
pip install -r requirements.txt
```

### Try it from the terminal first
```bash
python demo_cli.py
```
Indexes the included sample PDF (`sample_docs/company_handbook.pdf`, a
synthetic employee handbook) and asks it a few questions — good for
confirming your setup works before touching the UI.

### Full UI
```bash
streamlit run app.py
```
Opens at http://localhost:8501 — upload your own PDF(s), build the index,
and ask questions.

### With real LLM answers
```bash
cp .env.example .env
# edit .env: OPENAI_API_KEY=sk-...
export OPENAI_API_KEY=sk-...
```

## Project structure
```
pdf-chat-rag/
├── src/
│   ├── pdf_loader.py           # load + chunk PDFs
│   ├── vector_store.py         # FAISS index, provider-agnostic embeddings
│   ├── embeddings_fallback.py  # TF-IDF embeddings (no API key needed)
│   └── qa_chain.py             # retrieval + generation, with source citations
├── app.py           # Streamlit UI
├── demo_cli.py       # terminal smoke test against the sample PDF
├── sample_docs/
│   └── company_handbook.pdf
└── requirements.txt
```

## Extending this for a stronger portfolio piece
- **Persist the index**: `save_vector_store`/`load_vector_store` in
  `vector_store.py` are already there — wire the UI to reuse an index
  across sessions instead of rebuilding on every upload.
- **Better fallback embeddings**: swap `TfidfEmbeddings` for
  `HuggingFaceEmbeddings` (sentence-transformers) for real local semantic
  search without needing an API key at all — the interface won't change.
- **Multi-document Q&A with citations across files**: already partially
  supported (`load_and_split_multiple`) — extend the UI to show which
  *file*, not just which page, an answer came from when multiple PDFs are
  loaded.
- **Conversation memory**: right now each question is independent. Add
  LangChain's conversational retrieval chain (or just pass recent
  Q&A pairs into the prompt) to support natural follow-up questions
  like "what about for part-time employees?"
- **Deploy it**: Streamlit Community Cloud, again — a live demo where an
  interviewer can upload their own PDF and ask it something is a much
  stronger signal than a GitHub link.

