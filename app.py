"""
Streamlit UI: upload one or more PDFs, ask questions, get answers grounded
in (and cited to) the actual document content.
Run with: streamlit run app.py
"""
import os
import tempfile
import streamlit as st

from dotenv import load_dotenv
load_dotenv()  # picks up GOOGLE_API_KEY / OPENAI_API_KEY from a .env file, if present

from src.pdf_loader import load_and_split_multiple
from src.vector_store import build_vector_store
from src.qa_chain import answer_question

st.set_page_config(page_title="Chat with PDFs (RAG)", layout="wide")
st.title("📄 Chat with your PDFs")

if not os.environ.get("OPENAI_API_KEY"):
    st.info(
        "No OPENAI_API_KEY set — running in retrieval-only fallback mode "
        "(TF-IDF embeddings, no LLM-generated answers). Set the env var for "
        "real semantic search and generated answers.",
        icon="ℹ️",
    )

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

uploaded_files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)

if uploaded_files and st.button("Build index"):
    with st.spinner("Reading and indexing your PDFs..."):
        temp_paths = []
        for f in uploaded_files:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            tmp.write(f.read())
            tmp.close()
            temp_paths.append(tmp.name)

        chunks = load_and_split_multiple(temp_paths)
        st.session_state.vector_store = build_vector_store(chunks)
        st.session_state.chunk_count = len(chunks)

    st.success(f"Indexed {len(uploaded_files)} file(s) into {st.session_state.chunk_count} chunks.")

if st.session_state.vector_store:
    st.divider()
    question = st.text_input("Ask a question about your document(s)")
    if question:
        with st.spinner("Searching..."):
            result = answer_question(st.session_state.vector_store, question)
        st.markdown(result["answer"])
        with st.expander("Sources"):
            for s in result["sources"]:
                st.caption(f"{s['source']} — page {s['page']}")
