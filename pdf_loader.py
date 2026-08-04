"""
Loads one or more PDFs and splits them into overlapping text chunks ready
for embedding. Chunk overlap matters here: without it, an answer whose
supporting sentence gets cut in half across two chunks becomes unretrievable.
"""
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_split_pdf(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 150):
    """
    Returns a list of LangChain Document objects, each with:
      - page_content: a chunk of text
      - metadata: {source, page} — used later to cite which page an
        answer came from
    """
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()  # one Document per PDF page

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)

    source_name = Path(pdf_path).name
    for chunk in chunks:
        chunk.metadata["source"] = source_name

    return chunks


def load_and_split_multiple(pdf_paths: list[str], **kwargs):
    all_chunks = []
    for path in pdf_paths:
        all_chunks.extend(load_and_split_pdf(path, **kwargs))
    return all_chunks
