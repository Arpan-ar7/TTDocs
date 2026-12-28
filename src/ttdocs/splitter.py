"""Split each PDF page into overlapping passages for search."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ttdocs import config


def split_documents(docs: list[Document]) -> list[Document]:
    """Keep some text across chunk boundaries so a search can find ideas that span them."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)
