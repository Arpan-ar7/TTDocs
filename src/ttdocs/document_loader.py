"""Read the CUDA Programming Guide and keep its page labels for citations."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from ttdocs import config


def load_document(file_path: str | Path = config.DATA_FILE_PATH) -> list[Document]:
    """Load one document per page so each chunk can be traced back to its source."""
    return PyPDFLoader(file_path, mode="page").load()
