from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from ttdocs import config


def load_document(file_path: str | Path = config.DATA_FILE_PATH):
    """Load a PDF and return a list of LangChain documents, one per page."""
    loader = PyPDFLoader(file_path, mode="page")
    return loader.load()


if __name__ == "__main__":
    docs = load_document()
    print("Pages:", len(docs))