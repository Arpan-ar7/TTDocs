from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from ttdocs import config
from ttdocs.document_loader import load_document

def split_documents(docs: list[Document]) -> list[Document]:
    """Split documents into smaller overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


if __name__ == "__main__":
    docs = load_document()
    chunks = split_documents(docs)
    print("Pages:", len(docs))
    print("Chunks:", len(chunks))