from pathlib import Path

from langchain_community.vectorstores import FAISS

from ttdocs import config
from ttdocs.document_loader import load_document
from ttdocs.embeddings import get_embedding_model
from ttdocs.splitter import split_documents

BATCH_SIZE = 64


def create_vector_store() -> FAISS:
    """Load, split and embed the PDF, then save the index."""
    chunks = split_documents(load_document())
    embedding_model = get_embedding_model()

    vector_store = FAISS.from_documents(chunks[:BATCH_SIZE], embedding_model)
    for i in range(BATCH_SIZE, len(chunks), BATCH_SIZE):
        vector_store.add_documents(chunks[i:i + BATCH_SIZE])
        print(f"{min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    vector_store.save_local(str(config.VECTOR_STORE_PATH))
    return vector_store


def get_vector_store() -> FAISS:
    """Load the saved index, or create it if it doesn't exist."""
    if (Path(config.VECTOR_STORE_PATH) / "index.faiss").exists():
        return FAISS.load_local(
            str(config.VECTOR_STORE_PATH),
            get_embedding_model(),
            allow_dangerous_deserialization=True,
        )
    return create_vector_store()


if __name__ == "__main__":
    store = get_vector_store()
    print("Chunks in index:", store.index.ntotal)
    for doc in store.similarity_search("What is a CUDA kernel?", k=3):
        print(doc.metadata.get("page_label"), "|", doc.page_content[:200], "\n")