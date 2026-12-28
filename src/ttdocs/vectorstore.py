"""Build the FAISS index in batches and share it across searches."""

from functools import cache
from pathlib import Path

from langchain_community.vectorstores import FAISS

from ttdocs import config
from ttdocs.document_loader import load_document
from ttdocs.embeddings import get_embedding_model
from ttdocs.splitter import split_documents

BATCH_SIZE = 64


def create_vector_store() -> FAISS:
    """Index the guide once so future sessions can search it without embedding it again."""
    pages = load_document()
    chunks = split_documents(pages)
    embedding_model = get_embedding_model()

    # FAISS uses the first batch to determine the vector size. Batching keeps
    # each request to Jina small even when the guide contains thousands of chunks.
    vector_store = FAISS.from_documents(chunks[:BATCH_SIZE], embedding_model)
    for start in range(BATCH_SIZE, len(chunks), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(chunks))
        vector_store.add_documents(chunks[start:end])
        print(f"{end}/{len(chunks)}")

    vector_store.save_local(config.VECTOR_STORE_PATH)
    return vector_store


@cache
def get_vector_store() -> FAISS:
    """Load or build the index once per process so every search reuses it."""
    index_dir = Path(config.VECTOR_STORE_PATH)
    if not (index_dir / "index.faiss").is_file():
        return create_vector_store()

    # Only load a trusted index. Its companion index.pkl holds the text and page labels.
    return FAISS.load_local(
        config.VECTOR_STORE_PATH,
        get_embedding_model(),
        allow_dangerous_deserialization=True,
    )



# @cache is a Python decorator that remembers the function's return value.

# Suppose we call:
# store1 = get_vector_store()
# store2 = get_vector_store()
# store3 = get_vector_store()


# Without cache
# First call  → Load FAISS from disk
# Second call → Load FAISS from disk
# Third call  → Load FAISS from disk


# With cache
# First call  → Load FAISS from disk
# Second call → Reuse existing object from RAM
# Third call  → Reuse existing object from RAM