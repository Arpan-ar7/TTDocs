from functools import lru_cache

from langchain.tools import tool

from ttdocs.vectorstore import get_vector_store


@lru_cache(maxsize=1)
def _store():
    """Load the vector store once and reuse it."""
    return get_vector_store()


@tool
def search_docs(query: str) -> str:
    """Search the CUDA Programming Guide for relevant information."""
    matches = _store().similarity_search(query, k=4)
    return "\n\n".join(
        f"[Page {m.metadata.get('page_label')}]\n{m.page_content}" for m in matches
    )


if __name__ == "__main__":
    print(search_docs.invoke({"query": "What is a CUDA kernel?"}))