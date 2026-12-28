"""Give the agent a search tool that returns passages with page numbers."""

from langchain.tools import tool

from ttdocs.vectorstore import get_vector_store


@tool
def search_docs(query: str) -> str:
    """Search the CUDA Programming Guide for relevant passages and their page numbers."""
    matches = get_vector_store().similarity_search(query, k=4)
    # Keep each page label next to its passage so the agent can cite the source.
    return "\n\n".join(
        f"[Page {doc.metadata.get('page_label')}]\n{doc.page_content}" for doc in matches
    )
