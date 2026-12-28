"""Provide the same question-answering workflow to Streamlit and the CLI."""

from ttdocs.agent import ask, build_agent
from ttdocs.vectorstore import get_vector_store


class TTDocsPipeline:
    """Share one agent across questions from the current interface."""

    def __init__(self) -> None:
        """Prepare the index before accepting questions so the first search is ready."""
        get_vector_store()
        self.agent = build_agent()

    def run(self, question: str) -> str:
        """Send the current question through the existing agent."""
        return ask(self.agent, question)
