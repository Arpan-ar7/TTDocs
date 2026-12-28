from ttdocs.agent import ask, build_agent
from ttdocs.vectorstore import get_vector_store


class TTDocsPipeline:
    """Prepare the index once, then answer questions."""

    def __init__(self):
        get_vector_store()  # creates the index if it's missing
        self.agent = build_agent()

    def run(self, question: str) -> str:
        return ask(self.agent, question)


if __name__ == "__main__":
    pipeline = TTDocsPipeline()
    print(pipeline.run("What is a CUDA kernel?"))