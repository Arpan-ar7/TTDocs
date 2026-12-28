from langchain_openrouter import ChatOpenRouter

from ttdocs import config  # importing config also runs load_dotenv()


def get_llm() -> ChatOpenRouter:
    """Create the chat model."""
    return ChatOpenRouter(model=config.LLM_MODEL_NAME, temperature=0)


if __name__ == "__main__":
    llm = get_llm()
    print(llm.invoke("Say hello in one line.").content)