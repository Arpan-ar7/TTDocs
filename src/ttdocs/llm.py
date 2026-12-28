"""Configure the OpenRouter chat model used by the agent."""

from langchain_openrouter import ChatOpenRouter

from ttdocs import config


def get_llm() -> ChatOpenRouter:
    """Use a low temperature to keep answers about the guide more consistent."""
    return ChatOpenRouter(model=config.LLM_MODEL_NAME, temperature=0)
