from langchain.agents import create_agent

from ttdocs import config
from ttdocs.llm import get_llm
from ttdocs.tools import search_docs


def build_agent():
    """Create the TTDocs agent."""
    return create_agent(
        model=get_llm(),
        tools=[search_docs],
        system_prompt=config.SYSTEM_PROMPT,
    )


def ask(agent, question: str) -> str:
    """Send one question to the agent and return its answer."""
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content


if __name__ == "__main__":
    agent = build_agent()
    print(ask(agent, "What is a CUDA kernel?"))