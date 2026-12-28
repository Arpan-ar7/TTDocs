"""Connect the chat model to the CUDA search tool and return its final answer."""

from langchain.agents import create_agent

from ttdocs import config
from ttdocs.llm import get_llm
from ttdocs.tools import search_docs


def build_agent():
    """Give the model the search tool and instructions for citing the guide."""
    return create_agent(
        model=get_llm(),
        tools=[search_docs],
        system_prompt=config.SYSTEM_PROMPT,
    )


def ask(agent, question: str) -> str:
    """Ask one independent question and return the final reply for either interface."""
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    # Earlier messages can include tool calls and retrieved passages.
    return result["messages"][-1].content


# - ["messages"] → Get the message list.
# - [-1] → Get the last message. AI MESSAGE 
# - .content → Get its content

# Remember: -1 represents position, not message type
