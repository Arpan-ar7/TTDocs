"""Streamlit chat interface for TTDocs."""

import streamlit as st

from ttdocs.pipeline import TTDocsPipeline


@st.cache_resource
def load_pipeline() -> TTDocsPipeline:
    """Reuse the agent when Streamlit reruns the page after each question."""
    return TTDocsPipeline()


st.title("TTDocs: CUDA Assistant")
pipeline = load_pipeline()

# Keep the displayed chat history separate for each browser session.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Redraw the chat on each rerun. Only the new question goes to the agent.
for message in st.session_state.messages:
    st.chat_message(message["role"]).write(message["content"])

if question := st.chat_input("Ask about CUDA"):
    st.chat_message("user").write(question)
    with st.spinner("Thinking..."):
        answer = pipeline.run(question)
    st.chat_message("assistant").write(answer)
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
