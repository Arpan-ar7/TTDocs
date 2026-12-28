"""Use the same Jina model to embed guide passages and search queries."""

from langchain_community.embeddings import JinaEmbeddings

from ttdocs import config


def get_embedding_model() -> JinaEmbeddings:
    """Create the Jina client that converts text into vectors FAISS can compare."""
    return JinaEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
