from langchain_community.embeddings import JinaEmbeddings

from ttdocs import config  # importing config also runs load_dotenv()


def get_embedding_model() -> JinaEmbeddings:
    """Create the embedding model."""
    return JinaEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)


if __name__ == "__main__":
    model = get_embedding_model()
    vector = model.embed_query("What is a CUDA kernel?")
    print("Dimensions:", len(vector))