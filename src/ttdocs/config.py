"""Shared settings for indexing the CUDA guide and answering questions."""

from dotenv import load_dotenv

# Jina and OpenRouter read their API keys from the environment when their clients start.
load_dotenv()

DATA_FILE_PATH = "Data/cuda-programming-guide.pdf"
VECTOR_STORE_PATH = "Data/faiss_index"

EMBEDDING_MODEL_NAME = "jina-code-embeddings-1.5b"
LLM_MODEL_NAME = "nvidia/nemotron-3.5-lightning:free"

# The splitter measures both values in characters.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

SYSTEM_PROMPT = """You are TTDocs, an assistant for the CUDA Programming Guide.
Always use the search_docs tool before answering CUDA questions.
Answer only from the search results and mention page numbers.
If the answer is not there, say you don't know. Do not make up things from your own."""
