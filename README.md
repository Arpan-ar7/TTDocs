# TTDocs

TTDocs answers questions about the CUDA Programming Guide in a Streamlit chat or a terminal.
It uses retrieval-augmented generation (RAG). A search tool finds relevant passages in the
guide, and a language model uses those passages to answer with page references.

## Run locally

Use Python 3.14 and `uv`. Run the commands from the project root so TTDocs can find `Data/`.

1. Run `uv sync --locked` to install the project.
2. Create a local `.env` file with your API keys. [config.py](src/ttdocs/config.py) loads
   them when the app starts.

   ```dotenv
   JINA_API_KEY=your_jina_key
   OPENROUTER_API_KEY=your_openrouter_key
   ```

3. Run `uv run streamlit run app.py` for the browser or `uv run ttdocs` for the terminal.
   Type `exit` to end a terminal session.

Try asking **What is a CUDA kernel?**

## How TTDocs works

```text
Startup     Streamlit or CLI → TTDocsPipeline → load or build the index → create the agent
Indexing    PDF → pages → overlapping chunks → Jina vectors → FAISS on disk
Question    User → agent → search_docs → relevant passages with page labels → agent → reply
```

### 1. Start the pipeline

Both [app.py](app.py) and [main.py](src/ttdocs/main.py) create a
[TTDocsPipeline](src/ttdocs/pipeline.py). Its constructor calls `get_vector_store()`
before it builds the agent. The repository includes a saved index, so a normal startup
loads it and skips the PDF processing below.

### 2. Build the index when it is missing

[vectorstore.py](src/ttdocs/vectorstore.py) coordinates the work in `create_vector_store()`.

| Step | Function | What happens |
| --- | --- | --- |
| Read | [document_loader.py](src/ttdocs/document_loader.py) · `load_document()` | Opens `Data/cuda-programming-guide.pdf` with PyPDFLoader. Each page becomes a document with a page label for citations. |
| Split | [splitter.py](src/ttdocs/splitter.py) · `split_documents()` | Splits each page into chunks of up to 800 characters, targeting 150 characters of overlap to keep context around boundaries. Each chunk retains its page label. |
| Embed | [embeddings.py](src/ttdocs/embeddings.py) · `get_embedding_model()` | Creates the Jina client. When FAISS adds chunks, the client sends their text to `jina-code-embeddings-1.5b` to turn each passage into a numeric vector. |
| Store | [vectorstore.py](src/ttdocs/vectorstore.py) · `create_vector_store()` | Creates FAISS from the first batch, adds the remaining chunks in batches of up to 64, then saves the index locally. |

The included guide produces **770 pages and 2,865 chunks** with these settings.
The two files in `Data/faiss_index/` work together.

- `index.faiss` stores the vectors used for similarity search.
- `index.pkl` stores the text, metadata and the mapping from vector positions to documents.

The saved files let TTDocs reuse the index across restarts. Within one running process,
`get_vector_store()` caches the loaded index so the pipeline and search tool share it.

### 3. Create the agent

[llm.py](src/ttdocs/llm.py) provides `get_llm()`, which sets up the OpenRouter chat model
selected in [config.py](src/ttdocs/config.py). Then `build_agent()` in
[agent.py](src/ttdocs/agent.py) gives LangChain three things.

- The chat model decides when to call a tool and writes the reply.
- The [search_docs](src/ttdocs/tools.py) tool gives the model access to the guide.
- The system prompt tells the model to search first, cite the pages it uses and say when
  the passages do not contain the answer.

### 4. Follow a question through the app

For **What is a CUDA kernel?**, the intended flow is as follows.

1. The interface passes the question to `TTDocsPipeline.run()`. It calls `ask()` in
   [agent.py](src/ttdocs/agent.py) with the existing agent and the new question.
2. The model can call `search_docs(query)`. The prompt requests a search for every CUDA
   question, but the model decides whether to call the tool.
3. [tools.py](src/ttdocs/tools.py) asks FAISS for the four closest chunks. Jina embeds the
   search query using the same model used for the guide. FAISS compares the query vector
   with the saved vectors locally.
4. The tool returns the matching passages with labels such as `[Page 21]`. In the included
   guide, page 21 explains that a kernel runs on the GPU and can be launched from the host.
5. The model receives those passages through OpenRouter. Once it finishes, `ask()` returns
   the final message to the interface. Intermediate tool calls stay out of the displayed reply.

Streamlit displays earlier messages from the browser session. Each call to `ask()` sends
only the current question, so include any context needed for a follow-up.

## When to rebuild the index

If you change the PDF, chunk settings or embedding model, stop the app and move the
existing `Data/faiss_index/` folder aside as a backup. On the next start, TTDocs will
build a new index using Jina. It does not detect those changes automatically.
Changing the chat model or system prompt alone does not require re-indexing.

Only load index files you trust. Loading `index.pkl` uses Python pickle deserialization.

The [notebook](notebooks/ttdocs.ipynb) contains the original experiments. You can run
the app directly without running the notebook.
