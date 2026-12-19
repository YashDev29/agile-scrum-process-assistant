# Agile and Scrum Process Assistant

## Project overview

This backend RAG application answers questions about Agile and Scrum processes using four supplied PDF documents:

- Scrum Guide
- Agile Manifesto and Principles
- Kanban Guide
- LeSS Scaling Framework Guide

The baseline uses the architecture of `rag-fitness-agent`: PDFs are extracted and chunked, chunks are embedded locally, stored in FAISS, retrieved for a question, and supplied to an OpenAI chat model through a LangGraph retrieve-then-generate workflow.

## Business problem and objectives

Teams need concise answers grounded in official process guidance. The assistant is intended to reduce manual searching while preserving source filenames and page numbers. It must not treat general model knowledge as evidence.

## Technology stack

- Python
- LangChain
- LangGraph
- FAISS
- Hugging Face sentence-transformers
- OpenAI chat models
- `pypdf`
- YAML configuration

## Architecture

```mermaid
flowchart LR
    PDFs["Four Agile/Scrum PDFs"] --> Ingest["PDF ingestion"]
    Ingest --> Chunk["Chunking"]
    Chunk --> Embed["Hugging Face embeddings"]
    Embed --> FAISS["FAISS vector store"]
    Question["User question"] --> Retrieve["Retrieve top-k chunks"]
    FAISS --> Retrieve
    Retrieve --> Context["Source-labelled context"]
    Context --> Generate["LLM generation"]
    Generate --> Answer["Answer and citations"]
```

## Folder structure

```text
agile-scrum-process-assistant/
  app/
    __init__.py
    agent.py
    chunking_strategies.py
    embeddings.py
    graph.py
    ingest.py
    logging_config.py
    main.py
    retriever.py
  data/docs/
  tests/
  config.yaml
  requirements.txt
  README.md
  ARCHITECTURE.md
  PROJECT_REPORT.md
  .env.example
  .gitignore
```

## Module responsibilities

- `app/ingest.py`: PDF discovery/loading, page extraction, chunking, embedding, FAISS creation and ingestion statistics.
- `app/chunking_strategies.py`: semantic, recursive and token-based splitter factories. Baseline execution is semantic.
- `app/embeddings.py`: embedding-provider factory. The baseline provider is local Hugging Face.
- `app/retriever.py`: FAISS loading and similarity retrieval.
- `app/agent.py`: LLM/prompt setup and LangGraph retrieve/generate nodes.
- `app/graph.py`: typed baseline graph state.
- `app/main.py`: terminal interaction and source formatting.
- `app/logging_config.py`: shared standard-library console logging.

## PDF ingestion

Each PDF is opened with `pypdf.PdfReader`. Non-empty pages become LangChain `Document` objects with `source`, `page`, and `total_pages` metadata. Page extraction failures are logged and skipped. PDFs with no extractable text do not become usable chunks.

Ingestion reports PDF, non-empty page, chunk and vector counts.

## Baseline chunking

The baseline uses semantic-style recursive character chunking:

- Chunk size: 1000 characters
- Chunk overlap: 200 characters
- Separators include section breaks, paragraphs, lines and punctuation

The same 1000-character/200-character configuration is also used for the recursive alternative; token-based chunking uses 512 tokens/128 overlap if selected.

## Baseline embedding model

The baseline embedding model is `all-MiniLM-L6-v2`, provided locally through the supported `langchain_huggingface.HuggingFaceEmbeddings` integration. Dimension in the configuration is 384. The model used for ingestion must also be used when loading/querying the FAISS index.

## FAISS and retrieval

Chunks are embedded and passed to `FAISS.from_documents`; the index is saved under `./vectorstore`. Runtime loading uses `FAISS.load_local` and the same embedding object. Retrieval performs `similarity_search` with `top_k: 3`.

The configured similarity threshold is currently retained for future use but is not applied by the baseline retrieval node.

## LangGraph architecture

```mermaid
flowchart LR
    START["User question"] --> Retrieve["retrieve"]
    Retrieve --> Generate["generate"]
    Generate --> END["Answer and sources"]
```

Graph state contains:

- `question`
- `context`
- `answer`
- `sources`

The retrieve node performs FAISS search and collects source/page metadata. The generate node formats source-labelled context and invokes the chat model.

## Answer generation and citations

The prompt requires source-grounded answers and an explicit unavailable-information response. Retrieved source labels are included in context and source metadata is returned to the terminal. The final answer should cite document filenames and pages.

## Environment setup

Use the project interpreter:

```text
F:\AI_Course11\Day5\Langchain\agile-scrum-process-assistant\.venv\Scripts\python.exe
```

The existing virtual environment should not be recreated.

An OpenAI credential must be available as `OPENAI_API_KEY` in the environment or a local `.env` file. `.env.example` shows the variable name only. Never commit the real credential.

Verify dependencies:

```powershell
Set-Location F:\AI_Course11\Day5\Langchain\agile-scrum-process-assistant
.\venv\Scripts\python.exe -m pip check
```

Install missing dependencies only into this environment:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Configuration

Edit `config.yaml` for knowledge-base path, chunking, embedding, FAISS, retrieval and LLM settings. Baseline values match the reference project:

- Embedding: `all-MiniLM-L6-v2`
- Chunking: semantic/1000 characters/200 overlap
- Retrieval: top 3
- LLM: `gpt-4.1-mini`, temperature 0

## Ingestion commands

```powershell
Set-Location F:\AI_Course11\Day5\Langchain\agile-scrum-process-assistant
.\venv\Scripts\python.exe app\ingest.py semantic
```

Other supported configured strategies:

```powershell
.\venv\Scripts\python.exe app\ingest.py recursive
.\venv\Scripts\python.exe app\ingest.py token_based
.\venv\Scripts\python.exe app\ingest.py sentence_based
.\venv\Scripts\python.exe app\ingest.py header_section_aware
```

`sentence_based` groups complete sentences up to the configured chunk size.
`header_section_aware` detects Markdown-style, numbered and uppercase PDF heading lines,
keeps sections together, and uses recursive splitting for sections larger than the configured size.

The baseline assignment configuration is semantic.

## Agent execution

```powershell
.\venv\Scripts\python.exe -m app.main
```

## Example question types

- What are the accountabilities of the Scrum Team?
- What is the purpose of a Sprint Review?
- What does the Agile Manifesto say about responding to change?
- What flow metrics are discussed in the Kanban Guide?
- How does LeSS relate to Scrum Teams?
- Compare Kanban and Scrum using only the supplied guides.

Actual answers depend on PDF text extraction and retrieval.

## Testing

Run:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

The baseline tests check configuration, splitter behavior, PDF count and page extraction.

Baseline validation performed in this workspace:

- 4 unit tests passed.
- 4 PDFs were discovered.
- 29 non-empty pages were extracted.
- Semantic-style ingestion created 88 chunks and 88 FAISS vectors.
- FAISS loaded successfully with 88 vectors.
- A Scrum accountability question generated an answer with source metadata.
- An unrelated unsupported question returned the unavailable-information response.
- A cross-document query successfully performed Kanban retrieval.

These are implementation checks, not assignment search/answer quality experiment scores.

## Known limitations

- Retrieval is not relevance-threshold filtered.
- No OCR is implemented.
- No evaluation, reranking or retry workflow is implemented in this baseline.
- A PDF's extractable text quality depends on its source.
- Citations are source/page metadata from retrieved chunks, not clause/section citations.
- The prompt reduces unsupported answers but cannot mathematically guarantee grounding.

## Future improvements

Alternative embeddings and chunking experiments, retrieval and answer evaluation metrics, conditional LangGraph routing, retries and a 10-question evaluation dataset are separate future phases.
