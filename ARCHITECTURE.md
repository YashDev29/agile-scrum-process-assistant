# Architecture

## Overview

The application follows `rag-fitness-agent`: PDF extraction, chunking, embeddings, FAISS persistence/loading, semantic retrieval and LangGraph generation.

The domain and knowledge base differ. The Agile project uses four official process documents and an Agile/Scrum-specific prompt.

## Folder structure

```text
app/
  ingest.py
  chunking_strategies.py
  embeddings.py
  retriever.py
  agent.py
  graph.py
  main.py
  logging_config.py
data/docs/
tests/
config.yaml
```

## Component interactions

```mermaid
flowchart TD
    Config["config.yaml"] --> Ingest["DocumentIngestion"]
    Config --> Agent["RAGAgent"]
    Ingest --> PDFs["PDF pages"]
    PDFs --> Splitter["Chunk splitter"]
    Splitter --> Embed["Embedding provider"]
    Embed --> FAISS["FAISS"]
    Agent --> Load["Load FAISS"]
    Agent --> Graph["LangGraph"]
    Load --> Graph
    Graph --> CLI["Terminal"]
```

## PDF ingestion flow

1. Read `knowledge_base.documents_directory`.
2. Enumerate PDF files.
3. Open each PDF.
4. Extract non-empty pages.
5. Attach source/page/total-pages metadata.
6. Split into chunks.
7. Embed chunks.
8. Persist FAISS.

Unreadable PDFs and page extraction failures are logged; processing continues where possible.

## Embedding and FAISS workflow

The configured embedding provider is created once for ingestion and once for runtime loading/querying. The baseline uses `all-MiniLM-L6-v2`. FAISS uses `FAISS.from_documents` during ingestion and `FAISS.load_local` during runtime.

An index built with one model must not be queried with another.

## LangGraph orchestration

`GraphState` is a `TypedDict` containing question, context, answer and sources. `StateGraph` has retrieve and generate nodes connected:

```text
START -> retrieve -> generate -> END
```

The graph is compiled per agent initialization/query pattern and contains no evaluation or retry nodes in this baseline.

## State management

LangGraph mutates state dictionaries in place in the reference style. Documents remain LangChain `Document` objects in `context`; citation metadata is normalized in `sources`.

## Source citation flow

Retrieved documents carry PDF filename and page metadata. The retrieve node copies these fields into source records. The generate node places source/page labels around context text. The CLI formats and prints unique source-page references.

## Configuration architecture

`config.yaml` centralizes:

- Knowledge-base directory
- Chunking settings
- Embedding provider/model
- FAISS path
- Retrieval top-k
- LLM provider/model/temperature
- Application logging

Future embedding/chunking experiments can use the factories and separate vectorstore directories, although baseline code currently uses the configured shared index path.

## Technical decisions

- Baseline embedding and chunking remain identical to the reference.
- Standard-library logging replaces Loguru for baseline modules.
- Streamlit and deployment files are omitted.
- Evaluation and retry modules are intentionally absent.
- Separate embedding and chunking factories keep future experiments modular.
