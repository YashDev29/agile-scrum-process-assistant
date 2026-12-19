# Agile and Scrum Process Assistant - Initial Assignment Report

## 1. Project overview

PENDING: Final description after baseline and experiments.

Baseline: a terminal RAG application for Agile, Scrum, Kanban and LeSS questions grounded in four supplied PDF documents.

## 2. Knowledge base description

- 2020 Scrum Guide
- Agile Manifesto and Principles
- Kanban Guide
- LeSS Scaling Framework Guide

PENDING: document versions, intended coverage and extracted-content observations.

## 3. Baseline architecture

Implemented:

- PDF ingestion
- Semantic-style recursive character chunking
- Local embeddings
- FAISS indexing/retrieval
- Two-node LangGraph retrieve/generate workflow
- Source filename/page output
- Terminal interface

## 4. Embedding model comparison

PENDING.

Baseline model: `all-MiniLM-L6-v2`.

## 5. Chunking strategy comparison

PENDING.

Baseline: semantic-style recursive character chunking, 1000 characters, 200 overlap.

## 6. Search evaluation

PENDING - not implemented in this baseline phase.

## 7. Answer evaluation

PENDING - not implemented in this baseline phase.

## 8. LangGraph retry strategy

PENDING - not implemented in this baseline phase.

## 9. Experimental results

Baseline validation performed:

- Unit tests: 4 tests passed.
- PDFs discovered: 4.
- Non-empty extracted pages: 29.
- Semantic-style chunks created: 88.
- FAISS vectors stored: 88.
- FAISS loading verification: 88 vectors.
- Scrum accountability question: answer generated successfully with Scrum Guide pages 6-7-8 in retrieved source metadata.
- Unsupported rocket-building question: returned the configured unavailable-information response.
- Cross-document comparison query: retrieved Kanban Guide chunks successfully; formal multi-document answer quality and multi-PDF source coverage remain to be measured.

No embedding, chunking, search or answer quality scores are reported because those experiments were not implemented in this baseline phase.

## 10. Limitations and improvements

Known baseline limitations include PDF extraction quality, lack of OCR, retrieval-threshold non-use, and lack of formal grounding/evaluation.
