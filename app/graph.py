"""LangGraph state used by the baseline RAG workflow."""

from typing import List
from typing import TypedDict

from langchain.schema import Document


class GraphState(TypedDict):
    question: str
    context: List[Document]
    answer: str
    sources: List[dict]
