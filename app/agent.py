"""RAG agent and baseline LangGraph workflow."""

import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.embeddings import create_embeddings
from app.graph import GraphState
from app.retriever import load_vectorstore, retrieve_documents

load_dotenv()


class RAGAgent:
    def __init__(self, config_path: str = "config.yaml"):
        self.project_root = Path(__file__).resolve().parent.parent
        with open(self.project_root / config_path, "r", encoding="utf-8") as config_file:
            self.config = yaml.safe_load(config_file)

        self.embeddings = create_embeddings(self.config)
        vectorstore_dir = (
            self.project_root / self.config["vectordb"]["persist_directory"]
        )
        self.vectorstore = load_vectorstore(str(vectorstore_dir), self.embeddings)
        self.llm = ChatOpenAI(
            model=self.config["llm"]["model"],
            temperature=self.config["llm"]["temperature"],
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an Agile and Scrum Process Assistant.

Answer the user's question using ONLY the retrieved context below.
The context comes from official Scrum, Agile, Kanban, and LeSS documents.

Rules:
1. Use only supplied context; do not use general knowledge to add facts.
2. If multiple documents are relevant, compare or combine them only when the context supports it.
3. If sufficient supporting context is unavailable, say: "Sufficient supporting information is unavailable in the provided documents."
4. Cite the source document and page in your answer.
5. Be concise and specific. Do not invent sections, clauses, roles, events, or metrics.

Retrieved context:
{context}
""",
                ),
                ("human", "{question}"),
            ]
        )

    def retrieve_node(self, state: GraphState) -> GraphState:
        documents = retrieve_documents(
            self.vectorstore,
            state["question"],
            self.config["retrieval"]["top_k"],
        )
        sources = [
            {
                "source": document.metadata.get("source", "Unknown"),
                "page": document.metadata.get("page", "N/A"),
            }
            for document in documents
        ]
        state["context"] = documents
        state["sources"] = sources
        return state

    def generate_node(self, state: GraphState) -> GraphState:
        if not state["context"]:
            state["answer"] = (
                "Sufficient supporting information is unavailable in the provided documents."
            )
            return state

        context_text = "\n\n".join(
            (
                f"[Source: {document.metadata.get('source', 'Unknown')}, "
                f"Page: {document.metadata.get('page', 'N/A')}]\n"
                f"{document.page_content}"
            )
            for document in state["context"]
        )
        response = (self.prompt | self.llm).invoke(
            {
                "context": context_text,
                "question": state["question"],
            }
        )
        state["answer"] = response.content
        return state

    def build_graph(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("generate", self.generate_node)
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        return workflow.compile()

    def query(self, question: str) -> dict:
        graph = self.build_graph()
        result = graph.invoke(
            {
                "question": question,
                "context": [],
                "answer": "",
                "sources": [],
            }
        )
        return {
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
        }
