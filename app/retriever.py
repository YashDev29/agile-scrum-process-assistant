"""FAISS retrieval helpers."""

from langchain_community.vectorstores import FAISS


def load_vectorstore(path: str, embeddings):
    return FAISS.load_local(
        path,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve_documents(vectorstore, question: str, top_k: int):
    return vectorstore.similarity_search(question, k=top_k)
