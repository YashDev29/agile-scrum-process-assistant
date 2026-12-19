"""Embedding provider factory."""

from langchain_huggingface import HuggingFaceEmbeddings


def create_embeddings(config: dict):
    provider = config["embeddings"]["provider"].lower()
    if provider != "huggingface":
        raise ValueError(f"Unsupported embedding provider '{provider}'")
    return HuggingFaceEmbeddings(
        model_name=config["embeddings"]["model_name"],
    )
