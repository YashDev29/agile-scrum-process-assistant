"""Document ingestion for the Agile and Scrum Process Assistant."""

import sys
from pathlib import Path
from typing import List

import yaml
from dotenv import load_dotenv
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from pypdf import PdfReader
from tqdm import tqdm

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunking_strategies import get_text_splitter
from app.embeddings import create_embeddings
from app.logging_config import configure_logging

load_dotenv()


class DocumentIngestion:
    def __init__(
        self,
        config_path: str = "config.yaml",
        strategy: str = "semantic",
    ):
        self.project_root = Path(__file__).resolve().parent.parent
        with open(self.project_root / config_path, "r", encoding="utf-8") as config_file:
            self.config = yaml.safe_load(config_file)

        self.logger = configure_logging(self.config["app"].get("log_level", "INFO"))
        self.strategy_name = strategy
        self.pdf_dir = self.project_root / self.config["knowledge_base"]["documents_directory"]
        self.vectorstore_dir = (
            self.project_root / self.config["vectordb"]["persist_directory"]
        )
        self.text_splitter = get_text_splitter(
            strategy,
            self.config["chunking"]["chunk_size"],
            self.config["chunking"]["chunk_overlap"],
        )
        self.embeddings = create_embeddings(self.config)

    def load_pdfs(self) -> List[Document]:
        documents: List[Document] = []
        pdf_files = sorted(self.pdf_dir.glob("*.pdf"))
        if not pdf_files:
            self.logger.error("No PDF files found in %s", self.pdf_dir)
            return documents

        self.logger.info("Found %d PDF files", len(pdf_files))
        for pdf_path in tqdm(pdf_files, desc="Loading PDFs"):
            try:
                reader = PdfReader(pdf_path)
                for page_num, page in enumerate(reader.pages, start=1):
                    try:
                        text = page.extract_text() or ""
                    except Exception as exc:
                        self.logger.warning(
                            "Could not extract page %d from %s: %s",
                            page_num,
                            pdf_path.name,
                            exc,
                        )
                        continue
                    if text.strip():
                        documents.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source": pdf_path.name,
                                    "page": page_num,
                                    "total_pages": len(reader.pages),
                                },
                            )
                        )
            except Exception as exc:
                self.logger.error("Error loading %s: %s", pdf_path.name, exc)

        self.logger.info(
            "Loaded %d non-empty pages from %d PDF files",
            len(documents),
            len(pdf_files),
        )
        return documents

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        chunks = self.text_splitter.split_documents(documents)
        self.logger.info(
            "Chunking with %s created %d chunks",
            self.strategy_name,
            len(chunks),
        )
        if chunks:
            sizes = [len(chunk.page_content) for chunk in chunks]
            self.logger.info(
                "Chunk sizes - avg: %d, min: %d, max: %d",
                sum(sizes) // len(sizes),
                min(sizes),
                max(sizes),
            )
        return chunks

    def create_vectorstore(self, chunks: List[Document]):
        if not chunks:
            raise RuntimeError("Cannot create FAISS index from no chunks")
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings,
        )
        vectorstore.save_local(str(self.vectorstore_dir))
        self.logger.info("FAISS index saved to %s", self.vectorstore_dir)
        return vectorstore

    def run(self):
        documents = self.load_pdfs()
        if not documents:
            return
        chunks = self.chunk_documents(documents)
        vectorstore = self.create_vectorstore(chunks)
        sources = sorted({document.metadata["source"] for document in documents})
        self.logger.info("PDFs processed: %d", len(sources))
        self.logger.info("Non-empty pages: %d", len(documents))
        self.logger.info("Chunks created: %d", len(chunks))
        self.logger.info("Vectors stored: %d", vectorstore.index.ntotal)
        self.logger.info("Ready. Run: python -m app.main")


if __name__ == "__main__":
    requested_strategy = sys.argv[1] if len(sys.argv) > 1 else "semantic"
    DocumentIngestion(strategy=requested_strategy).run()
