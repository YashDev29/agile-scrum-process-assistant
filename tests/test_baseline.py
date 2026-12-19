import sys
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.chunking_strategies import get_text_splitter
from app.ingest import DocumentIngestion


class BaselineTests(unittest.TestCase):
    def test_config_loads(self):
        with open(PROJECT_ROOT / "config.yaml", "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        self.assertEqual(config["embeddings"]["model_name"], "all-MiniLM-L6-v2")
        self.assertEqual(config["chunking"]["chunk_size"], 1000)
        self.assertEqual(config["chunking"]["chunk_overlap"], 200)

    def test_semantic_splitter(self):
        splitter = get_text_splitter("semantic", 1000, 200)
        chunks = splitter.split_text("A paragraph.\n\nA second paragraph.")
        self.assertTrue(chunks)

    def test_sentence_based_splitter(self):
        splitter = get_text_splitter("sentence_based", 100, 20)
        chunks = splitter.split_text(
            "Scrum uses defined accountabilities. It includes events and artifacts."
        )
        self.assertTrue(chunks)
        self.assertIn("Scrum", " ".join(chunks))

    def test_header_section_aware_splitter(self):
        splitter = get_text_splitter("header_section_aware", 100, 20)
        chunks = splitter.split_text(
            "INTRODUCTION\nThis is introductory text.\n\n"
            "SCRUM TEAM\nThe Scrum Team consists of accountabilities."
        )
        self.assertTrue(chunks)
        self.assertTrue(any("SCRUM TEAM" in chunk for chunk in chunks))

    def test_four_pdf_documents_exist(self):
        pdf_dir = PROJECT_ROOT / "data" / "docs"
        self.assertEqual(len(list(pdf_dir.glob("*.pdf"))), 4)

    def test_pdf_ingestion_creates_documents(self):
        ingestion = DocumentIngestion(strategy="semantic")
        documents = ingestion.load_pdfs()
        self.assertTrue(documents)
        for document in documents:
            self.assertIn("source", document.metadata)
            self.assertIn("page", document.metadata)


if __name__ == "__main__":
    unittest.main()
