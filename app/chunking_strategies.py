"""Configurable chunking strategies used by the baseline RAG application."""

import re
from typing import List, Optional

from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    TextSplitter,
    TokenTextSplitter,
)


class ChunkingStrategies:
    @staticmethod
    def token_based(chunk_size: int = 512, chunk_overlap: int = 128):
        return TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name="cl100k_base",
        )

    @staticmethod
    def semantic(chunk_size: int = 1000, chunk_overlap: int = 200):
        separators = [
            "\n\n\n",
            "\n\n",
            "\n",
            ". ",
            "! ",
            "? ",
            "; ",
            ", ",
            " ",
            "",
        ]
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
            is_separator_regex=False,
            keep_separator=True,
        )

    @staticmethod
    def recursive(
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None,
    ):
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or ["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            length_function=len,
            is_separator_regex=False,
        )

    @staticmethod
    def sentence_based(chunk_size: int = 1000, chunk_overlap: int = 200):
        return SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    @staticmethod
    def header_section_aware(chunk_size: int = 1000, chunk_overlap: int = 200):
        return HeaderSectionSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


class SentenceSplitter(TextSplitter):
    """Groups sentences until the configured character limit is reached."""

    def split_text(self, text: str) -> List[str]:
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.strip()
        ]
        return self._merge_splits(sentences, " ")


class HeaderSectionSplitter(TextSplitter):
    """Splits PDF text at detected heading boundaries."""

    def _is_heading(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped or len(stripped) > 120:
            return False
        if re.match(r"^#{1,6}\s+", stripped):
            return True
        if re.match(r"^\d+(?:\.\d+)*[\s.)-]+", stripped):
            return True
        if (
            len(stripped) >= 3
            and any(character.isalpha() for character in stripped)
            and stripped.upper() == stripped
        ):
            return True
        return False

    def split_text(self, text: str) -> List[str]:
        lines = text.splitlines()
        sections: List[str] = []
        current: List[str] = []

        for line in lines:
            if self._is_heading(line) and current:
                section = "\n".join(current).strip()
                if section:
                    sections.append(section)
                current = [line]
            else:
                current.append(line)

        if current:
            section = "\n".join(current).strip()
            if section:
                sections.append(section)

        if not sections:
            sections = [text.strip()] if text.strip() else []

        fallback = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks: List[str] = []
        for section in sections:
            if len(section) <= self._chunk_size:
                chunks.append(section)
            else:
                chunks.extend(fallback.split_text(section))
        return chunks


def get_text_splitter(strategy: str, chunk_size: int, chunk_overlap: int):
    normalized = strategy.lower()
    if normalized == "token_based":
        return ChunkingStrategies.token_based(
            chunk_size=512,
            chunk_overlap=128,
        )
    if normalized == "recursive":
        return ChunkingStrategies.recursive(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if normalized == "sentence_based":
        return ChunkingStrategies.sentence_based(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if normalized in {"header_section_aware", "header_section"}:
        return ChunkingStrategies.header_section_aware(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if normalized == "semantic":
        return ChunkingStrategies.semantic(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    raise ValueError(
        f"Unknown chunking strategy '{strategy}'. "
        "Choose semantic, recursive, token_based, sentence_based, "
        "or header_section_aware."
    )
