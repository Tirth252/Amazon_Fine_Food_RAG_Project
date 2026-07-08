"""Two-stage chunking: structural pre-split, then semantic re-grouping.

Reviews vary from one-liners to essays, so a fixed-size split loses context.
We coarse-split long reviews on natural boundaries, then use a SemanticChunker
to keep topically-coherent spans together.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter


class MultiStageChunker:
    def __init__(
        self,
        embeddings: Embeddings,
        semantic_min_chars: int = 500,
        pre_split_chunk_size: int = 2000,
        pre_split_overlap: int = 200,
        breakpoint_threshold_type: str = "percentile",
        breakpoint_threshold_amount: float = 90.0,
    ) -> None:
        self.semantic_min_chars = semantic_min_chars
        self._pre_splitter = RecursiveCharacterTextSplitter(
            chunk_size=pre_split_chunk_size,
            chunk_overlap=pre_split_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        )
        self._semantic_splitter = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type=breakpoint_threshold_type,
            breakpoint_threshold_amount=breakpoint_threshold_amount,
        )

    def split_document(self, doc: Document) -> list[Document]:
        # Short reviews are already one coherent thought.
        if len(doc.page_content) < self.semantic_min_chars:
            return [self._with_chunk_meta(doc, 0)]

        chunks: list[Document] = []
        for piece in self._pre_splitter.split_documents([doc]):
            semantic = self._semantic_splitter.create_documents(
                [piece.page_content], metadatas=[piece.metadata]
            )
            chunks.extend(semantic or [piece])  # never drop a review

        return [self._with_chunk_meta(c, i) for i, c in enumerate(chunks)]

    def split_documents(self, docs: list[Document]) -> list[Document]:
        chunks: list[Document] = []
        for doc in docs:
            chunks.extend(self.split_document(doc))
        return chunks

    @staticmethod
    def _with_chunk_meta(doc: Document, chunk_index: int) -> Document:
        meta = dict(doc.metadata)
        meta["chunk_index"] = chunk_index
        meta["parent_review_id"] = meta.get("review_id")
        return Document(page_content=doc.page_content, metadata=meta)
