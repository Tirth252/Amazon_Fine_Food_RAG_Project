"""Multi-stage chunking pipeline using semantic embedding models.

Amazon Fine Food reviews range from one-liners to multi-paragraph essays.
Naively splitting on a fixed character count severs sentences and destroys the
context a retriever needs. This module implements a **two-stage** pipeline:

  Stage 1 — Structural pre-split
      A ``RecursiveCharacterTextSplitter`` breaks very long reviews on natural
      boundaries (paragraphs -> sentences) so no single unit is enormous. Short
      reviews pass through untouched.

  Stage 2 — Semantic chunking
      A ``SemanticChunker`` (driven by the same embedding model used for
      retrieval) re-groups adjacent sentences by embedding similarity, keeping
      semantically coherent spans together and splitting only where the topic
      genuinely shifts. This preserves context across lengthy, unstructured
      reviews — the core goal of the chunking stage.

Chunk metadata is preserved and enriched with ``chunk_index`` /
``parent_review_id`` so a generated answer can be traced back to the exact
review it came from.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter


class MultiStageChunker:
    """Two-stage (structural -> semantic) chunker for review documents."""

    def __init__(
        self,
        embeddings: Embeddings,
        # Reviews shorter than this many characters skip semantic chunking —
        # they are already a single coherent thought.
        semantic_min_chars: int = 500,
        # Stage-1 coarse split parameters.
        pre_split_chunk_size: int = 2000,
        pre_split_overlap: int = 200,
        # SemanticChunker breakpoint sensitivity.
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
        """Chunk a single review into one or more context-preserving chunks."""
        # Short reviews: keep whole. Semantic chunking a single sentence just
        # adds embedding calls for no benefit.
        if len(doc.page_content) < self.semantic_min_chars:
            return [self._with_chunk_meta(doc, chunk_index=0)]

        # Stage 1: coarse structural split of very long reviews.
        coarse = self._pre_splitter.split_documents([doc])

        # Stage 2: semantic re-grouping of each coarse piece.
        chunks: list[Document] = []
        for piece in coarse:
            semantic_chunks = self._semantic_splitter.create_documents(
                [piece.page_content], metadatas=[piece.metadata]
            )
            # SemanticChunker may return nothing for degenerate input; fall back
            # to the coarse piece so we never silently drop a review.
            chunks.extend(semantic_chunks or [piece])

        return [self._with_chunk_meta(c, chunk_index=i) for i, c in enumerate(chunks)]

    def split_documents(self, docs: list[Document]) -> list[Document]:
        """Chunk a corpus of reviews."""
        all_chunks: list[Document] = []
        for doc in docs:
            all_chunks.extend(self.split_document(doc))
        return all_chunks

    @staticmethod
    def _with_chunk_meta(doc: Document, chunk_index: int) -> Document:
        """Attach chunk-tracking metadata so answers stay traceable."""
        meta = dict(doc.metadata)
        meta["chunk_index"] = chunk_index
        meta["parent_review_id"] = meta.get("review_id")
        return Document(page_content=doc.page_content, metadata=meta)
