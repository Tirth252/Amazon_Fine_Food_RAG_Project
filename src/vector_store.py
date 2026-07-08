"""Pinecone index management and dense retrieval."""

from __future__ import annotations

import time

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from tqdm.auto import tqdm

from .config import Settings, get_settings


def get_pinecone_client(settings: Settings | None = None) -> Pinecone:
    settings = settings or get_settings()
    return Pinecone(api_key=settings.pinecone_api_key)


def ensure_index(
    pc: Pinecone,
    settings: Settings | None = None,
    recreate: bool = False,
) -> str:
    settings = settings or get_settings()
    name = settings.pinecone_index_name
    existing = {idx["name"] for idx in pc.list_indexes()}

    if name in existing and recreate:
        pc.delete_index(name)
        existing.discard(name)

    if name not in existing:
        pc.create_index(
            name=name,
            dimension=settings.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)

    return name


def build_vector_store(
    embeddings: Embeddings,
    settings: Settings | None = None,
) -> PineconeVectorStore:
    settings = settings or get_settings()
    return PineconeVectorStore(
        index_name=settings.pinecone_index_name,
        embedding=embeddings,
        pinecone_api_key=settings.pinecone_api_key,
    )


def index_documents(
    vector_store: PineconeVectorStore,
    chunks: list[Document],
    batch_size: int = 128,
) -> None:
    for start in tqdm(range(0, len(chunks), batch_size), desc="Upserting"):
        vector_store.add_documents(chunks[start : start + batch_size])
