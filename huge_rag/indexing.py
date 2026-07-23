from __future__ import annotations

from huge_rag.database import Database
from huge_rag.documents import chunk_section, content_hash


class DocumentIndexer:
    def __init__(self, database: Database, embedder) -> None:
        self.database = database
        self.embedder = embedder

    def index_pending(self, *, limit: int = 500) -> tuple[int, int]:
        documents = self.database.documents_needing_index(limit=limit)
        document_count = 0
        chunk_count = 0
        for document in documents:
            chunks = chunk_section(document["content"])
            embeddings = self.embedder.embed_documents(
                chunks, titles=[document["title"]] * len(chunks)
            )
            rows = [
                (index, text, content_hash(text), embedding)
                for index, (text, embedding) in enumerate(zip(chunks, embeddings, strict=True))
            ]
            chunk_count += self.database.replace_chunks(document["id"], rows)
            document_count += 1
        return document_count, chunk_count
