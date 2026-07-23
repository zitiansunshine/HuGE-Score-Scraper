from __future__ import annotations

from huge_rag.config import Settings
from huge_rag.database import Database
from huge_rag.embeddings import MedCPTEmbedder
from huge_rag.generation import create_generation_client
from huge_rag.retrieval import EntityResolver, HybridRetriever
from huge_rag.service import AnswerService


class ApplicationContainer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.database = Database(settings.database_url)
        self.embedder = MedCPTEmbedder(
            query_model=settings.query_encoder,
            article_model=settings.article_encoder,
            cross_model=settings.cross_encoder,
            device=settings.embedding_device,
        )
        self.resolver = EntityResolver(self.database)
        self.retriever = HybridRetriever(
            self.database,
            self.embedder,
            candidates=settings.retrieval_candidates,
            rerank_candidates=settings.rerank_candidates,
            evidence_limit=settings.evidence_limit,
        )
        self.generator = create_generation_client(
            provider=settings.llm_provider,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
            anthropic_api_version=settings.anthropic_api_version,
        )
        self.answer_service = AnswerService(
            self.database,
            self.resolver,
            self.retriever,
            self.generator,
            settings,
        )

    def open(self) -> None:
        self.database.open()

    def close(self) -> None:
        self.generator.close()
        self.database.close()
