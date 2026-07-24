from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from huge_rag.generation import (
    citations_for_ids,
    eligible_paper_evidence,
    inline_citation_ids,
    linkify_inline_citations,
)
from huge_rag.models import (
    AskRequest,
    AskResponse,
    EvidenceRecord,
    PPIAnalysisResult,
    QueryType,
    ScoreRecord,
)
from huge_rag.retrieval import classify_query, parse_numeric_filters


class AnswerService:
    def __init__(self, database, resolver, retriever, generator, settings) -> None:
        self.database = database
        self.resolver = resolver
        self.retriever = retriever
        self.generator = generator
        self.settings = settings

    def answer(
        self,
        request: AskRequest,
        *,
        evidence_override: list[EvidenceRecord] | None = None,
        scores_override: list[ScoreRecord] | None = None,
        ppi_analysis_override: PPIAnalysisResult | None = None,
    ) -> AskResponse:
        request_id = str(uuid4())
        query_type = classify_query(request.question)
        entities = self.resolver.resolve(
            request.question,
            explicit_gene=request.gene,
            explicit_phenotype=request.phenotype,
        )
        minimum, maximum, limit = parse_numeric_filters(request.question)
        scores = scores_override or []
        if scores_override is None and query_type in {
            QueryType.SCORE,
            QueryType.RANKING,
            QueryType.COMBINED,
        }:
            scores = self.database.query_scores(
                genes=entities.genes or None,
                phenotypes=entities.phenotypes or None,
                minimum=minimum,
                maximum=maximum,
                limit=limit,
            )
        evidence = evidence_override
        if evidence is None:
            evidence = self.retriever.retrieve(
                request.question,
                genes=entities.genes or None,
                phenotypes=entities.phenotypes or None,
            )
        warnings: list[str] = []
        if not scores and query_type in {QueryType.SCORE, QueryType.RANKING, QueryType.COMBINED}:
            warnings.append("No matching HuGE score observation was retrieved.")
        unavailable_pairs = [
            f"{score.gene_symbol}/{score.phenotype_code}"
            for score in scores
            if score.score is None or score.status != "success"
        ]
        if unavailable_pairs:
            warnings.append(
                "No HuGE score is available for: " + ", ".join(unavailable_pairs) + "."
            )
        paper_evidence = eligible_paper_evidence(evidence)
        if not paper_evidence:
            warnings.append("No eligible paper evidence was retrieved.")
        generated = self.generator.generate(
            question=request.question,
            scores=scores,
            evidence=evidence,
            ppi_analysis=ppi_analysis_override,
        )
        citations, invalid_ids = citations_for_ids(generated.citation_ids, scores, evidence)
        if invalid_ids:
            warnings.append("Model returned invalid citation IDs: " + ", ".join(invalid_ids))
        warnings.extend(generated.warnings)
        paper_citations = [citation for citation in citations if citation.paper_url]
        inline_ids = set(inline_citation_ids(generated.answer))
        inline_paper_citations = [
            citation for citation in paper_citations if citation.citation_id in inline_ids
        ]
        answer = generated.answer
        if paper_evidence and not inline_paper_citations:
            answer = (
                "The system withheld the generated answer because it did not contain "
                "an inline citation to an eligible paper."
            )
            warnings.append("The model did not provide a valid inline paper citation.")
        answer = linkify_inline_citations(answer, citations)
        newest = self.database.newest_access_time()
        if newest and newest < datetime.now(UTC) - timedelta(days=self.settings.stale_after_days):
            warnings.append(
                f"The newest indexed source is older than {self.settings.stale_after_days} days."
            )
        return AskResponse(
            answer=answer,
            query_type=query_type,
            resolved_genes=entities.genes,
            resolved_phenotypes=entities.phenotypes,
            scores=scores,
            evidence=evidence,
            ppi_analysis=ppi_analysis_override,
            citations=citations,
            data_access_date=newest,
            warnings=list(dict.fromkeys(warnings)),
            reproducibility={
                "llm_provider": getattr(
                    self.settings,
                    "llm_provider",
                    "openai_compatible",
                ),
                "llm_model": self.settings.llm_model,
                "query_encoder": self.settings.query_encoder,
                "article_encoder": self.settings.article_encoder,
                "cross_encoder": self.settings.cross_encoder,
                "retrieval_candidates": self.settings.retrieval_candidates,
                "rerank_candidates": self.settings.rerank_candidates,
                "evidence_limit": self.settings.evidence_limit,
                "ppi_enabled": ppi_analysis_override is not None,
                "ppi_orchestration": (
                    "langchain-core" if ppi_analysis_override is not None else None
                ),
                "ppi_network_sha256": (
                    ppi_analysis_override.enrichment.network_sha256
                    if ppi_analysis_override is not None
                    else None
                ),
                "ppi_confidence_threshold": (
                    ppi_analysis_override.enrichment.confidence_threshold
                    if ppi_analysis_override is not None
                    else None
                ),
                "llm_usage": generated.usage,
            },
            request_id=request_id,
        )
