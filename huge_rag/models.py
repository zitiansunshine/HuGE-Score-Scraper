from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


def classify_huge_score(score: float | None) -> str | None:
    """Return the highest HuGE evidence category whose threshold is met."""
    if score is None:
        return None
    if score >= 350:
        return "Compelling"
    if score >= 100:
        return "Extreme"
    if score >= 30:
        return "Very Strong"
    if score >= 10:
        return "Strong"
    if score >= 3:
        return "Moderate"
    if score > 1:
        return "Anecdotal"
    return "No Evidence"


class ScrapeStatus(StrEnum):
    SUCCESS = "success"
    INVALID_INPUT = "invalid_input"
    NOT_FOUND = "not_found"
    EXTRACTION_ERROR = "extraction_error"


class ScrapeResult(BaseModel):
    gene_symbol: str
    phenotype_code: str
    score: float | None = None
    source_url: str
    accessed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    scraper_version: str = "unknown"
    raw_text: str = ""
    status: ScrapeStatus
    error: str | None = None
    attempts: int = 1
    diagnostic_html: str | None = None
    diagnostic_screenshot: str | None = None

    @field_validator("score")
    @classmethod
    def validate_score(cls, value: float | None) -> float | None:
        if value is not None and (value < 0 or value > 1_000_000):
            raise ValueError("HuGE score is outside the accepted range")
        return value


class ScoreRecord(BaseModel):
    id: int | None = None
    gene_symbol: str
    phenotype_code: str
    score: float | None = None
    source_url: str
    accessed_at: datetime
    scraper_version: str = "unknown"
    raw_text: str = ""
    status: str = "success"
    error: str | None = None
    strength: str | None = None

    @model_validator(mode="after")
    def assign_strength(self) -> ScoreRecord:
        self.strength = (
            classify_huge_score(self.score)
            if self.status == ScrapeStatus.SUCCESS and self.score is not None
            else None
        )
        return self


class DocumentRecord(BaseModel):
    source_id: str
    source_type: str
    title: str
    content: str
    source_url: str
    gene_symbol: str | None = None
    phenotype_code: str | None = None
    evidence_type: str = "general"
    pmid: str | None = None
    doi: str | None = None
    pmcid: str | None = None
    journal: str | None = None
    publisher: str | None = None
    publication_types: list[str] = Field(default_factory=list)
    paper_url: str | None = None
    pubmed_url: str | None = None
    is_preprint: bool = False
    journal_priority: int = 0
    citation_eligible: bool = False
    exclusion_reason: str | None = None
    publication_date: date | None = None
    accessed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    search_query: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    content_hash: str


class EvidenceRecord(BaseModel):
    chunk_id: int
    document_id: int
    source_id: str
    source_type: str
    title: str
    text: str
    source_url: str
    gene_symbol: str | None = None
    phenotype_code: str | None = None
    evidence_type: str = "general"
    pmid: str | None = None
    doi: str | None = None
    pmcid: str | None = None
    journal: str | None = None
    publication_types: list[str] = Field(default_factory=list)
    paper_url: str | None = None
    pubmed_url: str | None = None
    is_preprint: bool = False
    journal_priority: int = 0
    citation_eligible: bool = False
    accessed_at: datetime
    lexical_rank: int | None = None
    vector_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None


class QueryType(StrEnum):
    SCORE = "score_lookup"
    RANKING = "ranking_or_filtering"
    EVIDENCE = "evidence_explanation"
    COMBINED = "combined_analysis"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)
    gene: str | None = None
    phenotype: str | None = None


class PipelineRequest(BaseModel):
    gene: str = Field(min_length=1, max_length=2_000)
    trait: str = Field(min_length=1, max_length=2_000)


class Citation(BaseModel):
    citation_id: str
    source_url: str
    title: str
    source_type: str
    pmid: str | None = None
    doi: str | None = None
    journal: str | None = None
    paper_url: str | None = None
    pubmed_url: str | None = None
    is_preprint: bool = False
    accessed_at: datetime


class AskResponse(BaseModel):
    answer: str
    query_type: QueryType
    resolved_genes: list[str] = Field(default_factory=list)
    resolved_phenotypes: list[str] = Field(default_factory=list)
    scores: list[ScoreRecord] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    data_access_date: datetime | None = None
    warnings: list[str] = Field(default_factory=list)
    reproducibility: dict[str, Any] = Field(default_factory=dict)
    request_id: str


class HealthResponse(BaseModel):
    status: str
    database: str
    version: str
