from __future__ import annotations

import re
from dataclasses import dataclass

from huge_rag.models import EvidenceRecord, QueryType
from huge_rag.normalization import normalize_gene, term_in_text

RANKING_RE = re.compile(r"\b(top|highest|strongest|rank|ranking|above|below|greater|less)\b", re.I)
EVIDENCE_RE = re.compile(
    r"\b(why|evidence|support|mechanism|explain|publication|literature|association)\b", re.I
)
SCORE_RE = re.compile(r"\b(score|huge)\b", re.I)


@dataclass
class ResolvedEntities:
    genes: list[str]
    phenotypes: list[str]


def classify_query(question: str) -> QueryType:
    ranking = bool(RANKING_RE.search(question))
    evidence = bool(EVIDENCE_RE.search(question))
    score = bool(SCORE_RE.search(question)) or ranking
    if score and evidence:
        return QueryType.COMBINED
    if ranking:
        return QueryType.RANKING
    if score:
        return QueryType.SCORE
    return QueryType.EVIDENCE


def parse_numeric_filters(question: str) -> tuple[float | None, float | None, int]:
    minimum = None
    maximum = None
    above = re.search(
        r"\b(?:above|greater than|at least|>=?)\s*([0-9]+(?:\.[0-9]+)?)", question, re.I
    )
    below = re.search(
        r"\b(?:below|less than|at most|<=?)\s*([0-9]+(?:\.[0-9]+)?)", question, re.I
    )
    top = re.search(r"\btop\s+([0-9]+)\b", question, re.I)
    if above:
        minimum = float(above.group(1))
    if below:
        maximum = float(below.group(1))
    limit = min(max(int(top.group(1)) if top else 100, 1), 1_000)
    return minimum, maximum, limit


class EntityResolver:
    def __init__(self, database) -> None:
        self.database = database

    def resolve(
        self,
        question: str,
        *,
        explicit_gene: str | None = None,
        explicit_phenotype: str | None = None,
    ) -> ResolvedEntities:
        gene_rows, phenotype_rows = self.database.list_entities()
        genes: list[str] = []
        phenotypes: list[str] = []
        if explicit_gene:
            genes.append(normalize_gene(explicit_gene))
        if explicit_phenotype:
            phenotypes.extend(self._resolve_phenotype_value(explicit_phenotype, phenotype_rows))
        for row in gene_rows:
            terms = [row["symbol"], *(row.get("aliases") or [])]
            if any(term_in_text(term, question) for term in terms):
                genes.append(row["symbol"])
        for row in phenotype_rows:
            terms = [row["code"], row["label"], *(row.get("synonyms") or [])]
            if any(term_in_text(term, question) for term in terms):
                phenotypes.append(row["code"])
        return ResolvedEntities(list(dict.fromkeys(genes)), list(dict.fromkeys(phenotypes)))

    @staticmethod
    def _resolve_phenotype_value(value: str, rows: list[dict]) -> list[str]:
        for row in rows:
            terms = [row["code"], row["label"], *(row.get("synonyms") or [])]
            if any(value.casefold() == term.casefold() for term in terms):
                return [row["code"]]
        return [value.strip()]


class HybridRetriever:
    def __init__(
        self,
        database,
        embedder,
        *,
        candidates: int = 25,
        rerank_candidates: int = 20,
        evidence_limit: int = 8,
        rrf_constant: int = 60,
    ) -> None:
        self.database = database
        self.embedder = embedder
        self.candidates = candidates
        self.rerank_candidates = rerank_candidates
        self.evidence_limit = evidence_limit
        self.rrf_constant = rrf_constant

    def retrieve(
        self,
        question: str,
        *,
        genes: list[str] | None = None,
        phenotypes: list[str] | None = None,
    ) -> list[EvidenceRecord]:
        lexical = self.database.search_lexical(
            question, genes=genes, phenotypes=phenotypes, limit=self.candidates
        )
        query_embedding = self.embedder.embed_query(question)
        vector = self.database.search_vector(
            query_embedding, genes=genes, phenotypes=phenotypes, limit=self.candidates
        )
        fused = reciprocal_rank_fusion(lexical, vector, constant=self.rrf_constant)
        rerank_pool = fused[: self.rerank_candidates]
        scores = self.embedder.rerank(question, [item.text for item in rerank_pool])
        reranked = [
            item.model_copy(
                update={
                    "rerank_score": float(score) + (0.05 * item.journal_priority),
                }
            )
            for item, score in zip(rerank_pool, scores, strict=True)
        ]
        reranked.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
        return reranked[: self.evidence_limit]


def reciprocal_rank_fusion(
    lexical: list[EvidenceRecord],
    vector: list[EvidenceRecord],
    *,
    constant: int = 60,
) -> list[EvidenceRecord]:
    records: dict[int, EvidenceRecord] = {}
    scores: dict[int, float] = {}
    for rank, item in enumerate(lexical, start=1):
        records[item.chunk_id] = item.model_copy(update={"lexical_rank": rank})
        scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (constant + rank)
    for rank, item in enumerate(vector, start=1):
        if item.chunk_id in records:
            records[item.chunk_id] = records[item.chunk_id].model_copy(update={"vector_rank": rank})
        else:
            records[item.chunk_id] = item.model_copy(update={"vector_rank": rank})
        scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (constant + rank)
    fused = [
        record.model_copy(
            update={
                "fused_score": scores[chunk_id] + (0.005 * record.journal_priority),
            }
        )
        for chunk_id, record in records.items()
    ]
    return sorted(fused, key=lambda item: item.fused_score, reverse=True)
