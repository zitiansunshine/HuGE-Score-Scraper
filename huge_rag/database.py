from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from huge_rag.models import DocumentRecord, EvidenceRecord, ScoreRecord, ScrapeResult


class Database:
    def __init__(self, database_url: str, *, min_size: int = 1, max_size: int = 5) -> None:
        self.database_url = database_url
        self.pool = ConnectionPool(
            conninfo=database_url,
            min_size=min_size,
            max_size=max_size,
            open=False,
            kwargs={"row_factory": dict_row},
        )

    def open(self) -> None:
        self.pool.open(wait=True)

    def close(self) -> None:
        self.pool.close()

    def ping(self) -> bool:
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT 1 AS ok")
            return cursor.fetchone()["ok"] == 1

    def migrate(self, migrations_dir: Path) -> list[str]:
        applied: list[str] = []
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migration (
                    version TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            cursor.execute("SELECT version FROM schema_migration")
            existing = {row["version"] for row in cursor.fetchall()}
            for path in sorted(migrations_dir.glob("*.sql")):
                if path.name in existing:
                    continue
                cursor.execute(path.read_text(encoding="utf-8"))
                cursor.execute("INSERT INTO schema_migration (version) VALUES (%s)", (path.name,))
                applied.append(path.name)
        return applied

    def upsert_gene(
        self,
        symbol: str,
        aliases: list[str] | None = None,
        stable_id: str | None = None,
    ) -> None:
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO gene (symbol, stable_id, aliases)
                VALUES (%s, %s, %s)
                ON CONFLICT (symbol) DO UPDATE SET
                    stable_id = COALESCE(EXCLUDED.stable_id, gene.stable_id),
                    aliases = CASE WHEN cardinality(EXCLUDED.aliases) > 0
                                   THEN EXCLUDED.aliases ELSE gene.aliases END,
                    updated_at = now()
                """,
                (symbol, stable_id, aliases or []),
            )

    def upsert_phenotype(self, code: str, label: str, synonyms: list[str] | None = None) -> None:
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO phenotype (code, label, synonyms)
                VALUES (%s, %s, %s)
                ON CONFLICT (code) DO UPDATE SET
                    label = EXCLUDED.label,
                    synonyms = CASE WHEN cardinality(EXCLUDED.synonyms) > 0
                                    THEN EXCLUDED.synonyms ELSE phenotype.synonyms END,
                    updated_at = now()
                """,
                (code, label, synonyms or []),
            )

    def insert_score_observation(self, result: ScrapeResult) -> int:
        self.upsert_gene(result.gene_symbol)
        self.upsert_phenotype(result.phenotype_code, result.phenotype_code)
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO score_observation (
                    gene_symbol, phenotype_code, score, source_url, accessed_at,
                    scraper_version, raw_text, status, error, attempts
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    result.gene_symbol,
                    result.phenotype_code,
                    result.score,
                    result.source_url,
                    result.accessed_at,
                    result.scraper_version,
                    result.raw_text,
                    result.status.value,
                    result.error,
                    result.attempts,
                ),
            )
            return int(cursor.fetchone()["id"])

    def query_scores(
        self,
        *,
        genes: list[str] | None = None,
        phenotypes: list[str] | None = None,
        minimum: float | None = None,
        maximum: float | None = None,
        limit: int = 100,
    ) -> list[ScoreRecord]:
        clauses = ["status = 'success'", "score IS NOT NULL"]
        params: list[Any] = []
        outer_clauses: list[str] = []
        outer_params: list[Any] = []
        if genes:
            clauses.append("gene_symbol = ANY(%s)")
            params.append(genes)
        if phenotypes:
            clauses.append("phenotype_code = ANY(%s)")
            params.append(phenotypes)
        if minimum is not None:
            outer_clauses.append("score >= %s")
            outer_params.append(minimum)
        if maximum is not None:
            outer_clauses.append("score <= %s")
            outer_params.append(maximum)
        outer_where = "WHERE " + " AND ".join(outer_clauses) if outer_clauses else ""
        params.extend(outer_params)
        params.append(min(max(limit, 1), 1_000))
        where = " AND ".join(clauses)
        query = f"""
            SELECT id, gene_symbol, phenotype_code, score, source_url, accessed_at,
                   scraper_version, raw_text, status, error
            FROM (
                SELECT DISTINCT ON (gene_symbol, phenotype_code)
                       id, gene_symbol, phenotype_code, score, source_url, accessed_at,
                       scraper_version, raw_text, status, error
                FROM score_observation
                WHERE {where}
                ORDER BY gene_symbol, phenotype_code, accessed_at DESC
            ) latest
            {outer_where}
            ORDER BY score DESC, gene_symbol
            LIMIT %s
        """
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(query, params)
            return [ScoreRecord.model_validate(row) for row in cursor.fetchall()]

    def list_entities(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT symbol, aliases FROM gene ORDER BY symbol")
            genes = cursor.fetchall()
            cursor.execute("SELECT code, label, synonyms FROM phenotype ORDER BY code")
            phenotypes = cursor.fetchall()
        return genes, phenotypes

    def upsert_document(self, document: DocumentRecord) -> tuple[int, bool]:
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT id, content_hash FROM document WHERE source_id = %s",
                (document.source_id,),
            )
            existing = cursor.fetchone()
            if existing and existing["content_hash"] == document.content_hash:
                cursor.execute(
                    """
                    UPDATE document SET
                        source_type = %s,
                        source_url = %s,
                        evidence_type = %s,
                        accessed_at = %s,
                        search_query = %s,
                        metadata = %s::jsonb,
                        doi = %s,
                        pmcid = %s,
                        journal = %s,
                        publisher = %s,
                        publication_types = %s,
                        paper_url = %s,
                        pubmed_url = %s,
                        is_preprint = %s,
                        journal_priority = %s,
                        citation_eligible = %s,
                        exclusion_reason = %s,
                        updated_at = now()
                    WHERE id = %s
                    """,
                    (
                        document.source_type,
                        document.source_url,
                        document.evidence_type,
                        document.accessed_at,
                        document.search_query,
                        json.dumps(document.metadata),
                        document.doi,
                        document.pmcid,
                        document.journal,
                        document.publisher,
                        document.publication_types,
                        document.paper_url,
                        document.pubmed_url,
                        document.is_preprint,
                        document.journal_priority,
                        document.citation_eligible,
                        document.exclusion_reason,
                        int(existing["id"]),
                    ),
                )
                self._upsert_document_scope(cursor, int(existing["id"]), document)
                return int(existing["id"]), False
            cursor.execute(
                """
                INSERT INTO document (
                    source_id, source_type, title, content, source_url, gene_symbol,
                    phenotype_code, evidence_type, pmid, publication_date, accessed_at,
                    search_query, metadata, content_hash, doi, pmcid, journal, publisher,
                    publication_types, paper_url, pubmed_url, is_preprint, journal_priority,
                    citation_eligible, exclusion_reason
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (source_id) DO UPDATE SET
                    source_type = EXCLUDED.source_type,
                    title = EXCLUDED.title,
                    content = EXCLUDED.content,
                    source_url = EXCLUDED.source_url,
                    gene_symbol = EXCLUDED.gene_symbol,
                    phenotype_code = EXCLUDED.phenotype_code,
                    evidence_type = EXCLUDED.evidence_type,
                    pmid = EXCLUDED.pmid,
                    publication_date = EXCLUDED.publication_date,
                    accessed_at = EXCLUDED.accessed_at,
                    search_query = EXCLUDED.search_query,
                    metadata = EXCLUDED.metadata,
                    content_hash = EXCLUDED.content_hash,
                    doi = EXCLUDED.doi,
                    pmcid = EXCLUDED.pmcid,
                    journal = EXCLUDED.journal,
                    publisher = EXCLUDED.publisher,
                    publication_types = EXCLUDED.publication_types,
                    paper_url = EXCLUDED.paper_url,
                    pubmed_url = EXCLUDED.pubmed_url,
                    is_preprint = EXCLUDED.is_preprint,
                    journal_priority = EXCLUDED.journal_priority,
                    citation_eligible = EXCLUDED.citation_eligible,
                    exclusion_reason = EXCLUDED.exclusion_reason,
                    updated_at = now()
                RETURNING id
                """,
                (
                    document.source_id,
                    document.source_type,
                    document.title,
                    document.content,
                    document.source_url,
                    document.gene_symbol,
                    document.phenotype_code,
                    document.evidence_type,
                    document.pmid,
                    document.publication_date,
                    document.accessed_at,
                    document.search_query,
                    json.dumps(document.metadata),
                    document.content_hash,
                    document.doi,
                    document.pmcid,
                    document.journal,
                    document.publisher,
                    document.publication_types,
                    document.paper_url,
                    document.pubmed_url,
                    document.is_preprint,
                    document.journal_priority,
                    document.citation_eligible,
                    document.exclusion_reason,
                ),
            )
            document_id = int(cursor.fetchone()["id"])
            if existing:
                cursor.execute("DELETE FROM document_chunk WHERE document_id = %s", (document_id,))
            self._upsert_document_scope(cursor, document_id, document)
            return document_id, True

    @staticmethod
    def _upsert_document_scope(cursor, document_id: int, document: DocumentRecord) -> None:
        if document.gene_symbol is None or document.phenotype_code is None:
            return
        cursor.execute(
            """
            INSERT INTO document_scope (
                document_id, gene_symbol, phenotype_code, search_query
            ) VALUES (%s, %s, %s, %s)
            ON CONFLICT (document_id, gene_symbol, phenotype_code) DO UPDATE SET
                search_query = EXCLUDED.search_query
            """,
            (
                document_id,
                document.gene_symbol,
                document.phenotype_code,
                document.search_query,
            ),
        )

    def replace_chunks(
        self,
        document_id: int,
        chunks: Iterable[tuple[int, str, str, list[float] | None]],
    ) -> int:
        rows = list(chunks)
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute("DELETE FROM document_chunk WHERE document_id = %s", (document_id,))
            for index, text, content_hash, embedding in rows:
                vector = _vector_literal(embedding) if embedding is not None else None
                cursor.execute(
                    """
                    INSERT INTO document_chunk (
                        document_id, chunk_index, text, content_hash, embedding
                    ) VALUES (%s, %s, %s, %s, %s::vector)
                    """,
                    (document_id, index, text, content_hash, vector),
                )
        return len(rows)

    def documents_needing_index(self, limit: int = 500) -> list[dict[str, Any]]:
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT d.* FROM document d
                WHERE (d.citation_eligible = TRUE OR d.source_type = 'cmdkp')
                  AND NOT EXISTS (
                    SELECT 1 FROM document_chunk c WHERE c.document_id = d.id
                )
                ORDER BY d.updated_at
                LIMIT %s
                """,
                (limit,),
            )
            return cursor.fetchall()

    def search_lexical(
        self,
        query: str,
        *,
        genes: list[str] | None,
        phenotypes: list[str] | None,
        limit: int,
    ) -> list[EvidenceRecord]:
        clauses, params = _entity_filters(genes, phenotypes)
        params = [query, query, *params, limit]
        where = " AND ".join(
            [
                "(d.citation_eligible = TRUE OR d.source_type = 'cmdkp')",
                "c.search_vector @@ websearch_to_tsquery('english', %s)",
                *clauses,
            ]
        )
        sql = f"""
            SELECT c.id AS chunk_id, d.id AS document_id, d.source_id, d.source_type,
                   d.title, c.text, d.source_url, d.gene_symbol, d.phenotype_code,
                   d.evidence_type, d.pmid, d.doi, d.pmcid, d.journal,
                   d.publication_types, d.paper_url, d.pubmed_url, d.is_preprint,
                   d.journal_priority, d.citation_eligible, d.accessed_at, d.metadata,
                   ts_rank_cd(c.search_vector, websearch_to_tsquery('english', %s)) AS fused_score
            FROM document_chunk c JOIN document d ON d.id = c.document_id
            WHERE {where}
            ORDER BY fused_score DESC
            LIMIT %s
        """
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(sql, params)
            return [EvidenceRecord.model_validate(row) for row in cursor.fetchall()]

    def search_vector(
        self,
        embedding: list[float],
        *,
        genes: list[str] | None,
        phenotypes: list[str] | None,
        limit: int,
    ) -> list[EvidenceRecord]:
        clauses, params = _entity_filters(genes, phenotypes)
        clauses.insert(0, "(d.citation_eligible = TRUE OR d.source_type = 'cmdkp')")
        clauses.insert(1, "c.embedding IS NOT NULL")
        vector = _vector_literal(embedding)
        params = [vector, *params, limit]
        where = " AND ".join(clauses)
        sql = f"""
            SELECT c.id AS chunk_id, d.id AS document_id, d.source_id, d.source_type,
                   d.title, c.text, d.source_url, d.gene_symbol, d.phenotype_code,
                   d.evidence_type, d.pmid, d.doi, d.pmcid, d.journal,
                   d.publication_types, d.paper_url, d.pubmed_url, d.is_preprint,
                   d.journal_priority, d.citation_eligible, d.accessed_at, d.metadata,
                   1 - (c.embedding <=> %s::vector) AS fused_score
            FROM document_chunk c JOIN document d ON d.id = c.document_id
            WHERE {where}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """
        params.insert(-1, vector)
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(sql, params)
            return [EvidenceRecord.model_validate(row) for row in cursor.fetchall()]

    def newest_access_time(self) -> datetime | None:
        with self.pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT max(accessed_at) AS newest FROM (
                    SELECT accessed_at FROM score_observation
                    UNION ALL
                    SELECT accessed_at FROM document
                ) source_times
                """
            )
            row = cursor.fetchone()
            return row["newest"] if row else None


def _entity_filters(
    genes: list[str] | None, phenotypes: list[str] | None
) -> tuple[list[str], list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if genes:
        clauses.append(
            """(
                d.gene_symbol = ANY(%s)
                OR EXISTS (
                    SELECT 1 FROM document_scope ds
                    WHERE ds.document_id = d.id AND ds.gene_symbol = ANY(%s)
                )
            )"""
        )
        params.append(genes)
        params.append(genes)
    if phenotypes:
        clauses.append(
            """(
                d.phenotype_code = ANY(%s)
                OR EXISTS (
                    SELECT 1 FROM document_scope ds
                    WHERE ds.document_id = d.id AND ds.phenotype_code = ANY(%s)
                )
            )"""
        )
        params.append(phenotypes)
        params.append(phenotypes)
    return clauses, params


def _vector_literal(values: list[float] | None) -> str | None:
    if values is None:
        return None
    return "[" + ",".join(f"{float(value):.8g}" for value in values) + "]"


def utcnow() -> datetime:
    return datetime.now(UTC)
