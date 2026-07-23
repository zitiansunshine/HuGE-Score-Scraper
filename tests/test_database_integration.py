import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from huge_rag.database import Database
from huge_rag.documents import content_hash
from huge_rag.models import DocumentRecord, ScrapeResult, ScrapeStatus

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DATABASE_URL, reason="TEST_DATABASE_URL is not configured")


def test_postgres_migration_score_query_and_document_scope():
    database = Database(TEST_DATABASE_URL)
    database.open()
    try:
        database.migrate(Path(__file__).resolve().parents[1] / "migrations")
        suffix = uuid4().hex[:10].upper()
        gene_a = f"TESTA{suffix}"
        gene_b = f"TESTB{suffix}"
        phenotype = f"PHENO{suffix}"
        database.insert_score_observation(
            ScrapeResult(
                gene_symbol=gene_a,
                phenotype_code=phenotype,
                score=12.5,
                source_url="https://hugeamp.org/test",
                accessed_at=datetime.now(UTC),
                scraper_version="integration-test",
                raw_text="12.5",
                status=ScrapeStatus.SUCCESS,
            )
        )
        scores = database.query_scores(genes=[gene_a], phenotypes=[phenotype])
        assert scores[0].score == 12.5

        abstract = "A unique metabolic association appears in this abstract."
        source_id = f"pubmed:test:{suffix}"
        for gene in (gene_a, gene_b):
            document_id, _ = database.upsert_document(
                DocumentRecord(
                    source_id=source_id,
                    source_type="pubmed",
                    title="Integration evidence",
                    content=abstract,
                    source_url=f"https://doi.org/10.1000/{suffix.lower()}",
                    gene_symbol=gene,
                    phenotype_code=phenotype,
                    evidence_type="publication_paper",
                    doi=f"10.1000/{suffix.lower()}",
                    journal="Genome Medicine",
                    publication_types=["Journal Article"],
                    paper_url=f"https://doi.org/10.1000/{suffix.lower()}",
                    pubmed_url="https://pubmed.ncbi.nlm.nih.gov/test/",
                    journal_priority=2,
                    citation_eligible=True,
                    accessed_at=datetime.now(UTC),
                    content_hash=content_hash(abstract),
                )
            )
        database.replace_chunks(
            document_id,
            [(0, abstract, content_hash(abstract), None)],
        )
        matches = database.search_lexical(
            "unique metabolic association",
            genes=[gene_a],
            phenotypes=[phenotype],
            limit=5,
        )
        assert matches[0].source_id == source_id
        matches_second_scope = database.search_lexical(
            "unique metabolic association",
            genes=[gene_b],
            phenotypes=[phenotype],
            limit=5,
        )
        assert matches_second_scope[0].source_id == source_id
    finally:
        database.close()
