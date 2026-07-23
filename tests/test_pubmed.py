from datetime import UTC, datetime
from pathlib import Path

from huge_rag.pubmed import build_pubmed_query, parse_pubmed_xml

FIXTURE = Path(__file__).parent / "fixtures" / "pubmed.xml"


def test_pubmed_query_includes_aliases_and_synonyms():
    query = build_pubmed_query(
        "SLC30A8",
        "type 2 diabetes",
        gene_aliases=["ZnT8"],
        phenotype_synonyms=["T2D"],
    )
    assert '"SLC30A8"[Title/Abstract]' in query
    assert '"ZnT8"[Title/Abstract]' in query
    assert '"T2D"[Title/Abstract]' in query


def test_parse_pubmed_fixture_preserves_provenance():
    accessed = datetime(2026, 7, 22, tzinfo=UTC)
    documents = parse_pubmed_xml(
        FIXTURE.read_text(),
        gene="SLC30A8",
        phenotype_code="T2D",
        search_query="test query",
        accessed_at=accessed,
    )
    assert len(documents) == 1
    document = documents[0]
    assert document.source_id == "pubmed:12345678"
    assert document.pmid == "12345678"
    assert document.publication_date.isoformat() == "2024-11-02"
    assert "BACKGROUND" in document.content
    assert document.accessed_at == accessed
    assert document.doi == "10.1000/genetics.2024.1"
    assert document.pmcid == "PMC1234567"
    assert document.paper_url.endswith("/PMC1234567/")
    assert document.pubmed_url == "https://pubmed.ncbi.nlm.nih.gov/12345678/"
    assert document.citation_eligible is True
    assert document.evidence_type == "publication_paper"
