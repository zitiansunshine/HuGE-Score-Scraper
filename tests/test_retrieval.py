from datetime import UTC, datetime

from huge_rag.models import EvidenceRecord, QueryType
from huge_rag.retrieval import classify_query, parse_numeric_filters, reciprocal_rank_fusion


def evidence(chunk_id: int) -> EvidenceRecord:
    return EvidenceRecord(
        chunk_id=chunk_id,
        document_id=chunk_id,
        source_id=f"source:{chunk_id}",
        source_type="pubmed",
        title=f"Document {chunk_id}",
        text="Evidence",
        source_url="https://example.org",
        accessed_at=datetime.now(UTC),
    )


def test_query_classification_and_numeric_filters():
    assert classify_query("What is the HuGE score for SLC30A8?") == QueryType.SCORE
    assert classify_query("Why is SLC30A8 associated with T2D?") == QueryType.EVIDENCE
    assert classify_query("Top 3 scores and what evidence supports them?") == QueryType.COMBINED
    assert parse_numeric_filters("top 3 scores above 20 and below 50") == (20.0, 50.0, 3)


def test_rrf_rewards_items_returned_by_both_retrievers():
    fused = reciprocal_rank_fusion([evidence(1), evidence(2)], [evidence(2), evidence(3)])
    assert fused[0].chunk_id == 2
    assert fused[0].lexical_rank == 2
    assert fused[0].vector_rank == 1

