from datetime import UTC, datetime

import pytest

from huge_rag import cli
from huge_rag.generation import build_context
from huge_rag.models import ScoreRecord, ScrapeResult, ScrapeStatus, classify_huge_score


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (350, "Compelling"),
        (349.999, "Extreme"),
        (100, "Extreme"),
        (99.999, "Very Strong"),
        (30, "Very Strong"),
        (29.999, "Strong"),
        (10, "Strong"),
        (9.999, "Moderate"),
        (3, "Moderate"),
        (2.999, "Anecdotal"),
        (1.0001, "Anecdotal"),
        (1, "No Evidence"),
        (0, "No Evidence"),
    ],
)
def test_huge_score_strength_boundaries(score, expected):
    assert classify_huge_score(score) == expected
    record = ScoreRecord(
        gene_symbol="TEST",
        phenotype_code="TRAIT",
        score=score,
        source_url="https://hugeamp.org/example",
        accessed_at=datetime.now(UTC),
    )
    assert record.strength == expected


def test_timeout_is_passed_to_generation_as_unavailable_and_unclassified():
    result = ScrapeResult(
        gene_symbol="TEST",
        phenotype_code="TRAIT",
        score=None,
        source_url="https://hugeamp.org/example",
        status=ScrapeStatus.EXTRACTION_ERROR,
        error="Expected timed out than 30,000 milliseconds",
    )
    record = cli._score_records([result])[0]
    context = build_context([record], [])

    assert record.score is None
    assert record.strength is None
    assert "score=NOT AVAILABLE" in context
    assert "strength=NOT CLASSIFIED" in context
    assert "Expected timed out than 30,000 milliseconds" in context
