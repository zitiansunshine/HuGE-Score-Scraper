from datetime import UTC, datetime
from types import SimpleNamespace

from huge_rag.generation import GeneratedAnswer
from huge_rag.models import AskRequest, EvidenceRecord, ScoreRecord
from huge_rag.retrieval import ResolvedEntities
from huge_rag.service import AnswerService


class FakeDatabase:
    def __init__(self):
        self.query_arguments = None

    def query_scores(self, **kwargs):
        self.query_arguments = kwargs
        return [
            ScoreRecord(
                gene_symbol="SLC30A8",
                phenotype_code="T2D",
                score=42.7,
                source_url="https://hugeamp.org/example",
                accessed_at=datetime(2026, 7, 22, tzinfo=UTC),
            )
        ]

    def newest_access_time(self):
        return datetime.now(UTC)


class FakeResolver:
    def resolve(self, *_args, **_kwargs):
        return ResolvedEntities(genes=["SLC30A8"], phenotypes=["T2D"])


class FakeRetriever:
    def __init__(self):
        self.called = False

    def retrieve(self, *_args, **_kwargs):
        self.called = True
        return []


class FakeGenerator:
    def generate(self, *, scores, **_kwargs):
        assert scores[0].score == 42.7
        return GeneratedAnswer(
            answer="The HuGE score is 42.7 [S1].",
            citation_ids=["S1"],
            warnings=[],
            usage={"total_tokens": 10},
        )


class PaperRetriever:
    def retrieve(self, *_args, **_kwargs):
        return [
            EvidenceRecord(
                chunk_id=1,
                document_id=1,
                source_id="pubmed:1",
                source_type="pubmed",
                title="Paper evidence",
                text="A paper reports an association.",
                source_url="https://doi.org/10.1000/test",
                pmid="1",
                doi="10.1000/test",
                journal="Nature Genetics",
                paper_url="https://doi.org/10.1000/test",
                pubmed_url="https://pubmed.ncbi.nlm.nih.gov/1/",
                journal_priority=2,
                citation_eligible=True,
                accessed_at=datetime.now(UTC),
            )
        ]


class MissingInlinePaperGenerator:
    def generate(self, **_kwargs):
        return GeneratedAnswer(
            answer="A paper reports an association.",
            citation_ids=["E1"],
            warnings=[],
            usage={},
        )


def settings():
    return SimpleNamespace(
        stale_after_days=30,
        llm_model="test",
        query_encoder="query",
        article_encoder="article",
        cross_encoder="cross",
        retrieval_candidates=25,
        rerank_candidates=20,
        evidence_limit=8,
    )


def test_score_question_uses_deterministic_database_path():
    database = FakeDatabase()
    retriever = FakeRetriever()
    service = AnswerService(
        database,
        FakeResolver(),
        retriever,
        FakeGenerator(),
        settings(),
    )
    response = service.answer(AskRequest(question="What is the HuGE score for SLC30A8 in T2D?"))
    assert response.scores[0].score == 42.7
    assert response.citations[0].citation_id == "S1"
    assert database.query_arguments["genes"] == ["SLC30A8"]
    assert retriever.called is True
    assert "No eligible paper evidence was retrieved." in response.warnings
    assert response.reproducibility["llm_usage"]["total_tokens"] == 10


def test_answer_is_withheld_when_paper_is_not_cited_inline():
    service = AnswerService(
        FakeDatabase(),
        FakeResolver(),
        PaperRetriever(),
        MissingInlinePaperGenerator(),
        settings(),
    )
    response = service.answer(AskRequest(question="Explain the evidence for SLC30A8 in T2D."))
    assert "withheld" in response.answer
    assert "valid inline paper citation" in response.warnings[0]
