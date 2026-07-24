import json
from datetime import UTC, datetime

import httpx

from huge_rag.generation import (
    AnthropicMessagesClient,
    OpenAICompatibleClient,
    build_context,
    citations_for_ids,
    eligible_paper_evidence,
    linkify_inline_citations,
)
from huge_rag.models import (
    EvidenceRecord,
    PPIAnalysisResult,
    PPIEnrichmentResult,
    ScoreRecord,
)


def test_citation_validation_rejects_unknown_ids():
    now = datetime.now(UTC)
    scores = [
        ScoreRecord(
            gene_symbol="SLC30A8",
            phenotype_code="T2D",
            score=42.7,
            source_url="https://hugeamp.org/example",
            accessed_at=now,
        )
    ]
    evidence = [
        EvidenceRecord(
            chunk_id=1,
            document_id=1,
            source_id="pubmed:1",
            source_type="pubmed",
            title="Evidence",
            text="Text",
            source_url="https://pubmed.ncbi.nlm.nih.gov/1/",
            pmid="1",
            doi="10.1000/test",
            journal="Nature Genetics",
            paper_url="https://doi.org/10.1000/test",
            pubmed_url="https://pubmed.ncbi.nlm.nih.gov/1/",
            citation_eligible=True,
            accessed_at=now,
        )
    ]
    citations, invalid = citations_for_ids(["S1", "E1", "E99"], scores, evidence)
    assert [citation.citation_id for citation in citations] == ["S1", "E1"]
    assert invalid == ["E99"]


def test_inline_paper_links_and_preprint_labels_are_enforced():
    now = datetime.now(UTC)
    evidence = [
        EvidenceRecord(
            chunk_id=1,
            document_id=1,
            source_id="pubmed:1",
            source_type="pubmed",
            title="Preprint evidence",
            text="Text",
            source_url="https://doi.org/10.1101/example",
            doi="10.1101/example",
            paper_url="https://doi.org/10.1101/example",
            pubmed_url="https://pubmed.ncbi.nlm.nih.gov/1/",
            is_preprint=True,
            citation_eligible=True,
            accessed_at=now,
        )
    ]
    citations, invalid = citations_for_ids(["E1"], [], evidence)
    linked = linkify_inline_citations("This is a result [E1].", citations)
    assert invalid == []
    assert "[E1; preprint result](https://doi.org/10.1101/example)" in linked


def test_openai_compatible_generation_is_structured_and_tracks_usage():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        request_payload = json.loads(request.content)
        assert "temperature" not in request_payload
        system_prompt = request_payload["messages"][0]["content"]
        assert "ASD-STE100 Simplified Technical English" in system_prompt
        assert "25 words or fewer" in system_prompt
        assert "Do not cite papers from MDPI or Frontiers journals" in system_prompt
        assert "preprint result" in system_prompt
        assert 'say: "No HuGE score is available."' in system_prompt
        assert "Compelling for score >=350" in system_prompt
        assert "No Evidence for <=1" in system_prompt
        assert (
            '"<GENE> was not evaluable in the background-filtered test."'
            in system_prompt
        )
        assert "silently check the complete answer" in system_prompt
        assert "Remove repetitive references" in system_prompt
        assert "duplicate PMIDs, DOIs, or paper URLs" in system_prompt
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"answer":"The score is 42.7 [S1].",'
                                '"citation_ids":["S1"],"warnings":[]}'
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    client = OpenAICompatibleClient(
        base_url="https://model.example/v1",
        api_key="test",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    score = ScoreRecord(
        gene_symbol="SLC30A8",
        phenotype_code="T2D",
        score=42.7,
        source_url="https://hugeamp.org/example",
        accessed_at=datetime.now(UTC),
    )
    generated = client.generate(question="What is the score?", scores=[score], evidence=[])
    client.close()
    assert generated.citation_ids == ["S1"]
    assert generated.usage["total_tokens"] == 120


def test_anthropic_messages_generation_uses_native_request_format():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messages"
        assert request.headers["x-api-key"] == "anthropic-test-key"
        assert request.headers["anthropic-version"] == "2023-06-01"
        request_payload = json.loads(request.content)
        assert request_payload["model"] == "test-claude-model"
        assert request_payload["max_tokens"] == 2048
        assert "temperature" not in request_payload
        assert "ASD-STE100 Simplified Technical English" in request_payload["system"]
        assert request_payload["messages"][0]["role"] == "user"
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "text",
                        "text": (
                            '{"answer":"The score is 42.7 [S1].",'
                            '"citation_ids":["S1"],"warnings":[]}'
                        ),
                    }
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 80, "output_tokens": 20},
            },
        )

    client = AnthropicMessagesClient(
        base_url="https://api.anthropic.com/v1",
        api_key="anthropic-test-key",
        model="test-claude-model",
        max_tokens=2048,
        transport=httpx.MockTransport(handler),
    )
    score = ScoreRecord(
        gene_symbol="SLC30A8",
        phenotype_code="T2D",
        score=42.7,
        source_url="https://hugeamp.org/example",
        accessed_at=datetime.now(UTC),
    )
    generated = client.generate(question="What is the score?", scores=[score], evidence=[])
    client.close()

    assert generated.citation_ids == ["S1"]
    assert generated.usage == {
        "input_tokens": 80,
        "output_tokens": 20,
        "total_tokens": 100,
    }


def test_anthropic_default_allows_long_cited_analysis():
    client = AnthropicMessagesClient(
        base_url="https://api.anthropic.com/v1",
        api_key="anthropic-test-key",
        model="claude-sonnet-5",
        transport=httpx.MockTransport(lambda _request: httpx.Response(500)),
    )
    try:
        assert client.max_tokens == 16_384
    finally:
        client.close()


def test_context_marks_background_missing_gene_as_not_evaluable():
    ppi_analysis = PPIAnalysisResult(
        enrichment=PPIEnrichmentResult(
            tissue="adipose",
            network_path="/data/network.csv",
            network_sha256="a" * 64,
            confidence_threshold=0.17,
            background_genes_path="/data/background.txt",
            input_gene_count=1,
            mapped_gene_count=0,
            background_gene_count=10,
            M=2,
            K=1,
            n=0,
            k=0,
            p_value=1.0,
            fold_enrichment=float("nan"),
        ),
        background_unevaluable_genes=["SLC30A8"],
    )

    context = build_context([], [], ppi_analysis)

    assert "BACKGROUND-UNEVALUABLE GENES:\nSLC30A8" in context


def test_duplicate_papers_are_removed_before_prompt_and_citation_mapping():
    now = datetime.now(UTC)
    shared = {
        "source_type": "pubmed",
        "title": "One paper",
        "text": "Evidence text",
        "source_url": "https://pubmed.ncbi.nlm.nih.gov/123/",
        "pmid": "123",
        "doi": "10.1000/shared",
        "paper_url": "https://doi.org/10.1000/shared",
        "pubmed_url": "https://pubmed.ncbi.nlm.nih.gov/123/",
        "citation_eligible": True,
        "accessed_at": now,
    }
    evidence = [
        EvidenceRecord(
            chunk_id=1,
            document_id=1,
            source_id="pubmed:123:T2D",
            **shared,
        ),
        EvidenceRecord(
            chunk_id=2,
            document_id=2,
            source_id="pubmed:123:PPI",
            evidence_type="ppi_literature",
            **shared,
        ),
    ]

    papers = eligible_paper_evidence(evidence)
    citations, invalid = citations_for_ids(["E1", "E2"], [], evidence)

    assert len(papers) == 1
    assert [citation.citation_id for citation in citations] == ["E1"]
    assert invalid == ["E2"]
    assert build_context([], evidence).count("[E1]") == 1
