import json
from datetime import UTC, datetime

import httpx

from huge_rag.generation import (
    AnthropicMessagesClient,
    OpenAICompatibleClient,
    citations_for_ids,
    linkify_inline_citations,
)
from huge_rag.models import EvidenceRecord, ScoreRecord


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
