from datetime import UTC, datetime

from fastapi.testclient import TestClient

from huge_rag.api import create_app
from huge_rag.models import AskResponse, QueryType


class FakeAnswerService:
    def answer(self, request):
        return AskResponse(
            answer="No matching evidence was retrieved.",
            query_type=QueryType.EVIDENCE,
            warnings=["No matching evidence passage was retrieved."],
            request_id="test-request",
            data_access_date=datetime(2026, 7, 22, tzinfo=UTC),
        )


def test_ask_endpoint_contract_without_live_services():
    with TestClient(create_app(answer_service_override=FakeAnswerService())) as client:
        response = client.post("/api/v1/ask", json={"question": "Why is TEST associated?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["request_id"] == "test-request"
    assert payload["warnings"]


def test_run_endpoint_requires_only_gene_and_trait():
    captured = {}

    def fake_pipeline(**kwargs):
        captured.update(kwargs)
        return AskResponse(
            answer="The complete analysis is ready.",
            query_type=QueryType.COMBINED,
            request_id="pipeline-test",
        )

    app = create_app(
        answer_service_override=FakeAnswerService(),
        pipeline_runner_override=fake_pipeline,
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/run", json={"gene": "SLC30A8", "trait": "T2D"})

    assert response.status_code == 200
    assert response.json()["request_id"] == "pipeline-test"
    assert captured["gene"] == "SLC30A8"
    assert captured["trait"] == "T2D"


def test_run_endpoint_accepts_humanbase_runtime_inputs():
    captured = {}

    def fake_pipeline(**kwargs):
        captured.update(kwargs)
        return AskResponse(
            answer="The complete analysis is ready.",
            query_type=QueryType.COMBINED,
            request_id="ppi-pipeline-test",
        )

    app = create_app(
        answer_service_override=FakeAnswerService(),
        pipeline_runner_override=fake_pipeline,
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/run",
            json={
                "gene": "PPARG,ADIPOQ",
                "trait": "BMI",
                "ppi_network_path": "data/networks/adipose.csv",
                "ppi_tissue": "adipose",
                "ppi_confidence_threshold": 0.25,
                "ppi_background_genes_path": "data/networks/background.txt",
                "ppi_max_edges": 12,
            },
        )

    assert response.status_code == 200
    assert str(captured["ppi_network_path"]) == "data/networks/adipose.csv"
    assert captured["ppi_tissue"] == "adipose"
    assert captured["ppi_confidence_threshold"] == 0.25
    assert str(captured["ppi_background_genes_path"]) == (
        "data/networks/background.txt"
    )
    assert captured["ppi_max_edges"] == 12


def test_run_endpoint_requires_notebook_background_for_humanbase():
    app = create_app(answer_service_override=FakeAnswerService())
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/run",
            json={
                "gene": "PPARG,ADIPOQ",
                "trait": "BMI",
                "ppi_network_path": "data/networks/adipose.csv",
                "ppi_tissue": "adipose",
            },
        )

    assert response.status_code == 422
    assert "ppi_background_genes_path is required" in response.text
