from datetime import UTC, datetime

from typer.testing import CliRunner

from huge_rag import cli
from huge_rag.models import (
    AskResponse,
    Citation,
    QueryType,
    ScoreRecord,
    ScrapeResult,
    ScrapeStatus,
)


def test_run_command_requires_only_gene_and_trait(monkeypatch):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        now = datetime.now(UTC)
        return AskResponse(
            answer="The score is 42.7 [S1].",
            query_type=QueryType.COMBINED,
            resolved_genes=["SLC30A8"],
            resolved_phenotypes=["T2D"],
            scores=[
                ScoreRecord(
                    gene_symbol="SLC30A8",
                    phenotype_code="T2D",
                    score=42.7,
                    source_url="https://hugeamp.org/example",
                    accessed_at=now,
                )
            ],
            citations=[
                Citation(
                    citation_id="S1",
                    source_url="https://hugeamp.org/example",
                    title="HuGE score",
                    source_type="cmdkp_score",
                    accessed_at=now,
                )
            ],
            request_id="test-request",
        )

    monkeypatch.setattr(cli, "_run_end_to_end", fake_run)
    result = CliRunner().invoke(cli.app, ["run", "SLC30A8", "T2D"])

    assert result.exit_code == 0
    assert captured["gene"] == "SLC30A8"
    assert captured["trait"] == "T2D"
    assert captured["trait_name"] is None
    assert captured["include_cmdkp"] is True
    assert captured["score_input_dir"] is None
    assert "ANSWER" in result.stdout
    assert "42.7" in result.stdout


def test_score_only_parameter_does_not_run_rag(monkeypatch):
    captured = {}

    def fake_score_only(**kwargs):
        captured.update(kwargs)
        return [
            ScrapeResult(
                gene_symbol="SLC30A8",
                phenotype_code="T2D",
                score=42.7,
                source_url="https://hugeamp.org/example",
                status=ScrapeStatus.SUCCESS,
            )
        ]

    def fail_full_pipeline(**_kwargs):
        raise AssertionError("The full RAG pipeline must not run in score-only mode")

    monkeypatch.setattr(cli, "_run_score_only", fake_score_only)
    monkeypatch.setattr(cli, "_run_end_to_end", fail_full_pipeline)
    result = CliRunner().invoke(
        cli.app,
        ["run", "SLC30A8", "T2D", "--score-only"],
    )

    assert result.exit_code == 0
    assert captured["gene"] == "SLC30A8"
    assert captured["trait"] == "T2D"
    assert "HUGE SCORE" in result.stdout
    assert "Score: 42.7" in result.stdout
    assert "PAPER SOURCES" not in result.stdout


def test_multiple_inputs_expand_to_all_gene_trait_combinations():
    genes, traits, pairs = cli._expand_pairs(
        "SLC30A8, PPARG, SLC30A8",
        "T2D, BMI",
    )

    assert genes == ["SLC30A8", "PPARG"]
    assert traits == ["T2D", "BMI"]
    assert pairs == [
        ("SLC30A8", "T2D"),
        ("SLC30A8", "BMI"),
        ("PPARG", "T2D"),
        ("PPARG", "BMI"),
    ]


def test_writes_one_legacy_score_file_for_each_pair(tmp_path):
    results = [
        ScrapeResult(
            gene_symbol="SLC30A8",
            phenotype_code="T2D",
            score=42.7,
            source_url="https://hugeamp.org/example",
            status=ScrapeStatus.SUCCESS,
        ),
        ScrapeResult(
            gene_symbol="PPARG",
            phenotype_code="BMI",
            score=None,
            source_url="https://hugeamp.org/example",
            status=ScrapeStatus.EXTRACTION_ERROR,
            error="Expected timed out than 30,000 ms",
        ),
    ]

    paths = cli._write_legacy_score_files(results, tmp_path)

    assert paths == [
        tmp_path / "SLC30A8_T2D_gene.txt",
        tmp_path / "PPARG_BMI_gene.txt",
    ]
    assert paths[0].read_text() == "SLC30A8\tT2D\t42.7\n"
    assert paths[1].read_text() == (
        "PPARG\tBMI\tERROR: Expected timed out than 30,000 ms\n"
    )


def test_reads_existing_score_directory_for_all_requested_pairs(tmp_path):
    (tmp_path / "SLC30A8_T2D_gene.txt").write_text(
        "SLC30A8\tT2D\t125280.0\n",
        encoding="utf-8",
    )
    (tmp_path / "PPARG_T2D_gene.txt").write_text(
        "PPARG\tT2D\tERROR: Expected timed out than 30,000 ms\n",
        encoding="utf-8",
    )

    results = cli._read_score_directory(
        tmp_path,
        [("SLC30A8", "T2D"), ("PPARG", "T2D"), ("TCF7L2", "T2D")],
    )

    assert results[0].score == 125280.0
    assert results[0].status == ScrapeStatus.SUCCESS
    assert results[1].score is None
    assert results[1].status == ScrapeStatus.EXTRACTION_ERROR
    assert results[2].score is None
    assert results[2].status == ScrapeStatus.NOT_FOUND
    assert "Score file not found" in results[2].error
