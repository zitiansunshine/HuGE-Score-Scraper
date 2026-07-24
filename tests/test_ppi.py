import math
from pathlib import Path

from scipy.stats import hypergeom

from huge_rag.ppi import (
    LangChainPPILiteraturePipeline,
    analyze_network,
    load_network,
)
from huge_rag.pubmed import build_ppi_pubmed_query


def _write_network(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "protein1,protein2,confidence",
                "A,B,0.9",
                "A,C,0.8",
                "B,C,0.1",
                "A,D,0.7",
                "B,D,0.2",
                "C,D,0.05",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _write_background(path: Path, genes: str = "A\nB\nC\nD\nE\n") -> None:
    path.write_text(genes, encoding="utf-8")


def test_humanbase_enrichment_matches_edge_level_hypergeometric_method(tmp_path):
    network = tmp_path / "adipose.csv"
    background = tmp_path / "background.txt"
    _write_network(network)
    _write_background(background)

    result = analyze_network(
        network_path=network,
        input_genes=["A", "B", "C", "E"],
        tissue="adipose",
        confidence_threshold=0.5,
        background_genes_path=background,
    )

    enrichment = result.enrichment
    assert enrichment.M == 6
    assert enrichment.K == 3
    assert enrichment.n == 3
    assert enrichment.k == 2
    notebook_p_value = float(hypergeom.sf(2 - 1, 6, 3, 3))
    notebook_fold = (2 / 3) / (3 / 6)
    assert enrichment.p_value == notebook_p_value
    assert enrichment.fold_enrichment == notebook_fold
    assert [
        (edge.gene_a, edge.gene_b, edge.confidence)
        for edge in result.significant_edges
    ] == [("A", "B", 0.9), ("A", "C", 0.8)]
    assert result.gene_ranking[0].gene == "A"
    assert result.gene_ranking[0].rank == 1
    assert result.gene_ranking[0].significant_edge_count == 2
    assert result.gene_ranking[-1].gene == "E"
    assert result.gene_ranking[-1].significant_edge_count == 0


def test_network_loader_accepts_notebook_first_three_column_format(tmp_path):
    network = tmp_path / "network.tsv"
    network.write_text(
        "source\ttarget\tposterior_probability\textra\n"
        "PPARG\tADIPOQ\t0.25\tignored\n",
        encoding="utf-8",
    )

    edges, network_hash = load_network(network)

    assert len(network_hash) == 64
    assert edges[0].gene_a == "PPARG"
    assert edges[0].gene_b == "ADIPOQ"
    assert edges[0].confidence == 0.25


def test_empty_protein_rows_follow_notebook_background_filter(tmp_path):
    network = tmp_path / "network.csv"
    background = tmp_path / "background.txt"
    network.write_text(
        "protein1,protein2,confidence\nA,B,0.9\n,C,0.8\n",
        encoding="utf-8",
    )
    _write_background(background, "A\nB\nC\n")

    result = analyze_network(
        network_path=network,
        input_genes=["A", "B", "C"],
        tissue="adipose",
        confidence_threshold=0.5,
        background_genes_path=background,
    )

    assert result.enrichment.M == 1
    assert result.enrichment.K == 1
    assert result.enrichment.n == 1
    assert result.enrichment.k == 1


def test_short_rows_follow_notebook_missing_value_filter(tmp_path):
    network = tmp_path / "network.csv"
    background = tmp_path / "background.txt"
    network.write_text(
        "protein1,protein2,confidence\nA,B,0.9\nC\n",
        encoding="utf-8",
    )
    _write_background(background, "A\nB\nC\n")

    result = analyze_network(
        network_path=network,
        input_genes=["A", "B", "C"],
        tissue="adipose",
        confidence_threshold=0.5,
        background_genes_path=background,
    )

    assert result.enrichment.M == 1
    assert result.enrichment.K == 1


def test_threshold_is_strictly_greater_than_user_value(tmp_path):
    network = tmp_path / "network.csv"
    background = tmp_path / "background.txt"
    network.write_text(
        "protein1,protein2,confidence\nA,B,0.17\nA,C,0.18\n",
        encoding="utf-8",
    )
    _write_background(background)

    result = analyze_network(
        network_path=network,
        input_genes=["A", "B", "C"],
        tissue="adipose",
        confidence_threshold=0.17,
        background_genes_path=background,
    )

    assert result.enrichment.k == 1
    assert [(edge.gene_a, edge.gene_b) for edge in result.significant_edges] == [
        ("A", "C")
    ]


def test_ppi_pubmed_query_contains_both_genes_tissue_and_interaction_terms():
    query = build_ppi_pubmed_query("PPARG", "ADIPOQ", "adipose")

    assert '"PPARG"[Title/Abstract]' in query
    assert '"ADIPOQ"[Title/Abstract]' in query
    assert '"adipose"[Title/Abstract]' in query
    assert "interaction[Title/Abstract]" in query


def test_langchain_pipeline_collects_only_threshold_passing_edges(tmp_path):
    network = tmp_path / "network.csv"
    background = tmp_path / "background.txt"
    network.write_text(
        "protein1,protein2,confidence\nA,B,0.9\nA,C,0.1\n",
        encoding="utf-8",
    )
    _write_background(background)
    analysis = analyze_network(
        network_path=network,
        input_genes=["A", "B", "C"],
        tissue="adipose",
        confidence_threshold=0.5,
        background_genes_path=background,
    )

    class FakePubMedClient:
        def __init__(self):
            self.calls = []

        def search_and_fetch_interaction(self, **kwargs):
            self.calls.append(kwargs)
            return [], build_ppi_pubmed_query(
                kwargs["gene_a"], kwargs["gene_b"], kwargs["tissue"]
            )

    client = FakePubMedClient()
    bundle = LangChainPPILiteraturePipeline(client).collect(
        analysis,
        phenotype_code="PPI:adipose",
        maximum_per_edge=10,
    )

    assert [(call["gene_a"], call["gene_b"]) for call in client.calls] == [("A", "B")]
    assert bundle.documents == []
    assert bundle.queries[0].eligible_paper_count == 0


def test_self_edges_follow_notebook_row_and_ranking_logic(tmp_path):
    network = tmp_path / "network.csv"
    background = tmp_path / "background.txt"
    network.write_text(
        "protein1,protein2,confidence\nA,A,0.9\nA,B,0.2\n",
        encoding="utf-8",
    )
    _write_background(background, "A\nB\n")

    result = analyze_network(
        network_path=network,
        input_genes=["A", "B"],
        tissue="adipose",
        confidence_threshold=0.5,
        background_genes_path=background,
    )

    assert result.enrichment.M == 2
    assert result.enrichment.n == 2
    assert result.enrichment.k == 1
    assert result.gene_ranking[0].gene == "A"
    assert result.gene_ranking[0].significant_edge_count == 2


def test_zero_background_success_rate_keeps_notebook_nan_fold(tmp_path):
    network = tmp_path / "network.csv"
    background = tmp_path / "background.txt"
    network.write_text(
        "protein1,protein2,confidence\nA,B,0.1\n",
        encoding="utf-8",
    )
    _write_background(background, "A\nB\n")

    result = analyze_network(
        network_path=network,
        input_genes=["A", "B"],
        tissue="adipose",
        confidence_threshold=0.5,
        background_genes_path=background,
    )

    assert result.enrichment.p_value == float(hypergeom.sf(-1, 1, 0, 1))
    assert math.isnan(result.enrichment.fold_enrichment)


def test_literature_cap_does_not_change_notebook_edges_or_gene_ranking(tmp_path):
    network = tmp_path / "network.csv"
    background = tmp_path / "background.txt"
    network.write_text(
        "protein1,protein2,confidence\nA,B,0.9\nA,C,0.8\nB,C,0.7\n",
        encoding="utf-8",
    )
    _write_background(background, "A\nB\nC\n")

    result = analyze_network(
        network_path=network,
        input_genes=["A", "B", "C"],
        tissue="adipose",
        confidence_threshold=0.5,
        background_genes_path=background,
        max_edges=1,
    )

    assert result.enrichment.k == 3
    assert len(result.significant_edges) == 3
    assert len(result.literature_edges) == 1
    assert [row.significant_edge_count for row in result.gene_ranking] == [2, 2, 2]


def test_gene_absent_from_background_is_reported_as_not_evaluable(tmp_path):
    network = tmp_path / "network.csv"
    background = tmp_path / "background.txt"
    network.write_text(
        "protein1,protein2,confidence\nA,B,0.9\nA,SLC30A8,0.8\n",
        encoding="utf-8",
    )
    _write_background(background, "A\nB\n")

    result = analyze_network(
        network_path=network,
        input_genes=["A", "B", "SLC30A8"],
        tissue="adipose",
        confidence_threshold=0.17,
        background_genes_path=background,
    )

    assert result.background_unevaluable_genes == ["SLC30A8"]
    assert result.network_unevaluable_genes == []
    assert (
        "SLC30A8 was not evaluable in the background-filtered test."
        in result.warnings
    )
