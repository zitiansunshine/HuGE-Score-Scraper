from __future__ import annotations

import csv
import gzip
import heapq
import math
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TextIO

import numpy as np
from scipy.stats import hypergeom

from huge_rag.models import (
    DocumentRecord,
    PPIAnalysisResult,
    PPIEdgeRecord,
    PPIEnrichmentResult,
    PPIGeneRanking,
    PPILiteratureQuery,
)
from huge_rag.pubmed import build_ppi_pubmed_query

DEFAULT_CONFIDENCE_THRESHOLD = 0.17


@dataclass
class PPILiteratureBundle:
    documents: list[DocumentRecord]
    queries: list[PPILiteratureQuery]
    warnings: list[str]


def analyze_network(
    *,
    network_path: Path,
    input_genes: list[str],
    tissue: str,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    background_genes_path: Path | None = None,
    max_edges: int = 20,
) -> PPIAnalysisResult:
    """Calculate the notebook's edge-level HumanBase enrichment statistics."""
    if not tissue.strip():
        raise ValueError("A tissue label is required for PPI analysis")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("The PPI confidence threshold must be between 0 and 1")
    if max_edges < 1:
        raise ValueError("PPI max edges must be at least 1")
    if background_genes_path is None:
        raise ValueError(
            "A background gene-list path is required to match the notebook PPI test"
        )

    if not network_path.is_file():
        raise ValueError(f"PPI network file does not exist: {network_path}")
    network_hash = _file_sha256(network_path)
    requested = list(dict.fromkeys(gene.strip() for gene in input_genes if gene.strip()))
    requested_set = set(requested)
    background_genes = load_gene_set(background_genes_path)
    network_genes: set[str] = set()
    incident_counts: Counter[str] = Counter()
    significant_edges: list[PPIEdgeRecord] = []
    top_edges: list[tuple[float, str, str, int, PPIEdgeRecord]] = []
    population_size = 0
    population_successes = 0
    sample_size = 0
    sample_successes = 0
    for edge in _iter_network(network_path):
        network_genes.update((edge.gene_a, edge.gene_b))
        in_background = (
            edge.gene_a in background_genes and edge.gene_b in background_genes
        )
        if not in_background:
            continue
        population_size += 1
        passes = edge.confidence > confidence_threshold
        if passes:
            population_successes += 1
        is_input_edge = (
            edge.gene_a in requested_set and edge.gene_b in requested_set
        )
        if not is_input_edge:
            continue
        sample_size += 1
        if not passes:
            continue
        sample_successes += 1
        significant_edges.append(edge)
        incident_counts.update((edge.gene_a, edge.gene_b))
        item = (edge.confidence, edge.gene_a, edge.gene_b, sample_successes, edge)
        if len(top_edges) < max_edges:
            heapq.heappush(top_edges, item)
        elif item[:4] > top_edges[0][:4]:
            heapq.heapreplace(top_edges, item)

    mapped_genes = requested_set & network_genes & background_genes
    p_value = float(
        hypergeom.sf(
            sample_successes - 1,
            population_size,
            population_successes,
            sample_size,
        )
    )
    if sample_size and population_size:
        with np.errstate(divide="ignore", invalid="ignore"):
            fold_enrichment = float(
                np.divide(
                    sample_successes / sample_size,
                    population_successes / population_size,
                )
            )
    else:
        fold_enrichment = float("nan")

    literature_edges = sorted(
        (item[4] for item in top_edges),
        key=lambda edge: (-edge.confidence, edge.gene_a, edge.gene_b),
    )
    ranked_genes = sorted(
        (
            (gene, incident_counts.get(gene, 0))
            for gene in requested_set
        ),
        key=lambda item: (-item[1], item[0]),
    )
    gene_ranking = [
        PPIGeneRanking(
            rank=rank,
            gene=gene,
            significant_edge_count=count,
        )
        for rank, (gene, count) in enumerate(
            ranked_genes,
            start=1,
        )
    ]

    warnings: list[str] = []
    if not math.isfinite(p_value):
        warnings.append(
            "The notebook hypergeometric test returned a non-finite p-value."
        )
    if not math.isfinite(fold_enrichment):
        warnings.append(
            "The notebook fold enrichment is not finite for these edge counts."
        )
    background_unevaluable = [
        gene for gene in requested if gene not in background_genes
    ]
    network_unevaluable = [
        gene
        for gene in requested
        if gene in background_genes and gene not in network_genes
    ]
    if background_unevaluable:
        warnings.extend(
            f"{gene} was not evaluable in the background-filtered test."
            for gene in background_unevaluable
        )
    if network_unevaluable:
        warnings.append(
            "These input genes were present in the background gene set but absent "
            "from the selected network: "
            + ", ".join(network_unevaluable)
            + "."
        )
    if sample_size == 0:
        warnings.append("The selected network contains no edges between the input genes.")
    elif sample_successes == 0:
        warnings.append(
            "No input-gene edge passed the selected HumanBase confidence threshold."
        )
    if sample_successes > max_edges:
        warnings.append(
            f"Literature retrieval is limited to the top {max_edges} "
            "threshold-passing edges."
        )

    return PPIAnalysisResult(
        enrichment=PPIEnrichmentResult(
            tissue=tissue.strip(),
            network_path=str(network_path),
            network_sha256=network_hash,
            confidence_threshold=confidence_threshold,
            background_genes_path=str(background_genes_path),
            input_gene_count=len(requested),
            mapped_gene_count=len(mapped_genes),
            background_gene_count=len(background_genes),
            M=population_size,
            K=population_successes,
            n=sample_size,
            k=sample_successes,
            p_value=p_value,
            fold_enrichment=fold_enrichment,
        ),
        significant_edges=significant_edges,
        literature_edges=literature_edges,
        gene_ranking=gene_ranking,
        background_unevaluable_genes=background_unevaluable,
        network_unevaluable_genes=network_unevaluable,
        warnings=warnings,
    )


class LangChainPPILiteraturePipeline:
    """Use a LangChain runnable to coordinate pair-level PubMed collection."""

    def __init__(self, pubmed_client) -> None:
        self.pubmed_client = pubmed_client

    def collect(
        self,
        analysis: PPIAnalysisResult,
        *,
        phenotype_code: str,
        maximum_per_edge: int,
    ) -> PPILiteratureBundle:
        try:
            from langchain_core.runnables import RunnableLambda
        except ImportError as exc:
            raise RuntimeError(
                "PPI literature retrieval requires the langchain-core package"
            ) from exc

        select_edges = RunnableLambda(
            lambda result: [
                (edge.gene_a, edge.gene_b)
                for edge in result.literature_edges
            ]
        )
        fetch_papers = RunnableLambda(
            lambda pairs: self._fetch_pairs(
                pairs,
                tissue=analysis.enrichment.tissue,
                phenotype_code=phenotype_code,
                maximum_per_edge=maximum_per_edge,
            )
        )
        return (select_edges | fetch_papers).invoke(analysis)

    def _fetch_pairs(
        self,
        pairs: list[tuple[str, str]],
        *,
        tissue: str,
        phenotype_code: str,
        maximum_per_edge: int,
    ) -> PPILiteratureBundle:
        documents: dict[tuple[str, str, str], DocumentRecord] = {}
        queries: list[PPILiteratureQuery] = []
        warnings: list[str] = []
        for gene_a, gene_b in pairs:
            query = build_ppi_pubmed_query(gene_a, gene_b, tissue)
            try:
                pair_documents, query = self.pubmed_client.search_and_fetch_interaction(
                    gene_a=gene_a,
                    gene_b=gene_b,
                    tissue=tissue,
                    phenotype_code=phenotype_code,
                    maximum=maximum_per_edge,
                )
            except Exception as exc:
                pair_documents = []
                warnings.append(
                    f"PPI PubMed ingestion failed for {gene_a}/{gene_b}: {exc}"
                )
            for document in pair_documents:
                documents[(document.source_id, gene_a, gene_b)] = document
            queries.append(
                PPILiteratureQuery(
                    gene_a=gene_a,
                    gene_b=gene_b,
                    tissue=tissue,
                    query=query,
                    eligible_paper_count=len(pair_documents),
                )
            )
        return PPILiteratureBundle(
            documents=list(documents.values()),
            queries=queries,
            warnings=warnings,
        )


def load_network(path: Path) -> tuple[list[PPIEdgeRecord], str]:
    if not path.is_file():
        raise ValueError(f"PPI network file does not exist: {path}")
    edges = list(_iter_network(path))
    if not edges:
        raise ValueError(f"The PPI network contains no valid edges: {path}")
    return edges, _file_sha256(path)


def _iter_network(path: Path):
    with _open_text(path) as handle:
        sample = handle.read(16_384)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        fieldnames = reader.fieldnames or []
        if len(fieldnames) < 3:
            raise ValueError(
                "The PPI network must have a header and at least three columns"
            )
        lowered = {name.strip().casefold(): name for name in fieldnames}
        gene_a_column = _first_column(
            lowered,
            "protein1",
            "gene_a",
            "gene1",
            "node1",
        )
        gene_b_column = _first_column(
            lowered,
            "protein2",
            "gene_b",
            "gene2",
            "node2",
        )
        confidence_column = _first_column(
            lowered,
            "confidence",
            "score",
            "weight",
            "probability",
        )
        if not all((gene_a_column, gene_b_column, confidence_column)):
            gene_a_column, gene_b_column, confidence_column = fieldnames[:3]

        edge_count = 0
        for line_number, row in enumerate(reader, start=2):
            raw_gene_a = row.get(gene_a_column)
            raw_gene_b = row.get(gene_b_column)
            raw_confidence = row.get(confidence_column)
            gene_a = raw_gene_a.strip() if raw_gene_a is not None else ""
            gene_b = raw_gene_b.strip() if raw_gene_b is not None else ""
            if not gene_a or not gene_b:
                continue
            try:
                confidence = (
                    float(raw_confidence)
                    if raw_confidence is not None and raw_confidence.strip()
                    else float("nan")
                )
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid PPI edge record"
                ) from exc
            edge_count += 1
            yield PPIEdgeRecord(
                gene_a=gene_a,
                gene_b=gene_b,
                confidence=confidence,
            )
    if edge_count == 0:
        raise ValueError(f"The PPI network contains no valid edges: {path}")


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_gene_set(path: Path) -> set[str]:
    if not path.is_file():
        raise ValueError(f"PPI background gene file does not exist: {path}")
    genes: set[str] = set()
    with _open_text(path) as handle:
        for line in handle:
            value = line.strip()
            if value:
                genes.add(value)
    if not genes:
        raise ValueError(f"The PPI background gene file contains no genes: {path}")
    return genes


def _first_column(lowered: dict[str, str], *candidates: str) -> str | None:
    return next((lowered[name] for name in candidates if name in lowered), None)


def _open_text(path: Path) -> TextIO:
    if path.suffix.casefold() == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8-sig", newline="")
    return path.open(mode="r", encoding="utf-8-sig", newline="")
