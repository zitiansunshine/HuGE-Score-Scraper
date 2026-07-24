from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Annotated

import typer

from huge_rag.cmdkp import fetch_cmdkp_evidence
from huge_rag.config import get_settings
from huge_rag.database import Database
from huge_rag.embeddings import MedCPTEmbedder
from huge_rag.generation import ModelConfigurationError, create_generation_client
from huge_rag.indexing import DocumentIndexer
from huge_rag.models import AskRequest, AskResponse, ScoreRecord, ScrapeResult, ScrapeStatus
from huge_rag.normalization import normalize_gene, normalize_phenotype
from huge_rag.ppi import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    LangChainPPILiteraturePipeline,
    analyze_network,
)
from huge_rag.pubmed import PubMedClient
from huge_rag.retrieval import EntityResolver, HybridRetriever
from huge_rag.scraping import HuGEScraper
from huge_rag.service import AnswerService

app = typer.Typer(no_args_is_help=True, help="HuGE Score Hybrid-RAG administration CLI")


@app.command("run")
def run_end_to_end(
    gene: Annotated[
        str,
        typer.Argument(help="One or more comma-separated gene symbols."),
    ],
    trait: Annotated[
        str,
        typer.Argument(help="One or more comma-separated trait codes."),
    ],
    trait_name: Annotated[
        str | None,
        typer.Option(
            help="Optional comma-separated descriptive names, one for each trait."
        ),
    ] = None,
    maximum: Annotated[
        int,
        typer.Option(min=1, max=10_000, help="Maximum PubMed records to retrieve."),
    ] = 200,
    skip_cmdkp: Annotated[
        bool,
        typer.Option(help="Skip supplemental CMDKP gene-page ingestion."),
    ] = False,
    score_only: Annotated[
        bool,
        typer.Option(
            "--score-only",
            help="Only scrape and store HuGE scores. Do not run RAG or call an LLM.",
        ),
    ] = False,
    score_output_dir: Annotated[
        Path,
        typer.Option(
            "--score-output-dir",
            help="Directory for one legacy TSV score file per gene-trait pair.",
        ),
    ] = Path("data/score_files"),
    score_input_dir: Annotated[
        Path | None,
        typer.Option(
            "--scores-dir",
            help=(
                "Read existing per-pair TSV score files from this directory and skip "
                "HuGE scraping. The RAG stages still run."
            ),
        ),
    ] = None,
    ppi_network_path: Annotated[
        Path | None,
        typer.Option(
            "--ppi-network-path",
            help=(
                "Optional HumanBase tissue-network CSV/TSV file. "
                "PPI literature analysis runs only when this is supplied."
            ),
        ),
    ] = None,
    ppi_tissue: Annotated[
        str | None,
        typer.Option(
            "--ppi-tissue",
            help="Tissue label for the supplied HumanBase network.",
        ),
    ] = None,
    ppi_confidence_threshold: Annotated[
        float,
        typer.Option(
            "--ppi-confidence-threshold",
            min=0,
            max=1,
            help="HumanBase edge confidence threshold; the comparison is strictly greater.",
        ),
    ] = DEFAULT_CONFIDENCE_THRESHOLD,
    ppi_background_genes_path: Annotated[
        Path | None,
        typer.Option(
            "--ppi-background-genes-path",
            help=(
                "Gene-list file for the enrichment background. "
                "This is required with --ppi-network-path."
            ),
        ),
    ] = None,
    ppi_max_edges: Annotated[
        int,
        typer.Option(
            "--ppi-max-edges",
            min=1,
            max=100,
            help="Maximum number of top threshold-passing edges for literature retrieval.",
        ),
    ] = 20,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Return the complete result as JSON."),
    ] = False,
) -> None:
    """Extract scores or run the score-first RAG workflow for all input combinations."""
    def progress(message: str) -> None:
        typer.echo(message, err=True)

    if score_only:
        if (
            ppi_network_path is not None
            or ppi_tissue is not None
            or ppi_background_genes_path is not None
        ):
            raise typer.BadParameter(
                "PPI options cannot be used with --score-only"
            )
        if score_input_dir is not None:
            raise typer.BadParameter("Use either --score-only or --scores-dir, not both")
        try:
            score_results = _run_score_only(
                gene=gene,
                trait=trait,
                progress=progress,
                score_output_dir=score_output_dir,
            )
        except Exception as exc:
            typer.echo(f"Score extraction failed: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        if json_output:
            typer.echo(
                json.dumps(
                    [
                        {
                            **result.model_dump(mode="json"),
                            "strength": _score_records([result])[0].strength,
                        }
                        for result in score_results
                    ],
                    indent=2,
                )
            )
        else:
            typer.echo(_format_score_only_response(score_results))
        if any(result.status != ScrapeStatus.SUCCESS for result in score_results):
            raise typer.Exit(code=1)
        return

    try:
        response = _run_end_to_end(
            gene=gene,
            trait=trait,
            trait_name=trait_name,
            maximum=maximum,
            include_cmdkp=not skip_cmdkp,
            progress=progress,
            score_output_dir=score_output_dir,
            score_input_dir=score_input_dir,
            ppi_network_path=ppi_network_path,
            ppi_tissue=ppi_tissue,
            ppi_confidence_threshold=ppi_confidence_threshold,
            ppi_background_genes_path=ppi_background_genes_path,
            ppi_max_edges=ppi_max_edges,
        )
    except Exception as exc:
        typer.echo(f"Pipeline failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if json_output:
        typer.echo(response.model_dump_json(indent=2))
    else:
        typer.echo(_format_run_response(response))


def _run_score_only(
    *,
    gene: str,
    trait: str,
    progress: Callable[[str], None],
    score_output_dir: Path = Path("data/score_files"),
) -> list[ScrapeResult]:
    """Scrape and persist all requested HuGE scores without loading RAG models."""
    settings = get_settings()
    genes, traits, pairs = _expand_pairs(gene, trait)
    database = Database(settings.database_url)
    database.open()
    try:
        progress("1/2 Applying database migrations...")
        migrations = Path(__file__).resolve().parents[1] / "migrations"
        database.migrate(migrations)
        for symbol in genes:
            database.upsert_gene(symbol)
        for phenotype in traits:
            database.upsert_phenotype(phenotype, phenotype)
        progress(f"2/2 Scraping {len(pairs)} HuGE score combinations...")
        results = _scrape_and_store_scores(database, pairs, score_output_dir)
        progress(f"    Wrote legacy TSV score files to {score_output_dir}.")
        return results
    finally:
        database.close()


def _run_end_to_end(
    *,
    gene: str,
    trait: str,
    trait_name: str | None,
    maximum: int,
    include_cmdkp: bool,
    progress: Callable[[str], None],
    score_output_dir: Path = Path("data/score_files"),
    score_input_dir: Path | None = None,
    ppi_network_path: Path | None = None,
    ppi_tissue: str | None = None,
    ppi_confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ppi_background_genes_path: Path | None = None,
    ppi_max_edges: int = 20,
) -> AskResponse:
    settings = get_settings()
    genes, traits, pairs = _expand_pairs(gene, trait)
    trait_labels = _trait_labels(traits, trait_name)
    gene_text = ", ".join(genes)
    trait_text = ", ".join(
        f"{trait_labels[phenotype]} ({phenotype})" for phenotype in traits
    )
    question = (
        f"Compare all HuGE scores and eligible paper evidence for genes {gene_text} "
        f"across traits {trait_text}. Analyze every gene–trait combination."
    )
    if ppi_network_path is not None:
        if not ppi_tissue or not ppi_tissue.strip():
            raise ValueError("--ppi-tissue is required with --ppi-network-path")
        if ppi_background_genes_path is None:
            raise ValueError(
                "--ppi-background-genes-path is required with --ppi-network-path "
                "to match the notebook test"
            )
        question += (
            f" Also analyze the supplied HumanBase {ppi_tissue.strip()} functional "
            "interaction network and assess the selected edges against eligible papers."
        )
    elif ppi_tissue or ppi_background_genes_path is not None:
        raise ValueError(
            "--ppi-network-path is required when other PPI options are supplied"
        )
    if len(question) > 2_000:
        raise ValueError("The combined gene and trait inputs are too long for one analysis")
    if not settings.llm_base_url or not settings.llm_model:
        raise ModelConfigurationError(
            "Set LLM_BASE_URL and LLM_MODEL in .env before running the pipeline"
        )
    if settings.llm_provider.casefold() == "anthropic" and not settings.llm_api_key:
        raise ModelConfigurationError("Set LLM_API_KEY to your Anthropic API key in .env")

    database = Database(settings.database_url)
    generator = None
    pipeline_warnings: list[str] = []
    ppi_analysis = None
    ppi_phenotype_code = None
    total_steps = 7 if ppi_network_path is not None else 6
    database.open()
    try:
        progress(f"1/{total_steps} Applying database migrations...")
        migrations = Path(__file__).resolve().parents[1] / "migrations"
        database.migrate(migrations)
        for symbol in genes:
            database.upsert_gene(symbol)
        for phenotype in traits:
            database.upsert_phenotype(phenotype, trait_labels[phenotype])

        if score_input_dir is None:
            progress(
                f"2/{total_steps} Scraping all {len(pairs)} HuGE score combinations..."
            )
            score_results = _scrape_and_store_scores(database, pairs, score_output_dir)
            progress(f"    Wrote legacy TSV score files to {score_output_dir}.")
            score_source = "scraping"
        else:
            progress(
                f"2/{total_steps} Loading all {len(pairs)} HuGE score combinations from "
                f"{score_input_dir}..."
            )
            score_results = _load_and_store_score_files(database, pairs, score_input_dir)
            loaded = sum(result.status == ScrapeStatus.SUCCESS for result in score_results)
            progress(
                f"    Loaded {loaded}/{len(pairs)} available HuGE scores; "
                "the scraper was not started."
            )
            score_source = "score file loading"
        for result in score_results:
            if result.status != ScrapeStatus.SUCCESS:
                pipeline_warnings.append(
                    f"HuGE {score_source} failed for "
                    f"{result.gene_symbol}/{result.phenotype_code}: "
                    f"{result.error}"
                )

        progress(
            f"3/{total_steps} Retrieving PubMed papers for all "
            f"{len(pairs)} combinations..."
        )
        pubmed_client = PubMedClient(
            email=settings.ncbi_email,
            api_key=settings.ncbi_api_key,
        )
        pubmed_seen = 0
        try:
            for index, (symbol, phenotype) in enumerate(pairs, start=1):
                label = trait_labels[phenotype]
                progress(
                    f"    PubMed {index}/{len(pairs)}: {symbol} / {label} ({phenotype})"
                )
                try:
                    documents = pubmed_client.search_and_fetch(
                        gene=symbol,
                        phenotype_code=phenotype,
                        phenotype_label=label,
                        maximum=maximum,
                    )
                    pubmed_seen += len(documents)
                    for document in documents:
                        database.upsert_document(document)
                except Exception as exc:
                    pipeline_warnings.append(
                        f"PubMed ingestion failed for {symbol}/{phenotype}: {exc}"
                    )
            progress(f"    Processed {pubmed_seen} eligible paper records across all pairs.")
        finally:
            pubmed_client.close()

        if include_cmdkp:
            progress(
                f"4/{total_steps} Retrieving supplemental CMDKP context "
                "for all genes and traits..."
            )
            cmdkp_seen = 0
            for symbol in genes:
                try:
                    cmdkp_documents = asyncio.run(fetch_cmdkp_evidence(symbol, traits[0]))
                    for phenotype in traits:
                        for document in cmdkp_documents:
                            database.upsert_document(
                                document.model_copy(update={"phenotype_code": phenotype})
                            )
                            cmdkp_seen += 1
                except Exception as exc:
                    pipeline_warnings.append(
                        f"CMDKP evidence ingestion failed for {symbol}: {exc}"
                    )
            progress(f"    Processed {cmdkp_seen} CMDKP gene–trait section records.")
        else:
            progress(f"4/{total_steps} Skipping supplemental CMDKP context.")

        if ppi_network_path is not None:
            progress(
                f"5/{total_steps} Analyzing the HumanBase network and retrieving "
                "pair-level papers..."
            )
            ppi_analysis = analyze_network(
                network_path=ppi_network_path,
                input_genes=genes,
                tissue=ppi_tissue or "",
                confidence_threshold=ppi_confidence_threshold,
                background_genes_path=ppi_background_genes_path,
                max_edges=ppi_max_edges,
            )
            ppi_phenotype_code = _ppi_phenotype_code(ppi_analysis.enrichment.tissue)
            database.upsert_phenotype(
                ppi_phenotype_code,
                f"{ppi_analysis.enrichment.tissue} PPI literature",
            )
            ppi_client = PubMedClient(
                email=settings.ncbi_email,
                api_key=settings.ncbi_api_key,
            )
            try:
                bundle = LangChainPPILiteraturePipeline(ppi_client).collect(
                    ppi_analysis,
                    phenotype_code=ppi_phenotype_code,
                    maximum_per_edge=min(maximum, 50),
                )
            finally:
                ppi_client.close()
            for document in bundle.documents:
                database.upsert_document(document)
            ppi_analysis = ppi_analysis.model_copy(
                update={"literature_queries": bundle.queries}
            )
            pipeline_warnings.extend(bundle.warnings)
            pipeline_warnings.extend(ppi_analysis.warnings)
            progress(
                f"    Found {ppi_analysis.enrichment.k} "
                "threshold-passing input edges and processed "
                f"{len(bundle.documents)} eligible paper records."
            )

        index_step = 6 if ppi_analysis is not None else 5
        progress(
            f"{index_step}/{total_steps} Creating or updating the MedCPT evidence index..."
        )
        embedder = MedCPTEmbedder(
            query_model=settings.query_encoder,
            article_model=settings.article_encoder,
            cross_model=settings.cross_encoder,
            device=settings.embedding_device,
        )
        indexed_documents, indexed_chunks = DocumentIndexer(database, embedder).index_pending(
            limit=max(
                (maximum * len(pairs))
                + (ppi_max_edges * min(maximum, 50) if ppi_analysis is not None else 0)
                + 100,
                500,
            )
        )
        progress(f"    Indexed {indexed_documents} documents into {indexed_chunks} chunks.")

        retrieval_step = 7 if ppi_analysis is not None else 6
        progress(
            f"{retrieval_step}/{total_steps} Retrieving each combination and "
            "generating one cited analysis..."
        )
        retriever = HybridRetriever(
            database,
            embedder,
            candidates=settings.retrieval_candidates,
            rerank_candidates=settings.rerank_candidates,
            evidence_limit=settings.evidence_limit,
        )
        combined_evidence = []
        seen_chunks: set[int] = set()
        for index, (symbol, phenotype) in enumerate(pairs, start=1):
            label = trait_labels[phenotype]
            progress(f"    Retrieval {index}/{len(pairs)}: {symbol} / {label} ({phenotype})")
            pair_question = (
                f"What eligible paper evidence supports the association between {symbol} "
                f"and {label} ({phenotype})?"
            )
            try:
                pair_evidence = retriever.retrieve(
                    pair_question,
                    genes=[symbol],
                    phenotypes=[phenotype],
                )
            except Exception as exc:
                pair_evidence = []
                pipeline_warnings.append(
                    f"Evidence retrieval failed for {symbol}/{phenotype}: {exc}"
                )
            if not pair_evidence:
                pipeline_warnings.append(
                    f"No eligible paper evidence was retrieved for {symbol}/{phenotype}."
                )
            for item in pair_evidence:
                if item.chunk_id not in seen_chunks:
                    seen_chunks.add(item.chunk_id)
                    combined_evidence.append(item)
        if ppi_analysis is not None and ppi_phenotype_code is not None:
            ppi_edges = ppi_analysis.literature_edges
            for index, edge in enumerate(ppi_edges, start=1):
                progress(
                    f"    PPI literature retrieval {index}/{len(ppi_edges)}: "
                    f"{edge.gene_a} / {edge.gene_b}"
                )
                ppi_question = (
                    f"Does eligible paper evidence support a direct physical interaction "
                    f"or a functional relation between {edge.gene_a} and {edge.gene_b} "
                    f"in {ppi_analysis.enrichment.tissue}?"
                )
                try:
                    edge_evidence = retriever.retrieve(
                        ppi_question,
                        genes=[edge.gene_a],
                        phenotypes=[ppi_phenotype_code],
                    )
                except Exception as exc:
                    edge_evidence = []
                    pipeline_warnings.append(
                        f"PPI literature retrieval failed for "
                        f"{edge.gene_a}/{edge.gene_b}: {exc}"
                    )
                for item in edge_evidence:
                    if item.chunk_id not in seen_chunks:
                        seen_chunks.add(item.chunk_id)
                        combined_evidence.append(item)
        generator = create_generation_client(
            provider=settings.llm_provider,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
            anthropic_api_version=settings.anthropic_api_version,
        )
        service = AnswerService(
            database,
            EntityResolver(database),
            retriever,
            generator,
            settings,
        )
        response = service.answer(
            AskRequest(question=question),
            evidence_override=combined_evidence,
            scores_override=_score_records(score_results),
            ppi_analysis_override=ppi_analysis,
        )
        return response.model_copy(
            update={
                "warnings": list(dict.fromkeys([*pipeline_warnings, *response.warnings])),
            }
        )
    finally:
        if generator is not None:
            generator.close()
        database.close()


def _scrape_and_store_scores(
    database: Database,
    pairs: list[tuple[str, str]],
    score_output_dir: Path = Path("data/score_files"),
) -> list[ScrapeResult]:
    results = asyncio.run(_scrape_many(pairs))
    _write_legacy_score_files(results, score_output_dir)
    for result in results:
        database.insert_score_observation(result)
    return results


def _load_and_store_score_files(
    database: Database,
    pairs: list[tuple[str, str]],
    input_dir: Path,
) -> list[ScrapeResult]:
    results = _read_score_directory(input_dir, pairs)
    for result in results:
        database.insert_score_observation(result)
    return results


def _read_score_directory(
    input_dir: Path,
    pairs: list[tuple[str, str]],
) -> list[ScrapeResult]:
    """Read one legacy TSV file for every requested gene-trait combination."""
    if not input_dir.is_dir():
        raise ValueError(f"Score directory does not exist: {input_dir}")

    results = []
    for gene, phenotype in pairs:
        path = input_dir / f"{gene}_{phenotype}_gene.txt"
        source_url = (
            "https://hugeamp.org/hugecalculator.html"
            f"?gene={gene}&phenotype={phenotype}"
        )
        if not path.is_file():
            results.append(
                ScrapeResult(
                    gene_symbol=gene,
                    phenotype_code=phenotype,
                    source_url=source_url,
                    status=ScrapeStatus.NOT_FOUND,
                    error=f"Score file not found: {path}",
                    scraper_version="legacy-tsv-directory",
                )
            )
            continue
        try:
            file_results = _read_score_artifact(path)
            if len(file_results) != 1:
                raise ValueError("expected exactly one score record")
            result = file_results[0]
            if (result.gene_symbol, result.phenotype_code) != (gene, phenotype):
                raise ValueError(
                    "file record does not match requested pair "
                    f"{gene}/{phenotype}"
                )
            results.append(result)
        except Exception as exc:
            results.append(
                ScrapeResult(
                    gene_symbol=gene,
                    phenotype_code=phenotype,
                    source_url=source_url,
                    accessed_at=datetime.fromtimestamp(path.stat().st_mtime, tz=UTC),
                    raw_text=path.read_text(encoding="utf-8", errors="replace")[:4_000],
                    status=ScrapeStatus.EXTRACTION_ERROR,
                    error=f"Invalid score file {path}: {exc}",
                    scraper_version="legacy-tsv-directory",
                )
            )
    return results


def _write_legacy_score_files(
    results: list[ScrapeResult],
    output_dir: Path,
) -> list[Path]:
    """Write the original one-line TSV artifact for every requested pair."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for result in results:
        value = (
            str(result.score)
            if result.status == ScrapeStatus.SUCCESS and result.score is not None
            else f"ERROR: {result.error or result.status.value}"
        )
        path = output_dir / f"{result.gene_symbol}_{result.phenotype_code}_gene.txt"
        path.write_text(
            f"{result.gene_symbol}\t{result.phenotype_code}\t{value}\n",
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def _score_records(results: list[ScrapeResult]) -> list[ScoreRecord]:
    return [
        ScoreRecord(
            gene_symbol=result.gene_symbol,
            phenotype_code=result.phenotype_code,
            score=result.score if result.status == ScrapeStatus.SUCCESS else None,
            source_url=result.source_url,
            accessed_at=result.accessed_at,
            scraper_version=result.scraper_version,
            raw_text=result.raw_text,
            status=result.status.value,
            error=result.error,
        )
        for result in results
    ]


async def _scrape_many(pairs: list[tuple[str, str]]) -> list[ScrapeResult]:
    async with HuGEScraper(concurrency=min(len(pairs), 4)) as scraper:
        return await scraper.fetch_many(pairs)


def _expand_pairs(
    gene_input: str,
    trait_input: str,
) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    genes = list(
        dict.fromkeys(normalize_gene(value) for value in gene_input.split(",") if value.strip())
    )
    traits = list(
        dict.fromkeys(
            normalize_phenotype(value) for value in trait_input.split(",") if value.strip()
        )
    )
    if not genes:
        raise ValueError("Provide at least one gene symbol")
    if not traits:
        raise ValueError("Provide at least one trait code")
    return genes, traits, list(product(genes, traits))


def _trait_labels(traits: list[str], trait_name: str | None) -> dict[str, str]:
    if not trait_name:
        return {trait: trait for trait in traits}
    labels = [value.strip() for value in trait_name.split(",") if value.strip()]
    if len(labels) != len(traits):
        raise ValueError("--trait-name must contain one comma-separated name for each trait")
    return dict(zip(traits, labels, strict=True))


def _ppi_phenotype_code(tissue: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", tissue.strip()).strip("_")
    return normalize_phenotype(f"PPI:{slug[:100] or 'tissue'}")


def _format_run_response(response: AskResponse) -> str:
    lines = ["ANSWER", response.answer]
    lines.append("\nEXACT HUGE SCORES")
    if response.scores:
        for score in response.scores:
            if score.score is None or score.status != "success":
                lines.append(
                    f"- {score.gene_symbol} / {score.phenotype_code}: "
                    "No HuGE score is available"
                )
            else:
                lines.append(
                    f"- {score.gene_symbol} / {score.phenotype_code}: "
                    f"{score.score} ({score.strength})"
                )
    else:
        lines.append("- No matching HuGE score was retrieved.")
    if response.ppi_analysis is not None:
        result = response.ppi_analysis.enrichment
        lines.append("\nHUMANBASE FUNCTIONAL INTERACTION ANALYSIS")
        lines.extend(
            [
                f"- Tissue: {result.tissue}",
                f"- Network: {result.network_path}",
                f"- Confidence threshold: > {result.confidence_threshold}",
                (
                    "- Input edges above threshold: "
                    f"{result.k}/{result.n}"
                ),
                (
                    f"- Enrichment p-value: {result.p_value}"
                    if math.isfinite(result.p_value)
                    else "- Enrichment p-value: Not available"
                ),
                (
                    f"- Fold enrichment: {result.fold_enrichment}"
                    if math.isfinite(result.fold_enrichment)
                    else "- Fold enrichment: Not available"
                ),
            ]
        )
        if response.ppi_analysis.literature_edges:
            lines.append("- Top edges selected for literature retrieval:")
            lines.extend(
                f"  - {edge.gene_a} / {edge.gene_b}: {edge.confidence}"
                for edge in response.ppi_analysis.literature_edges
            )
        else:
            lines.append("- No input-gene edge passed the threshold.")
    lines.append("\nPAPER SOURCES")
    paper_citations = [citation for citation in response.citations if citation.paper_url]
    if paper_citations:
        for citation in paper_citations:
            status = " (preprint result)" if citation.is_preprint else ""
            lines.append(f"- [{citation.citation_id}] {citation.title}{status}")
            lines.append(f"  Paper: {citation.paper_url}")
            if citation.pubmed_url:
                lines.append(f"  PubMed: {citation.pubmed_url}")
    else:
        lines.append("- No eligible paper citation was returned.")
    if response.warnings:
        lines.append("\nWARNINGS")
        lines.extend(f"- {warning}" for warning in response.warnings)
    return "\n".join(lines)


def _format_score_only_response(results: list[ScrapeResult]) -> str:
    lines = ["HUGE SCORES"]
    for result in results:
        score = (
            str(result.score)
            if result.status == ScrapeStatus.SUCCESS
            else "No HuGE score is available"
        )
        strength = (
            _score_records([result])[0].strength
            if result.status == ScrapeStatus.SUCCESS
            else "Not classified"
        )
        lines.extend(
            [
                "",
                f"Gene: {result.gene_symbol}",
                f"Trait: {result.phenotype_code}",
                f"Score: {score}",
                f"Strength: {strength}",
                f"Status: {result.status.value}",
                f"Source: {result.source_url}",
                f"Accessed: {result.accessed_at.isoformat()}",
            ]
        )
        if result.error:
            lines.append(f"Error: {result.error}")
    return "\n".join(lines)


def _database() -> Database:
    database = Database(get_settings().database_url)
    database.open()
    return database


@app.command("init-db")
def init_db() -> None:
    """Apply pending PostgreSQL/pgvector migrations."""
    database = _database()
    try:
        migrations = Path(__file__).resolve().parents[1] / "migrations"
        applied = database.migrate(migrations)
        typer.echo("Applied: " + (", ".join(applied) if applied else "none"))
    finally:
        database.close()


@app.command("import-scores")
def import_scores(path: Path) -> None:
    """Import legacy TSV, scraper JSONL, or Parquet score artifacts."""
    database = _database()
    imported = 0
    try:
        for result in _read_score_artifact(path):
            database.insert_score_observation(result)
            imported += 1
    finally:
        database.close()
    typer.echo(f"Imported {imported} score observations")


@app.command("ingest-pubmed")
def ingest_pubmed(
    gene: str,
    phenotype: str,
    phenotype_label: Annotated[str | None, typer.Option()] = None,
    maximum: Annotated[int, typer.Option(min=1, max=10_000)] = 200,
    gene_alias: Annotated[list[str] | None, typer.Option()] = None,
    phenotype_synonym: Annotated[list[str] | None, typer.Option()] = None,
) -> None:
    """Retrieve and store PubMed abstracts for a gene–phenotype pair."""
    settings = get_settings()
    gene = normalize_gene(gene)
    phenotype = normalize_phenotype(phenotype)
    label = phenotype_label or phenotype
    client = PubMedClient(email=settings.ncbi_email, api_key=settings.ncbi_api_key)
    database = _database()
    changed = 0
    try:
        documents = client.search_and_fetch(
            gene=gene,
            phenotype_code=phenotype,
            phenotype_label=label,
            gene_aliases=gene_alias,
            phenotype_synonyms=phenotype_synonym,
            maximum=maximum,
        )
        database.upsert_gene(gene, gene_alias or [])
        database.upsert_phenotype(phenotype, label, phenotype_synonym or [])
        for document in documents:
            _, was_changed = database.upsert_document(document)
            changed += int(was_changed)
    finally:
        client.close()
        database.close()
    typer.echo(f"Seen {len(documents)} PubMed records; changed {changed}")


@app.command("ingest-cmdkp")
def ingest_cmdkp(gene: str, phenotype: str) -> None:
    """Extract and store section-level CMDKP gene-page evidence."""
    documents = asyncio.run(fetch_cmdkp_evidence(gene, phenotype))
    database = _database()
    changed = 0
    try:
        database.upsert_gene(normalize_gene(gene))
        database.upsert_phenotype(phenotype, phenotype)
        for document in documents:
            _, was_changed = database.upsert_document(document)
            changed += int(was_changed)
    finally:
        database.close()
    typer.echo(f"Seen {len(documents)} CMDKP sections; changed {changed}")


@app.command("index")
def index_documents(limit: Annotated[int, typer.Option(min=1)] = 500) -> None:
    """Create MedCPT embeddings for documents that are not yet indexed."""
    settings = get_settings()
    database = _database()
    embedder = MedCPTEmbedder(
        query_model=settings.query_encoder,
        article_model=settings.article_encoder,
        cross_model=settings.cross_encoder,
        device=settings.embedding_device,
    )
    try:
        document_count, chunk_count = DocumentIndexer(database, embedder).index_pending(limit=limit)
    finally:
        database.close()
    typer.echo(f"Indexed {document_count} documents into {chunk_count} chunks")


@app.command("evaluate")
def evaluate(path: Path = Path("benchmarks/curated_questions.json")) -> None:
    """Validate benchmark structure and report coverage targets."""
    benchmark = json.loads(path.read_text(encoding="utf-8"))
    required = {"id", "question", "category"}
    invalid = [entry.get("id", "unknown") for entry in benchmark if not required <= entry.keys()]
    if invalid:
        raise typer.BadParameter("Invalid benchmark entries: " + ", ".join(invalid))
    categories = sorted({entry["category"] for entry in benchmark})
    typer.echo(f"Validated {len(benchmark)} questions across: {', '.join(categories)}")


@app.command("serve")
def serve(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False,
) -> None:
    """Run the FastAPI research service."""
    import uvicorn

    uvicorn.run("huge_rag.api:app", host=host, port=port, reload=reload)


def _read_score_artifact(path: Path) -> list[ScrapeResult]:
    if path.suffix.lower() == ".jsonl":
        return [
            ScrapeResult.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if path.suffix.lower() == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("Parquet import requires pandas and pyarrow") from exc
        records = pd.read_parquet(path).to_dict("records")
        return [ScrapeResult.model_validate(row) for row in records]
    results: list[ScrapeResult] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.startswith("gene_name\t"):
            continue
        fields = line.split("\t")
        if len(fields) != 3:
            raise ValueError(f"{path}:{line_number}: expected gene, phenotype, score")
        gene, phenotype, value = fields
        error = value[6:].strip() if value.startswith("ERROR:") else None
        results.append(
            ScrapeResult(
                gene_symbol=normalize_gene(gene),
                phenotype_code=normalize_phenotype(phenotype),
                score=None if error else float(value),
                source_url=(
                    "https://hugeamp.org/hugecalculator.html"
                    f"?gene={gene}&phenotype={phenotype}"
                ),
                accessed_at=datetime.fromtimestamp(path.stat().st_mtime, tz=UTC),
                scraper_version="legacy-tsv",
                raw_text=value,
                status=ScrapeStatus.EXTRACTION_ERROR if error else ScrapeStatus.SUCCESS,
                error=error,
            )
        )
    return results


if __name__ == "__main__":
    app()
