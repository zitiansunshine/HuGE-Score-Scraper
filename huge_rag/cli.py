from __future__ import annotations

import asyncio
import json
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
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Return the complete result as JSON."),
    ] = False,
) -> None:
    """Extract scores or run the score-first RAG workflow for all input combinations."""
    def progress(message: str) -> None:
        typer.echo(message, err=True)

    if score_only:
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
    database.open()
    try:
        progress("1/6 Applying database migrations...")
        migrations = Path(__file__).resolve().parents[1] / "migrations"
        database.migrate(migrations)
        for symbol in genes:
            database.upsert_gene(symbol)
        for phenotype in traits:
            database.upsert_phenotype(phenotype, trait_labels[phenotype])

        if score_input_dir is None:
            progress(f"2/6 Scraping all {len(pairs)} HuGE score combinations...")
            score_results = _scrape_and_store_scores(database, pairs, score_output_dir)
            progress(f"    Wrote legacy TSV score files to {score_output_dir}.")
            score_source = "scraping"
        else:
            progress(
                f"2/6 Loading all {len(pairs)} HuGE score combinations from "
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

        progress(f"3/6 Retrieving PubMed papers for all {len(pairs)} combinations...")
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
            progress("4/6 Retrieving supplemental CMDKP context for all genes and traits...")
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
            progress("4/6 Skipping supplemental CMDKP context.")

        progress("5/6 Creating or updating the MedCPT evidence index...")
        embedder = MedCPTEmbedder(
            query_model=settings.query_encoder,
            article_model=settings.article_encoder,
            cross_model=settings.cross_encoder,
            device=settings.embedding_device,
        )
        indexed_documents, indexed_chunks = DocumentIndexer(database, embedder).index_pending(
            limit=max((maximum * len(pairs)) + 100, 500)
        )
        progress(f"    Indexed {indexed_documents} documents into {indexed_chunks} chunks.")

        progress("6/6 Retrieving each combination and generating one cited analysis...")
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
