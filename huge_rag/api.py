from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from huge_rag import __version__
from huge_rag.cli import _run_end_to_end
from huge_rag.config import get_settings
from huge_rag.container import ApplicationContainer
from huge_rag.generation import ModelConfigurationError
from huge_rag.models import (
    AskRequest,
    AskResponse,
    EvidenceRecord,
    HealthResponse,
    PipelineRequest,
    ScoreRecord,
)
from huge_rag.normalization import normalize_gene

LOGGER = logging.getLogger("huge_rag.api")


def create_app(
    *,
    container_override=None,
    answer_service_override=None,
    pipeline_runner_override=None,
) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=settings.log_level)
        if container_override is not None:
            app.state.container = container_override
        elif answer_service_override is None:
            app.state.container = ApplicationContainer(settings)
            app.state.container.open()
        try:
            yield
        finally:
            container = getattr(app.state, "container", None)
            if container is not None and container is not container_override:
                container.close()

    app = FastAPI(
        title="HuGE Score Hybrid-RAG API",
        version=__version__,
        description="Research use only; not for clinical decision support.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid4()))
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - started) * 1_000, 2)
        response.headers["X-Request-ID"] = request_id
        LOGGER.info(
            json.dumps(
                {
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "elapsed_ms": elapsed_ms,
                }
            )
        )
        return response

    @app.exception_handler(ModelConfigurationError)
    async def model_configuration_error(_request: Request, exc: ModelConfigurationError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        container = getattr(request.app.state, "container", None)
        database = "not_configured"
        if container is not None:
            database = "ok" if container.database.ping() else "unavailable"
        return HealthResponse(status="ok", database=database, version=__version__)

    @app.post("/api/v1/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request) -> AskResponse:
        service = answer_service_override
        if service is None:
            service = request.app.state.container.answer_service
        try:
            return service.answer(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/run", response_model=AskResponse)
    def run_pipeline(payload: PipelineRequest) -> AskResponse:
        def progress(message: str) -> None:
            LOGGER.info(json.dumps({"event": "pipeline_progress", "message": message}))

        runner = pipeline_runner_override or _run_end_to_end
        try:
            return runner(
                gene=payload.gene,
                trait=payload.trait,
                trait_name=None,
                maximum=200,
                include_cmdkp=True,
                progress=progress,
                ppi_network_path=(
                    Path(payload.ppi_network_path)
                    if payload.ppi_network_path is not None
                    else None
                ),
                ppi_tissue=payload.ppi_tissue,
                ppi_confidence_threshold=payload.ppi_confidence_threshold,
                ppi_background_genes_path=(
                    Path(payload.ppi_background_genes_path)
                    if payload.ppi_background_genes_path is not None
                    else None
                ),
                ppi_max_edges=payload.ppi_max_edges,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/scores", response_model=list[ScoreRecord])
    def scores(
        request: Request,
        gene: Annotated[list[str] | None, Query()] = None,
        phenotype: Annotated[list[str] | None, Query()] = None,
        minimum: float | None = None,
        maximum: float | None = None,
        limit: Annotated[int, Query(ge=1, le=1_000)] = 100,
    ) -> list[ScoreRecord]:
        genes = [normalize_gene(value) for value in gene] if gene else None
        return request.app.state.container.database.query_scores(
            genes=genes,
            phenotypes=phenotype,
            minimum=minimum,
            maximum=maximum,
            limit=limit,
        )

    @app.get("/api/v1/evidence", response_model=list[EvidenceRecord])
    def evidence(
        request: Request,
        q: Annotated[str, Query(min_length=3, max_length=2_000)],
        gene: Annotated[list[str] | None, Query()] = None,
        phenotype: Annotated[list[str] | None, Query()] = None,
    ) -> list[EvidenceRecord]:
        genes = [normalize_gene(value) for value in gene] if gene else None
        return request.app.state.container.retriever.retrieve(
            q, genes=genes, phenotypes=phenotype
        )

    return app


app = create_app()
