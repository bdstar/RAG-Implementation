"""FastAPI backend exposing the end-to-end RAG pipeline + interactive UI."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .rag_pipeline import get_pipeline
from .schemas import (
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("aquatech.rag")

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    pipeline = get_pipeline()
    logger.info("Warming up embedding model + vector index...")
    try:
        if not pipeline.index_ready():
            logger.info("No index found - ingesting knowledge base on startup.")
            pipeline.ingest(rebuild=True)
        else:
            _ = pipeline.index  # load existing
        logger.info("Index ready with %d chunks.", pipeline.chunk_count())
    except FileNotFoundError as exc:
        logger.warning("Startup ingestion skipped: %s", exc)
    yield


app = FastAPI(
    title="AquaTech RAG System",
    description="Retrieval-Augmented Generation over AquaTech's employee policies.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    pipeline = get_pipeline()
    return HealthResponse(
        status="ok",
        index_ready=pipeline.index_ready(),
        chunks_indexed=pipeline.chunk_count(),
        embed_model=settings.embed_model,
        llm_model=settings.llm_model,
        llm_backend=settings.llm_backend,
    )


@app.post("/api/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    pipeline = get_pipeline()
    try:
        stats = pipeline.ingest(rebuild=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return IngestResponse(status="ok", **stats)


@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    pipeline = get_pipeline()
    if not pipeline.index_ready():
        raise HTTPException(
            status_code=409,
            detail="Knowledge base not indexed yet. Call /api/ingest first.",
        )
    return pipeline.query(req.query, req.top_k)


@app.post("/api/upload", response_model=IngestResponse)
async def upload(file: UploadFile = File(...)) -> IngestResponse:
    """Upload a PDF/TXT into the knowledge folder and re-index."""
    settings = get_settings()
    allowed = {".pdf", ".txt", ".md"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{suffix}'.")

    settings.knowledge_path.mkdir(parents=True, exist_ok=True)
    dest = settings.knowledge_path / Path(file.filename).name
    dest.write_bytes(await file.read())
    logger.info("Saved uploaded file to %s", dest)

    pipeline = get_pipeline()
    stats = pipeline.ingest(rebuild=True)
    return IngestResponse(status="ok", **stats)


@app.get("/")
def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
