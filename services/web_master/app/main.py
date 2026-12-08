import logging
import os
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from threading import Lock
from typing import Literal
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("web-master")

COLLECTOR_URL = os.getenv("COLLECTOR_URL", "http://localhost:18001").rstrip("/")
STORAGE_URL = os.getenv("STORAGE_URL", "http://localhost:18002").rstrip("/")
ML_URL = os.getenv("ML_URL", "http://localhost:18003").rstrip("/")
TIMEOUT = httpx.Timeout(300.0, connect=10.0)
ENCODING_TIMEOUT = httpx.Timeout(600.0, connect=10.0)
dataset_write_lock = Lock()

client: httpx.Client | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Open and close the shared HTTP client."""
    global client
    client = httpx.Client(timeout=TIMEOUT)
    try:
        yield
    finally:
        client.close()
        client = None


app = FastAPI(
    title="Research Gap Explorer — Web Master",
    version="1.0.0",
    lifespan=lifespan,
)


class TrainRequest(BaseModel):
    algorithm: Literal["kmeans", "minibatch_kmeans", "bisecting_kmeans", "gaussian_mixture"] = "minibatch_kmeans"
    clusters: int = Field(default=12, ge=2, le=100)
    random_state: int = 42
    n_init: int = Field(default=5, ge=1, le=50)
    max_iter: int = Field(default=300, ge=10, le=2000)
    batch_size: int = Field(default=256, ge=16, le=4096)


class ProjectionRequest(BaseModel):
    algorithm: Literal["pca", "umap", "truncated_svd", "gaussian_random_projection"] = "pca"
    random_state: int = 42
    whiten: bool = False
    n_neighbors: int = Field(default=15, ge=2, le=200)
    min_dist: float = Field(default=0.1, ge=0, le=0.99)
    metric: Literal["cosine", "euclidean"] = "cosine"


class PredictRequest(BaseModel):
    embedding: list[float] = Field(min_length=768, max_length=768)


class LlmAnalysisRequest(BaseModel):
    gap_limit: int = Field(default=5, strict=True, ge=0, le=20)


class ArticleImport(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    year_from: int | None = Field(default=None, ge=1000, le=9999)
    year_to: int | None = Field(default=None, ge=1000, le=9999)
    limit: int = Field(default=10, ge=1, le=25)

    @model_validator(mode="after")
    def validate_search(self):
        """Validate the search terms and optional year bounds."""
        self.query = self.query.strip()
        if not self.query:
            raise ValueError("Введите поисковый запрос")
        if self.year_from and self.year_to and self.year_from > self.year_to:
            raise ValueError("Начальный год должен быть не позже конечного")
        return self


def call(service_url: str, method: str, path: str, **kwargs) -> dict:
    """Call an internal service and translate transport or response errors."""
    if client is None:
        raise HTTPException(status_code=503, detail="HTTP client is not ready")
    try:
        response = client.request(method, f"{service_url}{path}", **kwargs)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return data
    except httpx.HTTPStatusError as error:
        detail = error.response.text
        try:
            data = error.response.json()
            if isinstance(data, dict):
                detail = data.get("detail", detail)
        except ValueError:
            pass
        raise HTTPException(status_code=error.response.status_code, detail=detail) from error
    except httpx.HTTPError as error:
        logger.exception("Service call failed: %s%s", service_url, path)
        raise HTTPException(status_code=503, detail=f"Service unavailable: {service_url}") from error
    except ValueError as error:
        logger.warning("Invalid JSON returned by %s%s", service_url, path)
        raise HTTPException(status_code=502, detail="Внутренний сервис вернул некорректный ответ.") from error


@app.get("/health")
def health() -> dict:
    """Report that the API gateway is running."""
    return {"status": "ok"}


@app.post("/api/imports")
def import_dataset(batch_size: int = Query(default=100, ge=10, le=500)) -> dict:
    """Serialize imports of the prepared corpus."""
    with track_import("source_import") as run:
        with dataset_write_lock:
            return import_source(batch_size, run)


def record_import_outcome(run: dict, operation: str, status: str, **outcome) -> None:
    """Store the final status of an import in Storage."""
    call(STORAGE_URL, "POST", "/import-runs", json={
        **run, "operation": operation, "status": status, **outcome,
    })


@contextmanager
def track_import(operation: str):
    """Attach a run ID and record failures without masking them."""
    run = {"run_id": str(uuid4()), "started_at": datetime.now(UTC).isoformat()}
    try:
        yield run
    except Exception as error:
        status_code = error.status_code if isinstance(error, HTTPException) else 500
        try:
            record_import_outcome(run, operation, "failed", error_status=status_code)
        except HTTPException:
            logger.warning("Could not save failed import %s", run["run_id"])
        raise


def import_source(batch_size: int, run: dict) -> dict:
    """Import prepared data in batches and publish the corpus version."""
    dataset = call(COLLECTOR_URL, "GET", "/dataset")
    state = call(STORAGE_URL, "GET", "/dataset")
    if state["source_version"] == dataset["dataset_version"]:
        record_import_outcome(run, "source_import", "already_imported", added=0)
        return {"status": "already_imported", "imported": 0, "dataset": dataset}
    if state["dataset_version"]:
        raise HTTPException(
            status_code=409,
            detail="В базе уже есть другой исходный корпус. Для нового набора используйте пустую базу.",
        )
    initial_count = call(STORAGE_URL, "GET", "/papers/count")["count"]
    imported = 0
    while imported < dataset["papers"]:
        batch = call(
            COLLECTOR_URL,
            "GET",
            "/batches",
            params={"offset": imported, "limit": batch_size},
        )
        items = batch["items"]
        if batch["dataset_version"] != dataset["dataset_version"]:
            raise HTTPException(status_code=409, detail="Исходный корпус изменился во время импорта.")
        if not items or batch["offset"] != imported or imported + len(items) > dataset["papers"]:
            raise HTTPException(status_code=502, detail="Collector вернул неполную или несогласованную порцию данных.")
        result = call(STORAGE_URL, "POST", "/papers/batch", json={"items": items})
        if result["saved"] != len(items):
            raise HTTPException(status_code=502, detail="Storage сохранил неполную порцию данных.")
        imported += result["saved"]
        logger.info("Imported %d/%d papers", imported, dataset["papers"])
    call(
        STORAGE_URL,
        "PUT",
        "/dataset",
        json={
            "dataset_version": dataset["dataset_version"],
            "paper_count": imported,
            "import_run": {**run, "added": max(0, imported - initial_count)},
        },
    )
    return {"status": "completed", "imported": imported, "dataset": dataset}


@app.post("/api/imports/openalex")
def import_openalex(settings: ArticleImport) -> dict:
    """Start a tracked import of external articles."""
    with track_import("openalex_import") as run:
        return import_openalex_papers(settings, run)


def import_openalex_papers(settings: ArticleImport, run: dict) -> dict:
    """Find new papers, encode them and append them to Storage."""
    state = call(STORAGE_URL, "GET", "/dataset")
    if not state["dataset_version"]:
        raise HTTPException(status_code=409, detail="Сначала импортируйте исходный корпус")

    search = settings.model_dump(exclude={"limit"})
    candidates = {}
    for page in range(1, 6):
        result = call(COLLECTOR_URL, "POST", "/openalex/search", json={**search, "page": page})
        papers = result["items"]
        if papers:
            existing = call(
                STORAGE_URL, "POST", "/papers/existing",
                json={"ids": [paper["paper_id"] for paper in papers]},
            )
            saved_ids = set(existing["ids"])
            for paper in papers:
                if paper["paper_id"] not in saved_ids:
                    candidates.setdefault(paper["paper_id"], paper)
        if len(candidates) >= settings.limit or not result["has_more"]:
            break

    selected = list(candidates.values())[:settings.limit]
    if not selected:
        current = call(STORAGE_URL, "GET", "/dataset")
        record_import_outcome(run, "openalex_import", "completed", added=0)
        return {"added": 0, "paper_count": current["paper_count"], "dataset_version": current["dataset_version"]}

    vectors = call(
        ML_URL, "POST", "/embeddings", timeout=ENCODING_TIMEOUT,
        json={"items": [{"title": paper["title"], "abstract": paper["abstract"]} for paper in selected]},
    )["embeddings"]
    items = [{**paper, "embedding": vector} for paper, vector in zip(selected, vectors, strict=True)]
    with dataset_write_lock:
        return call(STORAGE_URL, "POST", "/papers/append", json={"items": items, "import_run": run})


@app.get("/api/history")
def list_history(limit: int = Query(default=30, ge=1, le=100)) -> dict:
    """Return recent jobs and imports for the interface."""
    return call(STORAGE_URL, "GET", "/history", params={"limit": limit})


@app.get("/api/dataset")
def dataset_info() -> dict:
    """Combine source corpus metadata with the stored corpus state."""
    source = call(COLLECTOR_URL, "GET", "/dataset")
    stored = call(STORAGE_URL, "GET", "/dataset")
    return {
        "source": source,
        "stored_papers": stored["paper_count"],
        "dataset_version": stored["dataset_version"],
    }


@app.post("/api/models/train", status_code=202)
def train_model(settings: TrainRequest) -> dict:
    """Pass a clustering request to ML Service."""
    return call(ML_URL, "POST", "/train", json=settings.model_dump())


@app.post("/api/projections", status_code=202)
def create_projection(settings: ProjectionRequest) -> dict:
    """Pass a projection request to ML Service."""
    return call(ML_URL, "POST", "/projections", json=settings.model_dump())


@app.get("/api/projections")
def list_projections() -> dict:
    """List all stored projection runs."""
    return call(STORAGE_URL, "GET", "/projections")


@app.get("/api/projections/{projection_id}")
def get_projection(projection_id: str) -> dict:
    """Return a stored projection and its parameters."""
    return call(STORAGE_URL, "GET", f"/projections/{projection_id}")


@app.delete("/api/projections/{projection_id}")
def delete_projection(projection_id: str) -> dict:
    """Delete a projection through the service that owns its artifact."""
    return call(ML_URL, "DELETE", f"/projections/{projection_id}")


@app.get("/api/models")
def list_models() -> dict:
    """List stored model revisions."""
    return call(STORAGE_URL, "GET", "/models")


@app.get("/api/models/{model_id}")
def get_model(model_id: str) -> dict:
    """Return the metadata and scores for one model revision."""
    return call(STORAGE_URL, "GET", f"/models/{model_id}")


@app.delete("/api/models/{model_id}")
def delete_model(model_id: str) -> dict:
    """Delete a model through the service that owns its artifact."""
    return call(ML_URL, "DELETE", f"/models/{model_id}")


@app.get("/api/models/{model_id}/topics")
def get_topics(model_id: str) -> dict:
    """Return the published topics for a revision."""
    return call(STORAGE_URL, "GET", f"/models/{model_id}/topics")


@app.get("/api/models/{model_id}/llm-analysis")
def llm_analysis_status(model_id: str) -> dict:
    """Return Qwen3 availability and the selected run status."""
    return call(ML_URL, "GET", f"/models/{model_id}/llm-analysis")


@app.post("/api/models/{model_id}/llm-analysis", status_code=202)
def start_llm_analysis(model_id: str, settings: LlmAnalysisRequest | None = None) -> dict:
    """Queue a separate Qwen3 run with the requested pair limit."""
    return call(ML_URL, "POST", f"/models/{model_id}/llm-analysis", json=(settings or LlmAnalysisRequest()).model_dump())


@app.get("/api/models/{model_id}/research-gaps")
def get_research_gaps(model_id: str) -> dict:
    """Return the published research questions ordered by score."""
    return call(STORAGE_URL, "GET", f"/models/{model_id}/research-gaps")


@app.post("/api/models/{model_id}/predict")
def predict(model_id: str, request: PredictRequest) -> dict:
    """Ask an existing clustering model to assign a supplied embedding."""
    return call(
        ML_URL,
        "POST",
        f"/models/{model_id}/predict",
        json=request.model_dump(),
    )


@app.get("/api/map/{model_id}")
def get_map(
    model_id: str,
    projection_id: str,
    year_from: int | None = None,
    year_to: int | None = None,
    clusters: str | None = None,
) -> dict:
    """Request published map points using the selected filters."""
    params = {
        key: value
        for key, value in {
            "year_from": year_from,
            "year_to": year_to,
            "clusters": clusters,
            "projection_id": projection_id,
        }.items()
        if value is not None
    }
    return call(STORAGE_URL, "GET", f"/models/{model_id}/map", params=params)


@app.get("/api/papers")
def get_paper(paper_id: str = Query(...)) -> dict:
    """Return stored metadata for one publication."""
    return call(STORAGE_URL, "GET", "/paper", params={"paper_id": paper_id})
