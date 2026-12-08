import csv
import hashlib
import logging
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field, model_validator

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
logging.basicConfig(level=LOG_LEVEL)
logger = logging.getLogger("collector")
logger.setLevel(LOG_LEVEL)

DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
OPENALEX_URL = "https://api.openalex.org/works"
REQUIRED_COLUMNS = {
    "paper_id",
    "title",
    "abstract",
    "year",
    "doi",
    "cited_by_count",
    "authors",
    "primary_topic",
}

@asynccontextmanager
async def lifespan(_: FastAPI):
    """Configure and close the rotating Collector log."""
    log_dir = Path(os.getenv("COLLECTOR_LOG_DIR", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_dir / "collector.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()


app = FastAPI(title="Research Gap Explorer — Collector", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def log_request(request: Request, call_next):
    """Log each request's route, status and elapsed time."""
    started = perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "-")
        if route != "/health" or status_code >= 400:
            logger.log(
                logging.WARNING if status_code >= 400 else logging.INFO,
                "request method=%s route=%s status=%d duration_ms=%.1f",
                request.method,
                route,
                status_code,
                (perf_counter() - started) * 1000,
            )


class OpenAlexSearch(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    year_from: int | None = Field(default=None, ge=1000, le=9999)
    year_to: int | None = Field(default=None, ge=1000, le=9999)
    page: int = Field(default=1, ge=1, le=5)

    @model_validator(mode="after")
    def validate_search(self):
        """Normalize the query and check the publication date range."""
        self.query = self.query.strip()
        if not self.query:
            raise ValueError("Введите поисковый запрос")
        if self.year_from and self.year_to and self.year_from > self.year_to:
            raise ValueError("Начальный год должен быть не позже конечного")
        return self


@app.post("/openalex/search")
def search_openalex(search: OpenAlexSearch) -> dict:
    """Fetch a page of articles and reconstruct their abstracts."""
    api_key = os.getenv("OPENALEX_API_KEY", "").strip()
    if not api_key:
        logger.warning("OpenAlex API key is missing")
        raise HTTPException(status_code=503, detail="Укажите OPENALEX_API_KEY в файле .env на сервере")

    filters = ["has_abstract:true", "type:article"]
    if search.year_from:
        filters.append(f"from_publication_date:{search.year_from}-01-01")
    if search.year_to:
        filters.append(f"to_publication_date:{search.year_to}-12-31")
    page_size = 100
    params = {
        "search": search.query,
        "filter": ",".join(filters),
        "select": "id,doi,display_name,publication_year,abstract_inverted_index,cited_by_count,authorships,primary_topic",
        "per_page": page_size,
        "page": search.page,
    }
    try:
        response = httpx.get(
            OPENALEX_URL, params=params, headers={"Authorization": f"Bearer {api_key}"}, timeout=30
        )
        response.raise_for_status()
        payload = response.json()
        works = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(works, list) or any(not isinstance(work, dict) for work in works):
            raise ValueError("Unexpected OpenAlex results format")
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        logger.warning("OpenAlex returned HTTP %d", status)
        if status == 429:
            raise HTTPException(status_code=429, detail="OpenAlex ограничил запросы. Повторите позже.") from None
        if status in (401, 403):
            raise HTTPException(status_code=503, detail="OpenAlex отклонил ключ API. Проверьте OPENALEX_API_KEY.") from None
        raise HTTPException(status_code=502, detail="OpenAlex не смог выполнить поиск.") from None
    except (httpx.RequestError, ValueError) as error:
        logger.warning("OpenAlex request failed: %s", type(error).__name__)
        raise HTTPException(status_code=502, detail="Не удалось получить ответ OpenAlex.") from None

    papers = {}
    for work in works:
        paper_id = work.get("id")
        title = (work.get("display_name") or "").strip()
        index = work.get("abstract_inverted_index") or {}
        positions = [(position, word) for word, places in index.items() for position in places]
        abstract = " ".join(word for _, word in sorted(positions))
        if not paper_id or not title or len(positions) < 30:
            continue
        authors = "; ".join(
            (entry.get("author") or {}).get("display_name") or ""
            for entry in (work.get("authorships") or [])[:10]
        )
        papers[paper_id] = {
            "paper_id": paper_id,
            "title": title,
            "abstract": abstract,
            "year": work.get("publication_year"),
            "doi": work.get("doi") or "",
            "cited_by_count": work.get("cited_by_count") or 0,
            "authors": authors,
            "primary_topic": (work.get("primary_topic") or {}).get("display_name") or "",
        }
    logger.info("OpenAlex results page=%d received=%d returned=%d", search.page, len(works), len(papers))
    return {"items": list(papers.values()), "has_more": len(works) == page_size}


def dataset_version(paths: tuple[Path, ...]) -> str:
    """Hash the input files and their names in order."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def load_dataset() -> tuple[list[dict], np.ndarray, str]:
    """Validate the source corpus and align papers with embeddings."""
    papers_path = DATA_DIR / "papers.csv"
    ids_path = DATA_DIR / "embedding_ids.csv"
    vectors_path = DATA_DIR / "embeddings.npy"

    for path in (papers_path, ids_path, vectors_path):
        if not path.is_file():
            raise ValueError(f"Required file does not exist: {path}")

    with papers_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            missing = sorted(REQUIRED_COLUMNS - set(reader.fieldnames or []))
            raise ValueError(f"papers.csv is missing columns: {missing}")
        papers_by_id = {}
        for row in reader:
            if any(row[column] is None for column in REQUIRED_COLUMNS):
                raise ValueError(f"papers.csv has missing fields on line {reader.line_num}")
            paper_id = row["paper_id"].strip()
            if not paper_id or paper_id in papers_by_id:
                raise ValueError(f"Empty or duplicated paper_id: {paper_id!r}")
            papers_by_id[paper_id] = row

    with ids_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "paper_id" not in reader.fieldnames:
            raise ValueError("embedding_ids.csv must contain the paper_id column")
        ids = [(row["paper_id"] or "").strip() for row in reader]

    vectors = np.load(vectors_path, allow_pickle=False)
    if not isinstance(vectors, np.ndarray):
        vectors.close()
        raise ValueError("embeddings.npy must contain a NumPy array")
    if vectors.ndim != 2 or vectors.shape[1] != 768 or vectors.dtype.kind not in "fiu":
        raise ValueError("embeddings.npy must contain a real numeric array with shape (N, 768)")
    if len(ids) != len(vectors) or len(ids) != len(set(ids)):
        raise ValueError("Embedding IDs are duplicated or do not match embeddings.npy")
    if set(ids) != set(papers_by_id):
        raise ValueError("Paper IDs and embedding IDs do not match")
    with np.errstate(over="ignore", invalid="ignore"):
        vectors = vectors.astype(np.float32, copy=False)
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be finite and fit in float32")

    papers = []
    for paper_id in ids:
        row = papers_by_id[paper_id]
        papers.append(
            {
                "paper_id": paper_id,
                "title": row["title"],
                "abstract": row["abstract"],
                "year": int(row["year"]) if row["year"] else None,
                "doi": row["doi"],
                "cited_by_count": int(float(row["cited_by_count"] or 0)),
                "authors": row["authors"],
                "primary_topic": row["primary_topic"],
            }
        )

    logger.info("Validated dataset: %d papers, embedding size %d", len(papers), vectors.shape[1])
    version = dataset_version((papers_path, ids_path, vectors_path))
    return papers, vectors, version


@app.get("/health")
def health() -> dict:
    """Report that Collector can accept requests."""
    return {"status": "ok"}


@app.get("/dataset")
def dataset_info() -> dict:
    """Return metadata for the validated source corpus."""
    try:
        papers, vectors, version = load_dataset()
        return {
            "status": "valid",
            "papers": len(papers),
            "embedding_dimension": int(vectors.shape[1]),
            "dataset_version": version,
            "source": str(DATA_DIR),
        }
    except (OSError, ValueError, EOFError, OverflowError, csv.Error) as error:
        logger.warning("Dataset validation failed: %s", type(error).__name__)
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/batches")
def get_batch(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict:
    """Return a slice of papers with aligned embeddings."""
    try:
        papers, vectors, version = load_dataset()
    except (OSError, ValueError, EOFError, OverflowError, csv.Error) as error:
        logger.warning("Batch dataset load failed: %s", type(error).__name__)
        raise HTTPException(status_code=422, detail=str(error)) from error

    end = min(offset + limit, len(papers))
    items = []
    for index in range(offset, end):
        items.append({**papers[index], "embedding": vectors[index].tolist()})
    logger.info("Returned batch offset=%d size=%d", offset, len(items))
    return {
        "items": items,
        "offset": offset,
        "next_offset": end,
        "total": len(papers),
        "dataset_version": version,
    }
