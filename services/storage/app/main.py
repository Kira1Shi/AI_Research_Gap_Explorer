import json
import logging
import os
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from secrets import token_hex
from time import perf_counter
from typing import Literal
from uuid import UUID

import psycopg
from psycopg_pool import ConnectionPool
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import AwareDatetime, BaseModel, Field

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
logging.basicConfig(level=LOG_LEVEL)
logger = logging.getLogger("storage")
logger.setLevel(LOG_LEVEL)
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://research:research@localhost:5432/research_explorer"
)


pool = ConnectionPool(DATABASE_URL, min_size=1, max_size=10, open=False)


def connect():
    """Borrow a managed connection from the database pool."""
    return pool.connection()


def init_database() -> None:
    """Create the tables and apply compatible schema changes."""
    statements = """
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS papers (
        paper_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        abstract TEXT NOT NULL DEFAULT '',
        year INTEGER,
        doi TEXT NOT NULL DEFAULT '',
        cited_by_count INTEGER NOT NULL DEFAULT 0,
        authors TEXT NOT NULL DEFAULT '',
        primary_topic TEXT NOT NULL DEFAULT '',
        embedding vector(768) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );

    CREATE TABLE IF NOT EXISTS dataset_state (
        singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
        dataset_version TEXT NOT NULL,
        paper_count INTEGER NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );
    ALTER TABLE dataset_state ADD COLUMN IF NOT EXISTS source_version TEXT;
    UPDATE dataset_state SET source_version = dataset_version WHERE source_version IS NULL;

    CREATE TABLE IF NOT EXISTS import_runs (
        run_id UUID PRIMARY KEY,
        operation TEXT NOT NULL,
        status TEXT NOT NULL,
        started_at TIMESTAMPTZ NOT NULL,
        finished_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        added INTEGER,
        error_status INTEGER
    );

    CREATE TABLE IF NOT EXISTS projection_runs (
        projection_id UUID PRIMARY KEY,
        dataset_version TEXT,
        algorithm TEXT NOT NULL,
        status TEXT NOT NULL,
        parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
        artifact_path TEXT,
        error TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        finished_at TIMESTAMPTZ
    );

    CREATE TABLE IF NOT EXISTS projection_points (
        projection_id UUID NOT NULL REFERENCES projection_runs(projection_id) ON DELETE CASCADE,
        paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
        x DOUBLE PRECISION NOT NULL,
        y DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (projection_id, paper_id)
    );

    CREATE TABLE IF NOT EXISTS models (
        model_id UUID PRIMARY KEY,
        dataset_version TEXT,
        algorithm TEXT NOT NULL,
        clusters INTEGER NOT NULL,
        status TEXT NOT NULL,
        parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
        metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
        artifact_path TEXT,
        error TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        finished_at TIMESTAMPTZ
    );

    ALTER TABLE models ADD COLUMN IF NOT EXISTS dataset_version TEXT;
    ALTER TABLE models ADD COLUMN IF NOT EXISTS llm_status TEXT;
    ALTER TABLE models ADD COLUMN IF NOT EXISTS llm_error TEXT;
    ALTER TABLE models ADD COLUMN IF NOT EXISTS llm_finished_at TIMESTAMPTZ;
    ALTER TABLE models ADD COLUMN IF NOT EXISTS llm_gap_limit INTEGER CHECK (llm_gap_limit BETWEEN 0 AND 20);
    ALTER TABLE projection_runs ADD COLUMN IF NOT EXISTS dataset_version TEXT;

    ALTER TABLE models ADD COLUMN IF NOT EXISTS revision INTEGER;
    ALTER TABLE models ADD COLUMN IF NOT EXISTS previous_model_id UUID
        REFERENCES models(model_id) ON DELETE SET NULL;
    WITH revisions AS (
        SELECT model_id, row_number() OVER history AS revision,
               lag(model_id) OVER history AS previous_model_id
        FROM models
        WHERE EXISTS (SELECT 1 FROM models WHERE revision IS NULL)
        WINDOW history AS (PARTITION BY algorithm ORDER BY created_at, model_id)
    )
    UPDATE models AS model
    SET revision = revisions.revision, previous_model_id = revisions.previous_model_id
    FROM revisions
    WHERE model.model_id = revisions.model_id AND model.revision IS NULL;
    ALTER TABLE models ALTER COLUMN revision SET NOT NULL;
    CREATE UNIQUE INDEX IF NOT EXISTS models_algorithm_revision_idx ON models(algorithm, revision);
    CREATE INDEX IF NOT EXISTS models_previous_model_idx ON models(previous_model_id);

    CREATE TABLE IF NOT EXISTS model_revision_counters (
        algorithm TEXT PRIMARY KEY,
        last_revision INTEGER NOT NULL
    );
    INSERT INTO model_revision_counters (algorithm, last_revision)
    SELECT algorithm, max(revision) FROM models GROUP BY algorithm
    ON CONFLICT (algorithm) DO NOTHING;

    CREATE TABLE IF NOT EXISTS cluster_assignments (
        model_id UUID NOT NULL REFERENCES models(model_id) ON DELETE CASCADE,
        paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
        cluster_id INTEGER NOT NULL,
        distance_to_centroid DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (model_id, paper_id)
    );

    CREATE TABLE IF NOT EXISTS topics (
        model_id UUID NOT NULL REFERENCES models(model_id) ON DELETE CASCADE,
        cluster_id INTEGER NOT NULL,
        name TEXT NOT NULL,
        keywords JSONB NOT NULL,
        size INTEGER NOT NULL,
        share DOUBLE PRECISION NOT NULL,
        average_year DOUBLE PRECISION,
        trend_slope DOUBLE PRECISION NOT NULL,
        trend_label TEXT NOT NULL,
        yearly_counts JSONB NOT NULL,
        representative_papers JSONB NOT NULL,
        top_cited_papers JSONB NOT NULL,
        PRIMARY KEY (model_id, cluster_id)
    );

    CREATE TABLE IF NOT EXISTS research_gaps (
        model_id UUID NOT NULL REFERENCES models(model_id) ON DELETE CASCADE,
        cluster_a INTEGER NOT NULL,
        cluster_b INTEGER NOT NULL,
        similarity DOUBLE PRECISION NOT NULL,
        bridge_count INTEGER NOT NULL,
        gap_score DOUBLE PRECISION NOT NULL,
        explanation TEXT NOT NULL,
        PRIMARY KEY (model_id, cluster_a, cluster_b)
    );

    ALTER TABLE topics ADD COLUMN IF NOT EXISTS description TEXT;
    ALTER TABLE research_gaps ADD COLUMN IF NOT EXISTS name TEXT;
    ALTER TABLE research_gaps ADD COLUMN IF NOT EXISTS description TEXT;
    ALTER TABLE research_gaps ADD COLUMN IF NOT EXISTS research_question TEXT;
    ALTER TABLE research_gaps ADD COLUMN IF NOT EXISTS relevance_score DOUBLE PRECISION;
    ALTER TABLE research_gaps ADD COLUMN IF NOT EXISTS final_score DOUBLE PRECISION;

    CREATE INDEX IF NOT EXISTS papers_year_idx ON papers(year);
    CREATE INDEX IF NOT EXISTS assignments_model_cluster_idx
        ON cluster_assignments(model_id, cluster_id);
    CREATE INDEX IF NOT EXISTS models_dataset_version_idx ON models(dataset_version);
    CREATE INDEX IF NOT EXISTS projection_runs_dataset_version_idx
        ON projection_runs(dataset_version);
    """
    with connect() as connection:
        connection.execute(statements)
    logger.info("Database schema is ready")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize the database pool and rotating log for Storage."""
    log_dir = Path(os.getenv("STORAGE_LOG_DIR", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_dir / "storage.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        pool.open()
        pool.wait()
        init_database()
        yield
    finally:
        pool.close()
        logger.removeHandler(handler)
        handler.close()


app = FastAPI(
    title="Research Gap Explorer — Storage", version="1.0.0", lifespan=lifespan
)


@app.middleware("http")
async def log_request(request: Request, call_next):
    """Log request timings and the number of affected records."""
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
                "request method=%s route=%s status=%d duration_ms=%.1f affected=%d",
                request.method, route, status_code, (perf_counter() - started) * 1000,
                getattr(request.state, "affected", 0),
            )


class Paper(BaseModel):
    paper_id: str
    title: str
    abstract: str = ""
    year: int | None = None
    doi: str = ""
    cited_by_count: int = 0
    authors: str = ""
    primary_topic: str = ""
    embedding: list[float] = Field(min_length=768, max_length=768)


class PaperBatch(BaseModel):
    items: list[Paper]


class ImportStart(BaseModel):
    run_id: UUID
    started_at: AwareDatetime


class SourceImport(ImportStart):
    added: int = Field(ge=0)


class ImportOutcome(ImportStart):
    operation: Literal["source_import", "openalex_import"]
    status: Literal["completed", "already_imported", "failed"]
    added: int | None = Field(default=None, ge=0)
    error_status: int | None = Field(default=None, ge=400, le=599)


class PaperAppend(BaseModel):
    items: list[Paper] = Field(min_length=1, max_length=25)
    import_run: ImportStart | None = None


class PaperIds(BaseModel):
    ids: list[str] = Field(max_length=100)


class DatasetState(BaseModel):
    dataset_version: str = Field(min_length=64, max_length=64)
    paper_count: int = Field(ge=0)
    import_run: SourceImport | None = None


class ModelCreate(BaseModel):
    model_id: str
    dataset_version: str
    algorithm: str = "MiniBatchKMeans"
    clusters: int = Field(ge=2, le=100)
    status: str = "running"
    parameters: dict = Field(default_factory=dict)


class ModelUpdate(BaseModel):
    status: Literal["running", "completed", "failed"]
    metrics: dict = Field(default_factory=dict)
    artifact_path: str | None = None
    error: str | None = None


class ProjectionRunCreate(BaseModel):
    projection_id: str
    dataset_version: str
    algorithm: Literal["pca", "umap", "truncated_svd", "gaussian_random_projection"]
    status: str = "running"
    parameters: dict = Field(default_factory=dict)


class ProjectionRunUpdate(BaseModel):
    status: Literal["running", "completed", "failed"]
    artifact_path: str | None = None
    error: str | None = None


class ProjectionPoint(BaseModel):
    paper_id: str
    x: float
    y: float


class ProjectionPointBatch(BaseModel):
    items: list[ProjectionPoint]


class ClusterAssignment(BaseModel):
    paper_id: str
    cluster_id: int
    distance_to_centroid: float


class ClusterAssignmentBatch(BaseModel):
    items: list[ClusterAssignment]


class Topic(BaseModel):
    cluster_id: int
    name: str
    description: str | None = None
    keywords: list[str]
    size: int
    share: float
    average_year: float | None = None
    trend_slope: float
    trend_label: str
    yearly_counts: dict[str, int]
    representative_papers: list[dict]
    top_cited_papers: list[dict]


class ResearchGap(BaseModel):
    cluster_a: int
    cluster_b: int
    similarity: float
    bridge_count: int
    gap_score: float
    explanation: str
    name: str | None = None
    description: str | None = None
    research_question: str | None = None
    relevance_score: float | None = Field(default=None, ge=0, le=1)
    final_score: float | None = Field(default=None, ge=0, le=1)


class AnalysisResults(BaseModel):
    topics: list[Topic]
    research_gaps: list[ResearchGap]
    llm_completed: bool = False
    replace_gaps: bool = True


class LlmAnalysisRequest(BaseModel):
    gap_limit: int = Field(default=5, strict=True, ge=0, le=20)


class LlmAnalysisError(BaseModel):
    error: str = Field(max_length=500)


def vector_literal(values: list[float]) -> str:
    """Serialize a numeric vector for PostgreSQL pgvector."""
    return "[" + ",".join(str(float(value)) for value in values) + "]"


@app.get("/health")
def health() -> dict:
    """Check that Storage can query PostgreSQL."""
    try:
        with connect() as connection:
            connection.execute("SELECT 1")
        return {"status": "ok"}
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail="Database is unavailable") from error


INSERT_PAPER = """
    INSERT INTO papers (
        paper_id, title, abstract, year, doi, cited_by_count,
        authors, primary_topic, embedding
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
"""


def paper_values(paper: Paper) -> tuple:
    """Order paper fields for insertion or update."""
    return (
        paper.paper_id, paper.title, paper.abstract, paper.year, paper.doi,
        paper.cited_by_count, paper.authors, paper.primary_topic, vector_literal(paper.embedding),
    )


def lock_dataset(connection):
    """Lock the metadata row while changing an initialized corpus."""
    return connection.execute(
        "SELECT dataset_version, paper_count FROM dataset_state WHERE singleton FOR UPDATE"
    ).fetchone()


def revise_dataset(connection) -> tuple[str, int]:
    """Update the corpus version and count after a data change."""
    version = token_hex(32)
    count = connection.execute(
        """
        UPDATE dataset_state
        SET dataset_version = %s, paper_count = (SELECT count(*) FROM papers), updated_at = now()
        WHERE singleton RETURNING paper_count
        """,
        (version,),
    ).fetchone()[0]
    return version, count


@app.post("/papers/batch")
def upsert_papers(batch: PaperBatch, request: Request) -> dict:
    """Insert or update papers in one transaction."""
    query = INSERT_PAPER + """
        ON CONFLICT (paper_id) DO UPDATE SET
            title = EXCLUDED.title,
            abstract = EXCLUDED.abstract,
            year = EXCLUDED.year,
            doi = EXCLUDED.doi,
            cited_by_count = EXCLUDED.cited_by_count,
            authors = EXCLUDED.authors,
            primary_topic = EXCLUDED.primary_topic,
            embedding = EXCLUDED.embedding
    """
    rows = [paper_values(item) for item in batch.items]
    try:
        with connect() as connection:
            existing = lock_dataset(connection)
            with connection.cursor() as cursor:
                cursor.executemany(query, rows)
            if existing and rows:
                revise_dataset(connection)
        request.state.affected = len(rows)
        logger.info("Upserted %d papers", len(rows))
        return {"saved": len(rows)}
    except psycopg.Error as error:
        logger.error("Cannot save paper batch: %s", type(error).__name__)
        raise HTTPException(status_code=500, detail="Cannot save paper batch") from error


@app.post("/papers/existing")
def existing_papers(request: PaperIds) -> dict:
    """Find the supplied IDs that already exist in Storage."""
    with connect() as connection:
        rows = connection.execute(
            "SELECT paper_id FROM papers WHERE paper_id = ANY(%s)", (request.ids,)
        ).fetchall()
    return {"ids": [row[0] for row in rows]}


def insert_import_outcome(connection, run: ImportOutcome) -> int:
    """Insert an import outcome once per run ID."""
    cursor = connection.execute(
        """
        INSERT INTO import_runs (run_id, operation, status, started_at, added, error_status)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (run_id) DO NOTHING
        """,
        (run.run_id, run.operation, run.status, run.started_at, run.added, run.error_status),
    )
    return cursor.rowcount


@app.post("/import-runs")
def record_import_outcome(run: ImportOutcome, request: Request) -> dict:
    """Save an import's final status and audit its row count."""
    with connect() as connection:
        saved = insert_import_outcome(connection, run)
    request.state.affected = saved
    return {"saved": saved}


@app.get("/history")
def list_history(limit: int = Query(default=30, ge=1, le=100)) -> dict:
    """Merge recent imports, clustering runs and projection runs."""
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT run_id, operation, status, started_at, finished_at,
                   added, algorithm, revision, error_status
            FROM (
                SELECT run_id::text, operation, status, started_at, finished_at,
                       added, NULL AS algorithm, NULL AS revision, error_status
                FROM import_runs
                UNION ALL
                SELECT model_id::text, 'training', status, created_at, finished_at,
                       NULL, algorithm, revision, NULL
                FROM models
                UNION ALL
                SELECT projection_id::text, 'projection', status, created_at, finished_at,
                       NULL, algorithm, NULL, NULL
                FROM projection_runs
            ) AS runs
            ORDER BY started_at DESC, run_id DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    keys = [
        "run_id", "operation", "status", "started_at", "finished_at",
        "added", "algorithm", "revision", "error_status",
    ]
    return {"items": [dict(zip(keys, row)) for row in rows]}


@app.post("/papers/append")
def append_papers(batch: PaperAppend, request: Request) -> dict:
    """Add unseen articles and update the corpus and import history atomically."""
    query = INSERT_PAPER + "ON CONFLICT (paper_id) DO NOTHING"
    try:
        with connect() as connection:
            state = lock_dataset(connection)
            if state is None:
                raise HTTPException(status_code=409, detail="Сначала импортируйте исходный корпус")
            version, count = state
            with connection.cursor() as cursor:
                cursor.executemany(query, [paper_values(item) for item in batch.items])
                added = cursor.rowcount
            if added:
                version, count = revise_dataset(connection)
            if batch.import_run:
                insert_import_outcome(
                    connection,
                    ImportOutcome(
                        **batch.import_run.model_dump(), operation="openalex_import",
                        status="completed", added=added,
                    ),
                )
        request.state.affected = added
        return {"added": added, "paper_count": count, "dataset_version": version}
    except psycopg.Error as error:
        logger.error("Cannot append papers: %s", type(error).__name__)
        raise HTTPException(status_code=500, detail="Не удалось сохранить новые статьи") from error


@app.post("/papers", status_code=201)
def create_paper(paper: Paper, request: Request) -> dict:
    """Save an individual publication through the paper upsert."""
    return upsert_papers(PaperBatch(items=[paper]), request)


@app.get("/papers/count")
def paper_count() -> dict:
    """Return the actual number of stored publications."""
    with connect() as connection:
        count = connection.execute("SELECT count(*) FROM papers").fetchone()[0]
    return {"count": count}


@app.get("/dataset")
def get_dataset_state() -> dict:
    """Return committed metadata about the current corpus."""
    with connect() as connection:
        row = connection.execute(
            "SELECT dataset_version, paper_count, updated_at, source_version FROM dataset_state WHERE singleton"
        ).fetchone()
    if row is None:
        return {"dataset_version": None, "paper_count": 0, "updated_at": None, "source_version": None}
    return dict(zip(["dataset_version", "paper_count", "updated_at", "source_version"], row))


@app.put("/dataset")
def save_dataset_state(state: DatasetState, request: Request) -> dict:
    """Validate the imported count and commit the source version."""
    with connect() as connection:
        lock_dataset(connection)
        actual_count = connection.execute("SELECT count(*) FROM papers").fetchone()[0]
        if actual_count != state.paper_count:
            raise HTTPException(status_code=409, detail="Imported paper count does not match Storage")
        connection.execute(
            """
            INSERT INTO dataset_state (singleton, dataset_version, paper_count, source_version)
            VALUES (TRUE, %s, %s, %s)
            ON CONFLICT (singleton) DO UPDATE SET
                dataset_version = EXCLUDED.dataset_version,
                paper_count = EXCLUDED.paper_count,
                source_version = EXCLUDED.source_version,
                updated_at = now()
            """,
            (state.dataset_version, state.paper_count, state.dataset_version),
        )
        if state.import_run:
            insert_import_outcome(
                connection,
                ImportOutcome(**state.import_run.model_dump(), operation="source_import", status="completed"),
            )
    request.state.affected = 1
    return {"dataset_version": state.dataset_version, "paper_count": state.paper_count}


@app.get("/paper")
def get_paper(paper_id: str = Query(...)) -> dict:
    """Retrieve the metadata of one article by ID."""
    query = """
        SELECT paper_id, title, abstract, year, doi, cited_by_count, authors, primary_topic
        FROM papers WHERE paper_id = %s
    """
    with connect() as connection:
        row = connection.execute(query, (paper_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    keys = ["paper_id", "title", "abstract", "year", "doi", "cited_by_count", "authors", "primary_topic"]
    return dict(zip(keys, row))


@app.put("/paper")
def replace_paper(paper: Paper, request: Request, paper_id: str = Query(...)) -> dict:
    """Replace an existing article and invalidate the corpus version."""
    if paper.paper_id != paper_id:
        raise HTTPException(status_code=422, detail="paper_id in query and body must match")
    with connect() as connection:
        existing = lock_dataset(connection)
        cursor = connection.execute(
            """
            UPDATE papers SET title = %s, abstract = %s, year = %s, doi = %s,
                cited_by_count = %s, authors = %s, primary_topic = %s, embedding = %s::vector
            WHERE paper_id = %s
            """,
            (*paper_values(paper)[1:], paper_id),
        )
        if not cursor.rowcount:
            raise HTTPException(status_code=404, detail="Paper not found")
        if existing:
            revise_dataset(connection)
    request.state.affected = cursor.rowcount
    return {"saved": cursor.rowcount}


@app.delete("/paper")
def delete_paper(request: Request, paper_id: str = Query(...)) -> dict:
    """Delete an article and update the corpus version."""
    with connect() as connection:
        existing = lock_dataset(connection)
        cursor = connection.execute("DELETE FROM papers WHERE paper_id = %s", (paper_id,))
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Paper not found")
        if existing:
            revise_dataset(connection)
    request.state.affected = cursor.rowcount
    return {"deleted": paper_id}


@app.get("/embeddings")
def get_embeddings() -> dict:
    """Read aligned paper metadata and embeddings from one database snapshot."""
    with connect() as connection:
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        state = connection.execute("SELECT dataset_version FROM dataset_state WHERE singleton").fetchone()
        rows = connection.execute(
            """
            SELECT paper_id, title, abstract, year, cited_by_count, embedding::text
            FROM papers ORDER BY paper_id
            """
        ).fetchall()
    return {
        "dataset_version": state[0] if state else None,
        "items": [
            {
                "paper_id": paper_id,
                "title": title,
                "abstract": abstract,
                "year": year,
                "cited_by_count": cited_by_count,
                "embedding": json.loads(embedding),
            }
            for paper_id, title, abstract, year, cited_by_count, embedding in rows
        ]
    }


@app.post("/projections", status_code=201)
def create_projection(projection: ProjectionRunCreate, request: Request) -> dict:
    """Record a queued projection before it is computed."""
    query = """
        INSERT INTO projection_runs (
            projection_id, dataset_version, algorithm, status, parameters
        ) VALUES (%s, %s, %s, %s, %s::jsonb)
    """
    try:
        with connect() as connection:
            connection.execute(
                query,
                (
                    projection.projection_id,
                    projection.dataset_version,
                    projection.algorithm,
                    projection.status,
                    json.dumps(projection.parameters),
                ),
            )
    except psycopg.errors.UniqueViolation as error:
        raise HTTPException(status_code=409, detail="Projection already exists") from error
    request.state.affected = 1
    return {"projection_id": projection.projection_id, "status": projection.status}


@app.patch("/projections/{projection_id}")
def update_projection(projection_id: str, update: ProjectionRunUpdate, request: Request) -> dict:
    """Update projection status and record its finish time."""
    query = """
        UPDATE projection_runs SET
            status = %s,
            artifact_path = %s,
            error = %s,
            finished_at = CASE WHEN %s IN ('completed', 'failed') THEN now() ELSE NULL END
        WHERE projection_id = %s
    """
    with connect() as connection:
        cursor = connection.execute(
            query,
            (update.status, update.artifact_path, update.error, update.status, projection_id),
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Projection not found")
    request.state.affected = cursor.rowcount
    return {"projection_id": projection_id, "status": update.status}


@app.get("/projections")
def list_projections() -> dict:
    """List projection records in reverse chronological order."""
    query = """
        SELECT projection_id::text, dataset_version, algorithm, status, parameters,
               artifact_path, error, created_at, finished_at
        FROM projection_runs ORDER BY created_at DESC
    """
    with connect() as connection:
        rows = connection.execute(query).fetchall()
    keys = [
        "projection_id", "dataset_version", "algorithm", "status", "parameters",
        "artifact_path", "error", "created_at", "finished_at"
    ]
    return {"items": [dict(zip(keys, row)) for row in rows]}


@app.get("/projections/{projection_id}")
def get_projection(projection_id: str) -> dict:
    """Return the stored metadata of a projection run."""
    query = """
        SELECT projection_id::text, dataset_version, algorithm, status, parameters,
               artifact_path, error, created_at, finished_at
        FROM projection_runs WHERE projection_id = %s
    """
    with connect() as connection:
        row = connection.execute(query, (projection_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Projection not found")
    keys = [
        "projection_id", "dataset_version", "algorithm", "status", "parameters",
        "artifact_path", "error", "created_at", "finished_at"
    ]
    return dict(zip(keys, row))


@app.delete("/projections/{projection_id}")
def delete_projection(projection_id: str, request: Request) -> dict:
    """Delete an inactive projection and its cascade-linked data."""
    with connect() as connection:
        cursor = connection.execute(
            "DELETE FROM projection_runs WHERE projection_id = %s AND status <> 'running'", (projection_id,)
        )
        if cursor.rowcount == 0:
            if connection.execute(
                "SELECT 1 FROM projection_runs WHERE projection_id = %s", (projection_id,)
            ).fetchone():
                raise HTTPException(status_code=409, detail="Дождитесь завершения построения проекции.")
            raise HTTPException(status_code=404, detail="Projection not found")
    request.state.affected = cursor.rowcount
    return {"deleted": projection_id}


@app.post("/projections/{projection_id}/points")
def save_projection_points(projection_id: str, batch: ProjectionPointBatch, request: Request) -> dict:
    """Insert or update the coordinates assigned to papers."""
    query = """
        INSERT INTO projection_points (projection_id, paper_id, x, y)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (projection_id, paper_id) DO UPDATE SET
            x = EXCLUDED.x,
            y = EXCLUDED.y
    """
    rows = [(projection_id, item.paper_id, item.x, item.y) for item in batch.items]
    try:
        with connect() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(query, rows)
    except psycopg.errors.ForeignKeyViolation as error:
        raise HTTPException(status_code=422, detail="Unknown projection or paper") from error
    request.state.affected = len(rows)
    return {"saved": len(rows)}


@app.post("/models", status_code=201)
def create_model(model: ModelCreate, request: Request) -> dict:
    """Allocate a revision and link it to the previous model of its algorithm."""
    query = """
        INSERT INTO models (
            model_id, dataset_version, algorithm, clusters, status, parameters,
            revision, previous_model_id
        ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s)
    """
    try:
        with connect() as connection:
            revision = connection.execute(
                """
                INSERT INTO model_revision_counters (algorithm, last_revision)
                VALUES (%s, 1)
                ON CONFLICT (algorithm) DO UPDATE
                SET last_revision = model_revision_counters.last_revision + 1
                RETURNING last_revision
                """,
                (model.algorithm,),
            ).fetchone()[0]
            previous = connection.execute(
                """
                SELECT model_id::text FROM models WHERE algorithm = %s
                ORDER BY revision DESC LIMIT 1 FOR KEY SHARE
                """,
                (model.algorithm,),
            ).fetchone()
            previous_id = previous[0] if previous else None
            connection.execute(
                query,
                (
                    model.model_id,
                    model.dataset_version,
                    model.algorithm,
                    model.clusters,
                    model.status,
                    json.dumps(model.parameters),
                    revision,
                    previous_id,
                ),
            )
    except psycopg.errors.UniqueViolation as error:
        raise HTTPException(status_code=409, detail="Model already exists") from error
    request.state.affected = 1
    return {
        "model_id": model.model_id, "status": model.status,
        "revision": revision, "previous_model_id": previous_id,
    }


@app.patch("/models/{model_id}")
def update_model(model_id: str, update: ModelUpdate, request: Request) -> dict:
    """Save clustering status, metrics and artifact location."""
    query = """
        UPDATE models SET
            status = %s,
            metrics = %s::jsonb,
            artifact_path = %s,
            error = %s,
            finished_at = CASE WHEN %s IN ('completed', 'failed') THEN now() ELSE NULL END
        WHERE model_id = %s
    """
    with connect() as connection:
        cursor = connection.execute(
            query,
            (
                update.status,
                json.dumps(update.metrics),
                update.artifact_path,
                update.error,
                update.status,
                model_id,
            ),
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Model not found")
    request.state.affected = cursor.rowcount
    return {"model_id": model_id, "status": update.status}


@app.get("/models")
def list_models() -> dict:
    """List model revisions with their training and analysis states."""
    query = """
        SELECT model_id::text, dataset_version, algorithm, clusters, status,
               parameters, metrics, artifact_path, error, created_at, finished_at,
               revision, previous_model_id::text, llm_status, llm_error, llm_finished_at, llm_gap_limit
        FROM models ORDER BY created_at DESC
    """
    with connect() as connection:
        rows = connection.execute(query).fetchall()
    keys = [
        "model_id", "dataset_version", "algorithm", "clusters", "status",
        "parameters", "metrics", "artifact_path", "error", "created_at", "finished_at",
        "revision", "previous_model_id", "llm_status", "llm_error", "llm_finished_at", "llm_gap_limit",
    ]
    return {"items": [dict(zip(keys, row)) for row in rows]}


@app.get("/models/{model_id}")
def get_model(model_id: str) -> dict:
    """Look up one model revision with its metadata."""
    query = """
        SELECT model_id::text, dataset_version, algorithm, clusters, status,
               parameters, metrics, artifact_path, error, created_at, finished_at,
               revision, previous_model_id::text, llm_status, llm_error, llm_finished_at, llm_gap_limit
        FROM models WHERE model_id = %s
    """
    with connect() as connection:
        row = connection.execute(query, (model_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Model not found")
    keys = [
        "model_id", "dataset_version", "algorithm", "clusters", "status",
        "parameters", "metrics", "artifact_path", "error", "created_at", "finished_at",
        "revision", "previous_model_id", "llm_status", "llm_error", "llm_finished_at", "llm_gap_limit",
    ]
    return dict(zip(keys, row))


@app.delete("/models/{model_id}")
def delete_model(model_id: str, request: Request) -> dict:
    """Delete a model after its training and Qwen analysis have stopped."""
    with connect() as connection:
        cursor = connection.execute(
            "DELETE FROM models WHERE model_id = %s AND status <> 'running' AND llm_status IS DISTINCT FROM 'running'",
            (model_id,),
        )
        if cursor.rowcount == 0:
            if connection.execute("SELECT 1 FROM models WHERE model_id = %s", (model_id,)).fetchone():
                raise HTTPException(status_code=409, detail="Дождитесь завершения обучения или анализа модели.")
            raise HTTPException(status_code=404, detail="Model not found")
    request.state.affected = cursor.rowcount
    return {"deleted": model_id}


@app.post("/models/{model_id}/assignments")
def save_assignments(model_id: str, batch: ClusterAssignmentBatch, request: Request) -> dict:
    """Persist paper labels and distances for a model."""
    query = """
        INSERT INTO cluster_assignments (
            model_id, paper_id, cluster_id, distance_to_centroid
        ) VALUES (%s, %s, %s, %s)
        ON CONFLICT (model_id, paper_id) DO UPDATE SET
            cluster_id = EXCLUDED.cluster_id,
            distance_to_centroid = EXCLUDED.distance_to_centroid
    """
    rows = [
        (model_id, item.paper_id, item.cluster_id, item.distance_to_centroid)
        for item in batch.items
    ]
    try:
        with connect() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(query, rows)
    except psycopg.errors.ForeignKeyViolation as error:
        raise HTTPException(status_code=422, detail="Unknown model or paper") from error
    request.state.affected = len(rows)
    return {"saved": len(rows)}


@app.get("/models/{model_id}/assignments")
def get_assignments(model_id: str) -> dict:
    """Read the clustering assignments needed for evidence reconstruction."""
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT paper_id, cluster_id, distance_to_centroid
            FROM cluster_assignments WHERE model_id = %s
            """,
            (model_id,),
        ).fetchall()
    return {"items": [
        {"paper_id": paper_id, "cluster_id": label, "distance_to_centroid": distance}
        for paper_id, label, distance in rows
    ]}


@app.post("/models/{model_id}/llm-analysis", status_code=202)
def start_llm_analysis(model_id: str, request: Request, settings: LlmAnalysisRequest | None = None) -> dict:
    """Reserve one active Qwen run per completed model."""
    settings = settings or LlmAnalysisRequest()
    with connect() as connection:
        cursor = connection.execute(
            """
            UPDATE models SET llm_status = 'running', llm_error = NULL, llm_gap_limit = %s
            WHERE model_id = %s AND status = 'completed'
            AND llm_status IS DISTINCT FROM 'running'
            """,
            (settings.gap_limit, model_id),
        )
        if not cursor.rowcount:
            raise HTTPException(status_code=409, detail="Анализ уже выполняется или модель недоступна.")
    request.state.affected = cursor.rowcount
    return {"status": "running", "gap_limit": settings.gap_limit}


@app.patch("/models/{model_id}/llm-analysis")
def fail_llm_analysis(model_id: str, failure: LlmAnalysisError, request: Request) -> dict:
    """Mark a pending or running Qwen analysis as failed."""
    with connect() as connection:
        cursor = connection.execute(
            "UPDATE models SET llm_status = 'failed', llm_error = %s WHERE model_id = %s AND llm_status = 'running'",
            (failure.error, model_id),
        )
    request.state.affected = cursor.rowcount
    return {"status": "failed"}


@app.post("/models/{model_id}/analysis")
def save_analysis(model_id: str, analysis: AnalysisResults, request: Request) -> dict:
    """Replace topic and gap data and publish successful Qwen output atomically."""
    topic_query = """
        INSERT INTO topics (
            model_id, cluster_id, name, keywords, size, share, average_year,
            trend_slope, trend_label, yearly_counts, representative_papers,
            top_cited_papers, description
        ) VALUES (
            %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s,
            %s::jsonb, %s::jsonb, %s::jsonb, %s
        )
    """
    gap_query = """
        INSERT INTO research_gaps (
            model_id, cluster_a, cluster_b, similarity, bridge_count,
            gap_score, explanation, name, description, research_question, relevance_score, final_score
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    topic_rows = [
        (
            model_id,
            item.cluster_id,
            item.name,
            json.dumps(item.keywords),
            item.size,
            item.share,
            item.average_year,
            item.trend_slope,
            item.trend_label,
            json.dumps(item.yearly_counts),
            json.dumps(item.representative_papers),
            json.dumps(item.top_cited_papers),
            item.description,
        )
        for item in analysis.topics
    ]
    gap_rows = [
        (
            model_id,
            item.cluster_a,
            item.cluster_b,
            item.similarity,
            item.bridge_count,
            item.gap_score,
            item.explanation,
            item.name,
            item.description,
            item.research_question,
            item.relevance_score,
            item.final_score,
        )
        for item in (analysis.research_gaps if analysis.replace_gaps else [])
    ]
    try:
        with connect() as connection:
            if analysis.llm_completed:
                metrics = {"topics": len(topic_rows)}
                if analysis.replace_gaps:
                    metrics["research_gap_candidates"] = len(gap_rows)
                changed = connection.execute(
                    """
                    UPDATE models SET llm_status = 'completed', llm_error = NULL, llm_finished_at = now(),
                        metrics = metrics || %s::jsonb
                    WHERE model_id = %s AND llm_status = 'running'
                    """,
                    (json.dumps(metrics), model_id),
                ).rowcount
                if not changed:
                    raise HTTPException(status_code=409, detail="Нет активного анализа Qwen3.")
            removed_topics = connection.execute("DELETE FROM topics WHERE model_id = %s", (model_id,)).rowcount
            removed_gaps = 0
            with connection.cursor() as cursor:
                cursor.executemany(topic_query, topic_rows)
                if analysis.replace_gaps:
                    removed_gaps = connection.execute("DELETE FROM research_gaps WHERE model_id = %s", (model_id,)).rowcount
                    cursor.executemany(gap_query, gap_rows)
    except psycopg.errors.ForeignKeyViolation as error:
        raise HTTPException(status_code=404, detail="Model not found") from error
    request.state.affected = removed_topics + removed_gaps + len(topic_rows) + len(gap_rows)
    return {"topics": len(topic_rows), "research_gaps": len(gap_rows)}


def require_published_analysis(connection, model_id: str) -> str | None:
    """Authorize results only when the latest Qwen analysis succeeded."""
    model = connection.execute(
        "SELECT status, llm_status, llm_finished_at, dataset_version FROM models WHERE model_id = %s FOR SHARE",
        (model_id,),
    ).fetchone()
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    status, llm_status, llm_finished_at, version = model
    if status != "completed" or llm_status != "completed" or llm_finished_at is None:
        raise HTTPException(status_code=409, detail="Результаты доступны после успешного анализа Qwen3.")
    return version


@app.get("/models/{model_id}/topics")
def get_topics(model_id: str) -> dict:
    """Read the published topics and their supporting statistics."""
    query = """
        SELECT cluster_id, name, keywords, size, share, average_year,
               trend_slope, trend_label, yearly_counts,
               representative_papers, top_cited_papers, description
        FROM topics WHERE model_id = %s ORDER BY cluster_id
    """
    with connect() as connection:
        require_published_analysis(connection, model_id)
        rows = connection.execute(query, (model_id,)).fetchall()
    keys = [
        "cluster_id", "name", "keywords", "size", "share", "average_year",
        "trend_slope", "trend_label", "yearly_counts",
        "representative_papers", "top_cited_papers", "description"
    ]
    return {"items": [dict(zip(keys, row)) for row in rows]}


@app.get("/models/{model_id}/research-gaps")
def get_research_gaps(model_id: str) -> dict:
    """Read published gaps that were reviewed by Qwen3."""
    query = """
        SELECT g.cluster_a, a.name, g.cluster_b, b.name, g.similarity,
               g.bridge_count, g.gap_score, g.explanation, g.name, g.description,
               g.research_question, g.relevance_score,
               COALESCE(g.final_score, g.gap_score) AS final_score
        FROM research_gaps g
        JOIN topics a ON a.model_id = g.model_id AND a.cluster_id = g.cluster_a
        JOIN topics b ON b.model_id = g.model_id AND b.cluster_id = g.cluster_b
        WHERE g.model_id = %s AND g.relevance_score IS NOT NULL
        ORDER BY final_score DESC, g.cluster_a, g.cluster_b
    """
    with connect() as connection:
        require_published_analysis(connection, model_id)
        rows = connection.execute(query, (model_id,)).fetchall()
    keys = [
        "cluster_a", "topic_a", "cluster_b", "topic_b", "similarity",
        "bridge_count", "gap_score", "explanation", "name", "description",
        "research_question", "relevance_score", "final_score"
    ]
    return {"items": [dict(zip(keys, row)) for row in rows]}


@app.get("/models/{model_id}/map")
def get_map(
    model_id: str,
    projection_id: str,
    year_from: int | None = None,
    year_to: int | None = None,
    clusters: str | None = Query(default=None, description="Comma-separated cluster IDs"),
) -> dict:
    """Join compatible assignments, topic labels and projection points."""
    conditions = ["ca.model_id = %s"]
    parameters: list = [model_id]
    if year_from is not None:
        conditions.append("p.year >= %s")
        parameters.append(year_from)
    if year_to is not None:
        conditions.append("p.year <= %s")
        parameters.append(year_to)
    if clusters:
        try:
            cluster_ids = [int(value) for value in clusters.split(",")]
        except ValueError as error:
            raise HTTPException(status_code=422, detail="Invalid cluster list") from error
        conditions.append("ca.cluster_id = ANY(%s::int[])")
        parameters.append(cluster_ids)

    query = f"""
        SELECT p.paper_id, p.title, p.year, p.authors, p.primary_topic,
               p.cited_by_count, ca.cluster_id,
               COALESCE(t.name, 'Cluster ' || ca.cluster_id::text) AS topic_name,
               pp.x, pp.y,
               ca.distance_to_centroid
        FROM cluster_assignments ca
        JOIN projection_points pp
          ON pp.projection_id = %s::uuid AND pp.paper_id = ca.paper_id
        JOIN papers p ON p.paper_id = ca.paper_id
        LEFT JOIN topics t ON t.model_id = ca.model_id AND t.cluster_id = ca.cluster_id
        WHERE {' AND '.join(conditions)}
        ORDER BY p.paper_id
    """
    parameters.insert(0, projection_id)
    with connect() as connection:
        version = require_published_analysis(connection, model_id)
        current = connection.execute(
            "SELECT dataset_version FROM dataset_state WHERE singleton FOR SHARE"
        ).fetchone()
        if current is None or version != current[0]:
            raise HTTPException(status_code=409, detail="Модель построена для другой версии корпуса.")
        projection = connection.execute(
            "SELECT dataset_version FROM projection_runs WHERE projection_id = %s",
            (projection_id,),
        ).fetchone()
        if projection is None:
            raise HTTPException(status_code=404, detail="Projection not found")
        if version is None or version != projection[0]:
            raise HTTPException(
                status_code=409,
                detail="Model and projection were built from different dataset versions",
            )
        rows = connection.execute(query, parameters).fetchall()
    keys = [
        "paper_id", "title", "year", "authors", "primary_topic",
        "cited_by_count", "cluster_id", "topic_name", "x", "y",
        "distance_to_centroid"
    ]
    return {"items": [dict(zip(keys, row)) for row in rows], "count": len(rows)}
