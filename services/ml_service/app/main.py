import logging
import os
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

import httpx
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.cluster import BisectingKMeans, KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize
from sklearn.random_projection import GaussianRandomProjection

from .embeddings import router as embeddings_router
from .llm_client import GAP_PROMPT, TOPIC_PROMPT, GapResponse, OllamaClient, TopicResponse

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("ml-service")

STORAGE_URL = os.getenv("STORAGE_URL", "http://localhost:18002").rstrip("/")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
HTTP_TIMEOUT = httpx.Timeout(300.0, connect=10.0)

client: httpx.Client | None = None
job_queue: queue.Queue[tuple[str, str, dict] | None] = queue.Queue()
queued_jobs: set[tuple[str, str]] = set()
queue_lock = threading.Lock()


def enqueue_job(kind: str, job_id: str, settings: dict) -> None:
    """Add a job to the single-worker queue."""
    if kind == "llm":
        # Storage permits only one pending analysis per model.
        job_queue.put((kind, job_id, settings))
        return
    key = (kind, job_id)
    with queue_lock:
        if key in queued_jobs:
            return
        queued_jobs.add(key)
    job_queue.put((kind, job_id, settings))


def worker_loop() -> None:
    """Process queued clustering, projection and Qwen jobs in order."""
    while True:
        job = job_queue.get()
        if job is None:
            job_queue.task_done()
            return
        kind, job_id, values = job
        try:
            if kind == "projection":
                build_projection(job_id, ProjectionRequest(**values))
            elif kind == "llm":
                run_llm_analysis(job_id, values["gap_limit"])
            else:
                train_model(job_id, TrainRequest(**values))
        finally:
            with queue_lock:
                queued_jobs.discard((kind, job_id))
            job_queue.task_done()


def recover_jobs() -> None:
    """Restore persisted jobs left unfinished by a service restart."""
    for projection in request_json("GET", "/projections")["items"]:
        if projection["status"] == "running":
            enqueue_job("projection", projection["projection_id"], projection["parameters"])
    for model in request_json("GET", "/models")["items"]:
        if model["status"] == "running":
            enqueue_job("model", model["model_id"], model["parameters"])
        elif model.get("llm_status") == "running":
            # Jobs submitted before the limit was configurable processed all 20 pairs.
            gap_limit = model.get("llm_gap_limit")
            enqueue_job("llm", model["model_id"], {"gap_limit": 20 if gap_limit is None else gap_limit})


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Manage the ML HTTP client and background worker lifecycle."""
    global client
    client = httpx.Client(timeout=HTTP_TIMEOUT)
    worker = threading.Thread(target=worker_loop, name="ml-worker", daemon=True)
    worker.start()
    try:
        recover_jobs()
        yield
    finally:
        job_queue.put(None)
        worker.join(timeout=5)
        client.close()
        client = None


app = FastAPI(
    title="Research Gap Explorer — ML Service",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(embeddings_router)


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


CLUSTERER_NAMES = {
    "kmeans": "KMeans",
    "minibatch_kmeans": "MiniBatchKMeans",
    "bisecting_kmeans": "BisectingKMeans",
    "gaussian_mixture": "GaussianMixture",
}


def request_json(method: str, path: str, **kwargs) -> dict:
    """Call the Storage API and parse its JSON response."""
    if client is None:
        raise RuntimeError("HTTP client is not ready")
    response = client.request(method, f"{STORAGE_URL}{path}", **kwargs)
    response.raise_for_status()
    return response.json()


def delete_artifact(path: str | None) -> None:
    """Remove a model file only if it belongs to the artifact directory."""
    if not path:
        return
    artifact = Path(path).resolve()
    model_root = MODEL_DIR.resolve()
    if artifact.is_relative_to(model_root) and artifact.is_file():
        artifact.unlink()


def load_job_embeddings(record_path: str) -> list[dict]:
    """Read the corpus and verify the job's dataset version."""
    record = request_json("GET", record_path)
    dataset = request_json("GET", "/embeddings")
    if not dataset["dataset_version"] or record["dataset_version"] != dataset["dataset_version"]:
        raise ValueError("Dataset version changed before the job started")
    return dataset["items"]


def select_keywords(terms: np.ndarray, scores: np.ndarray, limit: int = 12) -> list[str]:
    """Choose high-scoring TF-IDF terms with limited overlap."""
    selected = []
    for index in scores.argsort()[::-1]:
        term = str(terms[index])
        words = set(term.split())
        if scores[index] <= 0:
            break
        if any(words <= set(existing.split()) or set(existing.split()) <= words for existing in selected):
            continue
        selected.append(term)
        if len(selected) == limit:
            break
    return selected


def evidence_snippet(value: str, limit: int) -> str:
    """Normalize whitespace and cap the length of source text."""
    return " ".join(value.split())[:limit]


def paper_evidence(paper: dict) -> dict:
    """Extract compact title and abstract excerpts for Qwen3."""
    return {
        "title": evidence_snippet(paper["title"], 140),
        "abstract": evidence_snippet(paper.get("abstract") or "", 200),
    }


def representative_indices(indices: np.ndarray, distances: np.ndarray, vectors: np.ndarray) -> list[int]:
    """Select nearest papers and semantically diverse examples."""
    ordered = indices[np.argsort(distances[indices], kind="stable")]
    selected = ordered[:10].tolist()
    remaining = ordered[10:]
    if len(remaining):
        # Pick papers with the least similarity to their closest already selected example.
        nearest_similarity = (vectors[remaining] @ vectors[selected].T).max(axis=1)
        for _ in range(min(5, len(remaining))):
            index = int(np.argmin(nearest_similarity))
            if nearest_similarity[index] >= 1 - 1e-6:
                break
            chosen = int(remaining[index])
            selected.append(chosen)
            nearest_similarity = np.maximum(nearest_similarity, vectors[remaining] @ vectors[chosen])
            nearest_similarity[index] = np.inf
    return selected


def build_topics(
    data: list[dict], labels: np.ndarray, distances: np.ndarray, clusters: int,
    vectors: np.ndarray,
) -> list[dict]:
    """Compute topics, keywords, trends and representative papers."""
    cluster_indices = [np.flatnonzero(labels == cluster_id) for cluster_id in range(clusters)]
    documents = [
        " ".join(
            [
                f"{item['title']} {item['abstract']}"
                for item, label in zip(data, labels)
                if label == cluster_id
            ]
        ) or f"cluster {cluster_id}"
        for cluster_id in range(clusters)
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )
    term_scores = vectorizer.fit_transform(documents).toarray()
    terms = vectorizer.get_feature_names_out()
    all_years = [int(item["year"]) for item in data if item.get("year") is not None]
    year_range = list(range(min(all_years), max(all_years) + 1)) if all_years else []

    topics = []
    for cluster_id in range(clusters):
        indices = cluster_indices[cluster_id]
        keywords = select_keywords(terms, term_scores[cluster_id])
        name = " / ".join(term.title() for term in keywords[:3]) or f"Cluster {cluster_id}"
        description = f"Ключевые термины: {', '.join(keywords)}." if len(indices) and keywords else None
        representatives = representative_indices(indices, distances, vectors)
        cluster_years = np.asarray(
            [data[index]["year"] for index in indices if data[index].get("year") is not None],
            dtype=np.int32,
        )
        if len(cluster_years):
            unique_years, unique_counts = np.unique(cluster_years, return_counts=True)
            counts_by_year = dict(zip(unique_years.tolist(), unique_counts.tolist()))
        else:
            counts_by_year = {}
        yearly_counts = {str(year): counts_by_year.get(year, 0) for year in year_range}
        counts = list(yearly_counts.values())
        slope = float(np.polyfit(year_range, counts, 1)[0]) if len(year_range) > 1 else 0.0
        trend_label = "растёт" if slope > 0.5 else "снижается" if slope < -0.5 else "стабильна"

        citations = np.asarray(
            [int(data[index].get("cited_by_count") or 0) for index in indices]
        )
        top_cited = indices[np.argsort(citations)[-3:][::-1]] if len(indices) else indices

        def paper_summary(index: int) -> dict:
            """Build a short record for a representative or cited paper."""
            return {
                "paper_id": data[index]["paper_id"],
                "title": data[index]["title"],
                "year": data[index].get("year"),
                "cited_by_count": int(data[index].get("cited_by_count") or 0),
            }

        topics.append(
            {
                "cluster_id": cluster_id,
                "name": name,
                "description": description,
                "keywords": keywords,
                "size": int(len(indices)),
                "share": float(len(indices) / len(data)),
                "average_year": float(np.mean(cluster_years)) if len(cluster_years) else None,
                "trend_slope": slope,
                "trend_label": trend_label,
                "yearly_counts": yearly_counts,
                "representative_papers": [paper_summary(int(index)) for index in representatives],
                "top_cited_papers": [paper_summary(int(index)) for index in top_cited],
            }
        )
    return topics


def build_research_gaps(
    vectors: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    topics: list[dict],
    data: list[dict],
) -> list[dict]:
    """Rank neighboring clusters and select papers close to both centers."""
    centers = normalize(centers)
    similarities = vectors @ centers.T
    center_similarities = centers @ centers.T
    neighbor_count = min(5, len(topics) - 1)
    candidate_pairs = set()
    for cluster_id in range(len(topics)):
        nearest = np.argsort(center_similarities[cluster_id])[::-1]
        added = 0
        for neighbor in nearest:
            if neighbor == cluster_id:
                continue
            candidate_pairs.add(tuple(sorted((cluster_id, int(neighbor)))))
            added += 1
            if added >= neighbor_count:
                break
    # The median similarity of each cluster's own papers calibrates absolute closeness.
    closeness = {}
    for cluster_id, topic in enumerate(topics):
        if topic["size"]:
            closeness[cluster_id] = max(0.50, float(np.median(similarities[labels == cluster_id, cluster_id])))

    candidates = []
    for cluster_a, cluster_b in sorted(candidate_pairs):
        size_a = topics[cluster_a]["size"]
        size_b = topics[cluster_b]["size"]
        if not size_a or not size_b:
            continue

        similarity = float(np.clip(center_similarities[cluster_a, cluster_b], 0.0, 1.0))
        similarity_a, similarity_b = similarities[:, cluster_a], similarities[:, cluster_b]
        bridges = np.flatnonzero(
            (similarity_a >= closeness[cluster_a])
            & (similarity_b >= closeness[cluster_b])
            & (np.abs(similarity_a - similarity_b) <= 0.05)
        )
        bridge_count = len(bridges)
        bridge_ratio = min(1.0, bridge_count / min(size_a, size_b))
        reliability = min(1.0, min(size_a, size_b) / 20)
        gap_score = similarity * (1 - bridge_ratio) * reliability
        gap = {
            "cluster_a": cluster_a,
            "cluster_b": cluster_b,
            "similarity": similarity,
            "bridge_count": bridge_count,
            "gap_score": float(gap_score),
            "final_score": float(gap_score),
            "explanation": (
                f"Темы семантически близки ({similarity:.2f}), "
                f"но пограничных публикаций найдено {bridge_count}."
            ),
        }
        candidates.append((gap, bridges))
    top_pairs = sorted(candidates, key=lambda entry: entry[0]["gap_score"], reverse=True)[:20]
    return [
        {
            "gap": gap,
            "papers": [
                paper_evidence(data[index]) for index in bridges[
                    np.argsort(-np.minimum(
                        similarities[bridges, gap["cluster_a"]],
                        similarities[bridges, gap["cluster_b"]],
                    ), kind="stable")[:5]
                ]
            ],
        }
        for gap, bridges in top_pairs
    ]


def prepare_analysis(data, labels, distances, centers, vectors) -> dict:
    """Build the numeric results and compact snapshot for later Qwen analysis."""
    topics = build_topics(data, labels, distances, len(centers), vectors)
    by_id = {paper["paper_id"]: paper for paper in data}
    return {
        "topics": topics,
        "topic_papers": {
            topic["cluster_id"]: [paper_evidence(by_id[item["paper_id"]]) for item in topic["representative_papers"]]
            for topic in topics
        },
        "candidates": build_research_gaps(vectors, labels, centers, topics, data),
    }


def refine_analysis(evidence: dict, llm: OllamaClient, gap_limit: int = 20) -> dict:
    """Use Qwen3 to label topics and review the requested candidate pairs."""
    topics = [topic.copy() for topic in evidence["topics"]]
    papers = evidence["topic_papers"]
    valid_responses = 0
    for topic in topics:
        examples = papers[topic["cluster_id"]]
        if examples:
            refined = llm.generate(TOPIC_PROMPT, {
                "keywords": [evidence_snippet(term, 60) for term in topic["keywords"]],
                "papers": examples,
            }, TopicResponse)
            if refined is None:
                raise ValueError(f"Qwen3 не завершила анализ тематики №{topic['cluster_id'] + 1}.")
            topic.update(refined.model_dump())
            valid_responses += 1

    def topic_evidence(topic: dict) -> dict:
        """Format one topic and its representative papers for pair analysis."""
        return {
            "name": evidence_snippet(topic["name"], 160),
            "description": evidence_snippet(topic.get("description") or "", 480),
            "keywords": [evidence_snippet(term, 60) for term in topic["keywords"]],
            "papers": papers[topic["cluster_id"]][:5],
        }

    gaps = []
    for entry in evidence["candidates"][:gap_limit]:
        gap = entry["gap"].copy()
        cluster_a, cluster_b = gap["cluster_a"], gap["cluster_b"]
        refined = llm.generate(
            GAP_PROMPT,
            {
                "topic_a": topic_evidence(topics[cluster_a]),
                "topic_b": topic_evidence(topics[cluster_b]),
                "bridge_papers": entry["papers"],
            },
            GapResponse,
        )
        if refined is None:
            raise ValueError(f"Qwen3 не завершила анализ пары кластеров №{cluster_a + 1} и №{cluster_b + 1}.")
        valid_responses += 1
        if not refined.is_relevant:
            continue
        gap.update(refined.model_dump(exclude={"is_relevant"}))
        gap["final_score"] = gap["gap_score"] * refined.relevance_score
        gaps.append(gap)
    if not llm.enabled or not valid_responses:
        raise ValueError("Ollama недоступна или не вернула корректный результат.")
    return {"topics": topics, "research_gaps": sorted(gaps, key=lambda item: item["final_score"], reverse=True)}


def clustering_metrics(vectors: np.ndarray, labels: np.ndarray, inertia: float) -> dict:
    """Calculate benchmark metrics for the fitted assignments."""
    unique_labels = np.unique(labels)
    metrics = {
        "papers": len(vectors),
        "inertia": float(inertia),
        "silhouette_score": None,
        "davies_bouldin_index": None,
        "calinski_harabasz_index": None,
    }
    if 1 < len(unique_labels) < len(vectors):
        metrics["silhouette_score"] = float(
            silhouette_score(
                vectors,
                labels,
                sample_size=min(2000, len(vectors)),
                random_state=42,
            )
        )
        metrics["davies_bouldin_index"] = float(davies_bouldin_score(vectors, labels))
        metrics["calinski_harabasz_index"] = float(calinski_harabasz_score(vectors, labels))
    return metrics


def build_projection(projection_id: str, settings: ProjectionRequest) -> None:
    """Compute and persist a two-dimensional projection."""
    try:
        data = load_job_embeddings(f"/projections/{projection_id}")
        if len(data) < 2:
            raise ValueError("Import at least two papers before building a projection")
        vectors = normalize(
            np.asarray([item["embedding"] for item in data], dtype=np.float32)
        )

        if settings.algorithm == "umap":
            from umap import UMAP

            projector = UMAP(
                n_components=2,
                n_neighbors=settings.n_neighbors,
                min_dist=settings.min_dist,
                metric=settings.metric,
                random_state=settings.random_state,
            )
        elif settings.algorithm == "truncated_svd":
            projector = TruncatedSVD(n_components=2, random_state=settings.random_state)
        elif settings.algorithm == "gaussian_random_projection":
            projector = GaussianRandomProjection(n_components=2, random_state=settings.random_state)
        else:
            projector = PCA(
                n_components=2,
                whiten=settings.whiten,
                random_state=settings.random_state,
            )
        coordinates = projector.fit_transform(vectors)

        points = [
            {
                "paper_id": item["paper_id"],
                "x": float(coordinates[index, 0]),
                "y": float(coordinates[index, 1]),
            }
            for index, item in enumerate(data)
        ]
        for start in range(0, len(points), 500):
            request_json(
                "POST",
                f"/projections/{projection_id}/points",
                json={"items": points[start : start + 500]},
            )

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        artifact_path = MODEL_DIR / f"projection-{projection_id}.joblib"
        joblib.dump({"projector": projector, "settings": settings.model_dump()}, artifact_path)
        request_json(
            "PATCH",
            f"/projections/{projection_id}",
            json={"status": "completed", "artifact_path": str(artifact_path)},
        )
        logger.info("Projection %s completed", projection_id)
    except Exception as error:
        logger.exception("Projection %s failed", projection_id)
        try:
            request_json(
                "PATCH",
                f"/projections/{projection_id}",
                json={"status": "failed", "error": str(error)},
            )
        except Exception:
            logger.exception("Could not save failed projection status for %s", projection_id)


def assigned_distances(clusterer, vectors: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Measure each vector's distance to its assigned centroid."""
    if isinstance(clusterer, GaussianMixture):
        return np.linalg.norm(vectors - clusterer.means_[labels], axis=1)
    return clusterer.transform(vectors)[np.arange(len(vectors)), labels]


def train_model(model_id: str, settings: TrainRequest) -> None:
    """Fit the selected clusterer and save the evidence snapshot."""
    try:
        data = load_job_embeddings(f"/models/{model_id}")
        if len(data) < settings.clusters:
            raise ValueError(
                f"Need at least {settings.clusters} papers, but Storage has {len(data)}"
            )

        paper_ids = [item["paper_id"] for item in data]
        vectors = np.asarray([item["embedding"] for item in data], dtype=np.float32)
        vectors = normalize(vectors)

        options = {
            "random_state": settings.random_state,
            "n_init": settings.n_init,
            "max_iter": settings.max_iter,
        }
        if settings.algorithm == "gaussian_mixture":
            clusterer = GaussianMixture(n_components=settings.clusters, covariance_type="diag", **options)
        else:
            clusterers = {
                "kmeans": KMeans,
                "minibatch_kmeans": MiniBatchKMeans,
                "bisecting_kmeans": BisectingKMeans,
            }
            if settings.algorithm == "minibatch_kmeans":
                options["batch_size"] = min(settings.batch_size, len(vectors))
            clusterer = clusterers[settings.algorithm](n_clusters=settings.clusters, **options)
        labels = clusterer.fit_predict(vectors)

        distances = assigned_distances(clusterer, vectors, labels)
        if isinstance(clusterer, GaussianMixture):
            centers = clusterer.means_
            inertia = float(np.square(distances).sum())
        else:
            centers = clusterer.cluster_centers_
            inertia = clusterer.inertia_

        evidence = prepare_analysis(data, labels, distances, centers, vectors)
        topics = evidence["topics"]
        research_gaps = [entry["gap"] for entry in evidence["candidates"]]

        assignments = [
            {
                "paper_id": paper_id,
                "cluster_id": int(labels[index]),
                "distance_to_centroid": float(distances[index]),
            }
            for index, paper_id in enumerate(paper_ids)
        ]
        for start in range(0, len(assignments), 500):
            request_json(
                "POST",
                f"/models/{model_id}/assignments",
                json={"items": assignments[start : start + 500]},
            )
        request_json(
            "POST",
            f"/models/{model_id}/analysis",
            json={"topics": topics, "research_gaps": research_gaps},
        )

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        artifact_path = MODEL_DIR / f"{model_id}.joblib"
        joblib.dump(
            {"clusterer": clusterer, "settings": settings.model_dump(), "analysis_evidence": evidence},
            artifact_path,
        )

        metrics = clustering_metrics(vectors, labels, inertia)
        metrics["topics"] = len(topics)
        metrics["research_gap_candidates"] = len(research_gaps)
        request_json(
            "PATCH",
            f"/models/{model_id}",
            json={
                "status": "completed",
                "metrics": metrics,
                "artifact_path": str(artifact_path),
            },
        )
        logger.info("Training %s completed", model_id)
    except Exception as error:
        logger.exception("Training %s failed", model_id)
        try:
            request_json(
                "PATCH",
                f"/models/{model_id}",
                json={"status": "failed", "error": str(error), "metrics": {}},
            )
        except Exception:
            logger.exception("Could not save failed status for %s", model_id)


def load_analysis_evidence(model_id: str) -> dict:
    """Load saved evidence or reconstruct it from existing assignments."""
    artifact = joblib.load(MODEL_DIR / f"{model_id}.joblib")
    if "analysis_evidence" in artifact:
        return artifact["analysis_evidence"]

    # Older models have the estimator and assignments but no evidence snapshot.
    data = load_job_embeddings(f"/models/{model_id}")
    assignments = request_json("GET", f"/models/{model_id}/assignments")["items"]
    by_id = {item["paper_id"]: item for item in assignments}
    if set(by_id) != {item["paper_id"] for item in data}:
        raise ValueError("Сохранённые назначения кластеров не совпадают с версиями статей.")
    ordered = [by_id[item["paper_id"]] for item in data]
    labels = np.asarray([item["cluster_id"] for item in ordered])
    distances = np.asarray([item["distance_to_centroid"] for item in ordered])
    vectors = normalize(np.asarray([item["embedding"] for item in data], dtype=np.float32))
    clusterer = artifact["clusterer"]
    centers = clusterer.means_ if isinstance(clusterer, GaussianMixture) else clusterer.cluster_centers_
    return prepare_analysis(data, labels, distances, centers, vectors)


def run_llm_analysis(model_id: str, gap_limit: int = 5) -> None:
    """Publish complete Qwen results or record the run failure."""
    try:
        llm = OllamaClient.from_env()
        if not llm.enabled:
            raise ValueError("Анализ Qwen3 выключен в настройках.")
        analysis = refine_analysis(load_analysis_evidence(model_id), llm, gap_limit)
        request_json(
            "POST", f"/models/{model_id}/analysis",
            json={**analysis, "llm_completed": True, "replace_gaps": gap_limit > 0},
        )
    except Exception as error:
        logger.exception("Qwen analysis for %s failed", model_id)
        detail = str(error) if isinstance(error, (ValueError, FileNotFoundError)) else "Не удалось выполнить анализ Qwen3."
        try:
            request_json("PATCH", f"/models/{model_id}/llm-analysis", json={"error": detail[:500]})
        except Exception:
            logger.exception("Could not save Qwen analysis status for %s", model_id)


@app.get("/health")
def health() -> dict:
    """Report the ML worker queue size."""
    return {"status": "ok", "queued_jobs": job_queue.qsize()}


@app.post("/projections", status_code=202)
def start_projection(settings: ProjectionRequest) -> dict:
    """Validate the corpus and enqueue a new projection run."""
    try:
        dataset = request_json("GET", "/dataset")
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Storage is unavailable") from error
    count = dataset["paper_count"]
    if count < 2:
        raise HTTPException(status_code=422, detail="Import data before building a projection")
    if not dataset["dataset_version"]:
        raise HTTPException(status_code=422, detail="Import must finish before building a projection")

    projection_id = str(uuid4())
    try:
        request_json(
            "POST",
            "/projections",
            json={
                "projection_id": projection_id,
                "dataset_version": dataset["dataset_version"],
                "algorithm": settings.algorithm,
                "status": "running",
                "parameters": {**settings.model_dump(), "papers": count},
            },
        )
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Cannot create projection record") from error
    enqueue_job("projection", projection_id, settings.model_dump())
    return {"projection_id": projection_id, "status": "running"}


@app.post("/train", status_code=202)
def start_training(settings: TrainRequest) -> dict:
    """Validate training settings and enqueue a new model revision."""
    try:
        dataset = request_json("GET", "/dataset")
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Storage is unavailable") from error
    count = dataset["paper_count"]
    if count < settings.clusters:
        raise HTTPException(
            status_code=422,
            detail="Import data before training and use fewer clusters than papers",
        )
    if not dataset["dataset_version"]:
        raise HTTPException(status_code=422, detail="Import must finish before training")
    model_id = str(uuid4())
    try:
        model = request_json(
            "POST",
            "/models",
            json={
                "model_id": model_id,
                "dataset_version": dataset["dataset_version"],
                "algorithm": CLUSTERER_NAMES[settings.algorithm],
                "clusters": settings.clusters,
                "status": "running",
                "parameters": {**settings.model_dump(), "papers": count},
            },
        )
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Cannot create model record") from error

    enqueue_job("model", model_id, settings.model_dump())
    return model


@app.get("/models/{model_id}/summary")
def model_summary(model_id: str) -> dict:
    """Read the training and analysis metadata for a model."""
    try:
        return request_json("GET", f"/models/{model_id}")
    except httpx.HTTPStatusError as error:
        raise HTTPException(status_code=error.response.status_code, detail="Model not found") from error
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Storage is unavailable") from error


@app.get("/models/{model_id}/llm-analysis")
def llm_analysis_status(model_id: str) -> dict:
    """Report whether the selected model can run Qwen analysis."""
    model = model_summary(model_id)
    return {
        "status": model.get("llm_status") or "idle",
        "error": model.get("llm_error"),
        "finished_at": model.get("llm_finished_at"),
        "gap_limit": model.get("llm_gap_limit"),
        "enabled": OllamaClient.from_env().enabled,
        "ready": model["status"] == "completed",
    }


@app.post("/models/{model_id}/llm-analysis", status_code=202)
def start_llm_analysis(model_id: str, settings: LlmAnalysisRequest | None = None) -> dict:
    """Reserve and enqueue a Qwen job for a saved model."""
    settings = settings or LlmAnalysisRequest()
    status = llm_analysis_status(model_id)
    if not status["enabled"]:
        raise HTTPException(status_code=503, detail="Анализ Qwen3 выключен в настройках.")
    if not status["ready"] or not (MODEL_DIR / f"{model_id}.joblib").is_file():
        raise HTTPException(status_code=409, detail="Для анализа нужна завершённая модель с сохранённым артефактом.")
    try:
        result = request_json("POST", f"/models/{model_id}/llm-analysis", json=settings.model_dump())
    except httpx.HTTPStatusError as error:
        raise HTTPException(status_code=error.response.status_code, detail=error.response.json().get("detail")) from error
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Storage is unavailable") from error
    enqueue_job("llm", model_id, settings.model_dump())
    return result


@app.delete("/models/{model_id}")
def delete_model(model_id: str) -> dict:
    """Delete a model record and its artifact."""
    try:
        model = request_json("GET", f"/models/{model_id}")
        result = request_json("DELETE", f"/models/{model_id}")
        delete_artifact(model.get("artifact_path"))
        return result
    except httpx.HTTPStatusError as error:
        detail = error.response.json().get("detail", "Cannot delete model")
        raise HTTPException(status_code=error.response.status_code, detail=detail) from error
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Storage is unavailable") from error


@app.delete("/projections/{projection_id}")
def delete_projection(projection_id: str) -> dict:
    """Delete a projection record and its artifact."""
    try:
        projection = request_json("GET", f"/projections/{projection_id}")
        result = request_json("DELETE", f"/projections/{projection_id}")
        delete_artifact(projection.get("artifact_path"))
        return result
    except httpx.HTTPStatusError as error:
        detail = error.response.json().get("detail", "Cannot delete projection")
        raise HTTPException(status_code=error.response.status_code, detail=detail) from error
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Storage is unavailable") from error


@app.post("/models/{model_id}/predict")
def predict(model_id: str, request: PredictRequest) -> dict:
    """Assign a normalized embedding using a previously stored clusterer."""
    artifact_path = MODEL_DIR / f"{model_id}.joblib"
    if not artifact_path.is_file():
        raise HTTPException(status_code=404, detail="Completed model artifact not found")
    try:
        artifact = joblib.load(artifact_path)
        vector = normalize(np.asarray([request.embedding], dtype=np.float32))
        clusterer = artifact["clusterer"]
        labels = clusterer.predict(vector)
        cluster = int(labels[0])
        distance = float(assigned_distances(clusterer, vector, labels)[0])
        return {
            "model_id": model_id,
            "cluster_id": cluster,
            "distance_to_centroid": distance,
        }
    except Exception as error:
        logger.exception("Prediction with %s failed", model_id)
        raise HTTPException(status_code=500, detail="Prediction failed") from error
