import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import requests

from app import main
from app.llm_client import GAP_PROMPT, TOPIC_PROMPT, GapResponse, OllamaClient, TopicResponse
from app.main import build_research_gaps, build_topics, prepare_analysis, refine_analysis


def paper(index, title=None, abstract=None):
    """Make a minimal synthetic publication for the analysis tests."""
    return {
        "paper_id": str(index),
        "title": title or f"Paper {index}",
        "abstract": abstract or "Graph classification with neural message passing.",
        "year": 2020,
    }


class TopicAnalysisTests(unittest.TestCase):
    def test_topic_context_contains_ten_nearest_and_diverse_papers(self):
        """Verify topic context contains ten nearest and diverse papers."""
        corpus = [
            paper(i, f"Paper {i} " + "x" * 200,
                  "graph neural networks optimization embeddings prediction learning clustering "
                  "sampling inference robustness benchmark generalization convergence calibration " + "x" * 300)
            for i in range(17)
        ]
        vectors = np.repeat([[1.0, 0.0]], len(corpus), axis=0)
        angles = np.linspace(0.15, np.pi / 2, 7)
        vectors[10:] = np.column_stack((np.cos(angles), np.sin(angles)))
        client = Mock(enabled=True)
        client.generate.return_value = TopicResponse(
            name="Graph Neural Network Optimization", description="Methods for training graph models."
        )
        evidence = prepare_analysis(corpus, np.zeros(17, dtype=int), np.arange(17), vectors[:1], vectors)
        client.generate.assert_not_called()
        topic = refine_analysis(evidence, client)["topics"][0]
        prompt, context, schema = client.generate.call_args.args

        self.assertEqual((prompt, schema), (TOPIC_PROMPT, TopicResponse))
        self.assertEqual(len(context["papers"]), 15)
        self.assertEqual([item["paper_id"] for item in topic["representative_papers"][:11]],
                         [str(i) for i in range(10)] + ["16"])
        self.assertTrue(all(len(p["title"]) <= 140 and len(p["abstract"]) <= 200 for p in context["papers"]))
        self.assertTrue(10 <= len(topic["keywords"]) <= 15)
        self.assertEqual(topic["name"], "Graph Neural Network Optimization")
        self.assertEqual(topic["description"], "Methods for training graph models.")
        self.assertNotEqual(evidence["topics"][0]["name"], topic["name"])

    def test_identical_vectors_do_not_expand_the_diverse_sample(self):
        """Verify identical vectors do not expand the diverse sample."""
        data = [paper(index) for index in range(12)]
        topic = build_topics(
            data, np.zeros(12, dtype=int), np.arange(12), 1,
            np.repeat([[1.0, 0.0]], 12, axis=0),
        )[0]
        self.assertEqual(len(topic["representative_papers"]), 10)

    def test_topics_use_keywords_when_llm_is_unavailable(self):
        """Verify topics use keywords when llm is unavailable."""
        topics = build_topics(
            [paper(0), paper(1)], np.array([0, 0]), np.array([0.0, 0.1]),
            1, np.array([[1.0, 0.0], [1.0, 0.0]]),
        )
        self.assertTrue(topics[0]["keywords"])
        self.assertIn(topics[0]["keywords"][0], topics[0]["description"])

    def test_bridges_include_third_cluster_but_exclude_equidistant_distant_papers(self):
        """Verify bridges include third cluster but exclude equidistant distant papers."""
        centers = np.array([[0.8, 0.6, 0.0], [0.8, -0.6, 0.0], [0.0, 0.0, 1.0]])
        first = 0.65 * centers[0] + np.array([0.0, 0.0, -(1 - 0.65**2)**0.5])
        second = 0.65 * centers[1] + np.array([0.0, 0.0, -(1 - 0.65**2)**0.5])
        data = [paper(i) for i in range(6)]
        vectors = np.array([first, first, second, second, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        labels = np.array([0, 0, 1, 1, 2, 2])
        topics = [
            {"cluster_id": i, "name": str(i), "description": "Corpus topic", "keywords": ["graph"], "size": 2,
             "representative_papers": [data[2*i]]}
            for i in range(3)
        ]
        client = Mock(enabled=True)

        def refine(_prompt, context, _schema):
            """Return controlled responses for the three test cluster pairs."""
            pair = (context["topic_a"]["name"], context["topic_b"]["name"])
            if pair == ("0", "1"):
                self.assertEqual([item["title"] for item in context["bridge_papers"]], ["Paper 4"])
                return GapResponse(
                    is_relevant=True, name="Shared Graph Training",
                    description="Joint sampling may improve transfer.", research_question="Does sampling improve transfer?",
                    explanation="Both topics use graph training.", relevance_score=0.4,
                )
            if pair == ("0", "2"):
                return GapResponse(
                    is_relevant=False, name="", description="", research_question="", explanation="", relevance_score=0,
                )
            return GapResponse(
                is_relevant=True, name="Graph Topic Transfer", description="Shared graph methods.",
                research_question="Can graph methods transfer?", explanation="Both topics use graphs.", relevance_score=1,
            )

        client.generate.side_effect = refine
        candidates = build_research_gaps(vectors, labels, centers, topics, data)
        gaps = refine_analysis({
            "topics": topics, "topic_papers": {i: [] for i in range(3)}, "candidates": candidates,
        }, client)["research_gaps"]
        results = {(item["cluster_a"], item["cluster_b"]): item for item in gaps}
        self.assertNotIn((0, 2), results)
        gap = results[0, 1]
        self.assertEqual(gap["bridge_count"], 1)
        self.assertGreater(gap["gap_score"], 0)
        self.assertAlmostEqual(gap["final_score"], gap["gap_score"] * 0.4)
        self.assertIn("research_question", gap)
        self.assertEqual(results[1, 2]["final_score"], results[1, 2]["gap_score"])
        self.assertEqual(client.generate.call_args.args[0], GAP_PROMPT)

    def test_no_more_than_twenty_candidates_are_sent_to_llm(self):
        """Verify no more than twenty candidates are sent to llm."""
        size = 10
        data = [paper(i) for i in range(size)]
        vectors = np.eye(size)
        topics = [
            {"name": str(i), "size": 1, "keywords": [], "representative_papers": [entry]}
            for i, entry in enumerate(data)
        ]
        result = build_research_gaps(vectors, np.arange(size), vectors, topics, data)
        self.assertEqual(len(result), 20)

    def test_pair_limit_and_topics_only(self):
        """Verify pair limit and topics only."""
        data = [paper(i) for i in range(5)]
        vectors = np.eye(5)
        evidence = prepare_analysis(data, np.arange(5), np.zeros(5), vectors, vectors)
        topic = TopicResponse(name="Graph Neural Methods", description="Graph classification.")
        gap = GapResponse(
            is_relevant=True, name="Shared Topic", description="Graph transfer.",
            research_question="Will it transfer?", explanation="Shared representation.", relevance_score=.8,
        )
        for limit in (0, 2, 5):
            with self.subTest(limit=limit):
                client = Mock(enabled=True)
                client.generate.side_effect = lambda _, context, schema: topic if schema is TopicResponse else gap
                result = refine_analysis(evidence, client, limit)
                self.assertEqual(len(result["topics"]), 5)
                self.assertEqual(len(result["research_gaps"]), limit)
                calls = [call for call in client.generate.call_args_list if call.args[2] is GapResponse]
                self.assertEqual(len(calls), limit)

    def test_requeued_llm_job_retains_a_zero_limit(self):
        """Verify requeued llm job retains a zero limit."""
        records = [
            {"model_id": "topics-only", "status": "completed", "llm_status": "running", "llm_gap_limit": 0},
            {"model_id": "legacy", "status": "completed", "llm_status": "running", "llm_gap_limit": None},
        ]
        with (
            patch.object(main, "request_json", side_effect=[{"items": []}, {"items": records}]),
            patch.object(main, "enqueue_job") as enqueue,
        ):
            main.recover_jobs()
        self.assertEqual([call.args[2]["gap_limit"] for call in enqueue.call_args_list], [0, 20])

    def test_training_saves_analysis_evidence_without_requesting_ollama(self):
        """Verify training saves analysis evidence without requesting ollama."""
        vectors = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]
        data = [{**paper(index), "embedding": vector} for index, vector in enumerate(vectors)]
        with (
            TemporaryDirectory() as model_dir,
            patch.object(main, "MODEL_DIR", Path(model_dir)),
            patch.object(main, "load_job_embeddings", return_value=data),
            patch.object(main, "request_json") as storage,
            patch.object(OllamaClient, "from_env", return_value=OllamaClient(enabled=True)),
            patch("app.llm_client.requests.post", side_effect=requests.ConnectionError) as post,
        ):
            main.train_model("test-model", main.TrainRequest(algorithm="kmeans", clusters=2, n_init=1))
            evidence = main.load_analysis_evidence("test-model")
            self.assertEqual(len(evidence["topics"]), 2)
            self.assertTrue(all(evidence["topic_papers"].values()))

        post.assert_not_called()
        analysis = next(call.kwargs["json"] for call in storage.call_args_list if call.args[1].endswith("/analysis"))
        self.assertEqual(len(analysis["topics"]), 2)
        self.assertTrue(all(topic["description"] for topic in analysis["topics"]))
        self.assertEqual(storage.call_args.kwargs["json"]["status"], "completed")

    def test_unavailable_ollama_leaves_published_analysis_alone(self):
        """Verify unavailable ollama leaves published analysis alone."""
        evidence = prepare_analysis(
            [paper(0), paper(1)], np.array([0, 0]), np.array([0.0, 0.1]),
            np.array([[1.0, 0.0]]), np.array([[1.0, 0.0], [1.0, 0.0]]),
        )
        with (
            patch.object(main, "load_analysis_evidence", return_value=evidence),
            patch.object(main, "request_json") as storage,
            patch.object(OllamaClient, "from_env", return_value=OllamaClient(enabled=True)),
            patch("app.llm_client.requests.post", side_effect=requests.ConnectionError),
            self.assertLogs("ml-service", level="WARNING"),
        ):
            main.run_llm_analysis("test-model")
        storage.assert_called_once()
        self.assertEqual(storage.call_args.args, ("PATCH", "/models/test-model/llm-analysis"))

    def test_invalid_response_in_the_middle_does_not_publish_partial_topics(self):
        """Verify invalid response in the middle does not publish partial topics."""
        evidence = prepare_analysis(
            [paper(0), paper(1)], np.arange(2), np.zeros(2), np.eye(2), np.eye(2),
        )
        client = Mock(enabled=True)
        client.generate.side_effect = [
            TopicResponse(name="Graph Neural Methods", description="Graph classification."), None,
        ]
        with (
            patch.object(main, "load_analysis_evidence", return_value=evidence),
            patch.object(main, "request_json") as storage,
            patch.object(OllamaClient, "from_env", return_value=client),
            self.assertLogs("ml-service", level="WARNING"),
        ):
            main.run_llm_analysis("test-model", gap_limit=0)
        storage.assert_called_once()
        self.assertEqual(storage.call_args.args, ("PATCH", "/models/test-model/llm-analysis"))

    def test_legacy_evidence_uses_saved_assignments_without_fitting(self):
        """Verify legacy evidence uses saved assignments without fitting."""
        data = [{**paper(i), "embedding": vector} for i, vector in enumerate([[1.0, 0.0], [0.0, 1.0]])]
        centers = np.eye(2)
        with (
            patch.object(main.joblib, "load", return_value={"clusterer": Mock(cluster_centers_=centers)}),
            patch.object(main, "load_job_embeddings", return_value=data),
            patch.object(main, "request_json", return_value={"items": [
                {"paper_id": "1", "cluster_id": 1, "distance_to_centroid": 0.0},
                {"paper_id": "0", "cluster_id": 0, "distance_to_centroid": 0.0},
            ]}),
        ):
            evidence = main.load_analysis_evidence("legacy")
        self.assertEqual([entries[0]["title"] for entries in evidence["topic_papers"].values()], ["Paper 0", "Paper 1"])


if __name__ == "__main__":
    unittest.main()
