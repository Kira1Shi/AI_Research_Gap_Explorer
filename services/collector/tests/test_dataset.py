import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app import main


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        """Create a valid one-paper corpus for the API tests."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        (self.path / "papers.csv").write_text(
            "paper_id,title,abstract,year,doi,cited_by_count,authors,primary_topic\n"
            "a,Title,Abstract,2024,,0,,Topic\n",
            encoding="utf-8",
        )
        (self.path / "embedding_ids.csv").write_text("paper_id\na\n", encoding="utf-8")
        np.save(self.path / "embeddings.npy", np.zeros((1, 768), dtype=np.float32))
        self.addCleanup(main.load_dataset.cache_clear)
        main.load_dataset.cache_clear()
        self.enterContext(patch.object(main, "DATA_DIR", self.path))
        self.client = TestClient(main.app)

    def assert_invalid_dataset(self):
        """Check that both source endpoints report invalid input as HTTP 422."""
        for route in ("/dataset", "/batches"):
            with self.subTest(route=route):
                self.assertEqual(self.client.get(route).status_code, 422)

    def test_valid_corpus(self):
        """Check that the validated paper and embedding reach the batch API."""
        self.assertEqual(self.client.get("/dataset").json()["papers"], 1)
        item = self.client.get("/batches").json()["items"][0]
        self.assertEqual(item["paper_id"], "a")
        self.assertEqual(len(item["embedding"]), 768)

    def test_missing_embedding_id_header(self):
        """Reject an embedding ID file without its required column."""
        (self.path / "embedding_ids.csv").write_text("wrong_header\na\n", encoding="utf-8")
        self.assert_invalid_dataset()

    def test_incomplete_paper_row(self):
        """Reject a CSV record missing columns from its row."""
        paper_file = self.path / "papers.csv"
        header = paper_file.read_text(encoding="utf-8").splitlines()[0]
        paper_file.write_text(f"{header}\na,Title\n", encoding="utf-8")
        self.assert_invalid_dataset()

    def test_embedding_outside_float32_range(self):
        """Reject finite source values that overflow float32."""
        np.save(self.path / "embeddings.npy", np.full((1, 768), 1e300))
        self.assert_invalid_dataset()

    def test_empty_numpy_file(self):
        """Report a truncated NumPy file without an internal server error."""
        (self.path / "embeddings.npy").write_bytes(b"")
        self.assert_invalid_dataset()


if __name__ == "__main__":
    unittest.main()
