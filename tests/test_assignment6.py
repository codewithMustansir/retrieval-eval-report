#test to ensure that the retrieval functions work as expected
import json
from pathlib import Path
import unittest
import numpy as np

from src.chunker import chunk_documents
from src.loader import load_documents
from retrievers import bm25_search, hybrid_search, vector_search

ROOT = Path(__file__).resolve().parents[1]
#class to test the retrieval functions
class Assignment6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_documents(ROOT / "data")
        cls.chunks = chunk_documents(cls.documents)

    def test_golden_set_has_20_valid_questions_and_chunk_ids(self):
        golden = json.loads((ROOT / "golden.json").read_text(encoding="utf-8"))
        self.assertEqual(len(golden), 20)
        known = {c["chunk_id"] for c in self.chunks}
        for item in golden:
            self.assertTrue(item["question"].strip())
            self.assertTrue(item["expected_answer"].strip())
            self.assertTrue(set(item["relevant_chunk_ids"]) <= known)
        self.assertEqual(len({x["question_type"] for x in golden}), 5)

    def test_dense_retrieval_returns_top_k(self):
        vectors = np.eye(len(self.chunks), dtype=np.float32)
        result = vector_search(vectors[0], self.chunks, vectors, top_k=3)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["chunk_id"], self.chunks[0]["chunk_id"])

    def test_bm25_retrieves_relevant_wordpress_chunk(self):
        result = bm25_search("WordPress backup staging major updates", self.chunks, top_k=3)
        self.assertEqual(result[0]["chunk_id"], "wordpress_basics_000")

    def test_hybrid_returns_unique_top_k(self):
        vectors = np.eye(len(self.chunks), dtype=np.float32)
        result = hybrid_search("WordPress backup staging", vectors[0], self.chunks, vectors, top_k=5)
        ids = [x["chunk_id"] for x in result]
        self.assertEqual(len(ids), 5)
        self.assertEqual(len(ids), len(set(ids)))

if __name__ == "__main__":
    unittest.main()
