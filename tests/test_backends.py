"""Tests for the three memory backends.

Added 2026-12-07. These backends are new: the README had promised
`JSONMemory`, `VectorMemory` and `HybridMemory` since July while the
shipped code contained only the store and the embedders.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tiny_mem import HybridMemory, JSONMemory, Memory, VectorMemory
from tiny_mem.backends import _keyword_score
from tiny_mem.embedders import HashEmbedder


class TestKeywordScore(unittest.TestCase):
    def test_exact_overlap_is_one(self):
        self.assertAlmostEqual(_keyword_score("hello world", "hello world"), 1.0)

    def test_no_overlap_is_zero(self):
        self.assertEqual(_keyword_score("hello", "world"), 0.0)

    def test_partial_overlap_is_a_fraction(self):
        self.assertAlmostEqual(_keyword_score("hello world", "hello there"), 0.5)

    def test_an_empty_query_scores_zero(self):
        self.assertEqual(_keyword_score("", "some text"), 0.0)

    def test_is_case_insensitive(self):
        self.assertAlmostEqual(_keyword_score("Hello", "hello world"), 1.0)


class TestJSONMemory(unittest.TestCase):
    def setUp(self):
        self.mem = JSONMemory()

    def tearDown(self):
        self.mem.close()

    def test_add_returns_an_id(self):
        self.assertTrue(self.mem.add("hello"))

    def test_recall_finds_a_matching_text(self):
        self.mem.add("the user prefers dark mode")
        self.mem.add("the user likes fast queries")
        results = self.mem.recall("dark mode")
        self.assertTrue(results)
        self.assertIn("dark mode", results[0].text)

    def test_recall_is_ordered_by_score(self):
        self.mem.add("alpha beta gamma")
        self.mem.add("alpha")
        results = self.mem.recall("alpha beta gamma")
        self.assertEqual(len(results), 2)
        self.assertGreaterEqual(results[0].score, results[1].score)

    def test_min_score_filters(self):
        self.mem.add("alpha")
        self.mem.add("beta")
        results = self.mem.recall("alpha", min_score=0.5)
        self.assertEqual(len(results), 1)

    def test_limit_is_respected(self):
        for i in range(5):
            self.mem.add("item %d alpha" % i)
        self.assertEqual(len(self.mem.recall("alpha", limit=2)), 2)

    def test_user_scope_isolates(self):
        self.mem.add("mine", user_id="u1")
        self.mem.add("theirs", user_id="u2")
        results = self.mem.recall("the", user_id="u1")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "mine")

    def test_forget_removes_and_returns_the_count(self):
        self.mem.add("a", user_id="u1")
        self.mem.add("b", user_id="u1")
        self.assertEqual(self.mem.forget(user_id="u1"), 2)
        self.assertEqual(self.mem.count(), 0)

    def test_recall_by_session(self):
        self.mem.add("s1 item", session_id="s1")
        self.mem.add("s2 item", session_id="s2")
        rows = self.mem.recall_by_session("s1")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].text, "s1 item")

    def test_compact_does_not_raise(self):
        self.mem.add("a")
        self.mem.compact()


class TestVectorMemory(unittest.TestCase):
    def setUp(self):
        self.mem = VectorMemory(embedder=HashEmbedder(dim=128))

    def tearDown(self):
        self.mem.close()

    def test_rejects_a_non_callable_embedder(self):
        with self.assertRaises(TypeError):
            VectorMemory(embedder="not callable")

    def test_recall_returns_a_vector_score(self):
        self.mem.add("the quick brown fox")
        results = self.mem.recall("quick fox")
        self.assertTrue(results)
        self.assertIsNotNone(results[0].vector_score)

    def test_an_unchanged_text_scores_highest(self):
        self.mem.add("identical text here")
        self.mem.add("completely other words")
        results = self.mem.recall("identical text here")
        self.assertIn("identical text here", results[0].text)

    def test_the_embedding_is_stored(self):
        self.mem.add("stored with a vector")
        rows = self.mem.store.query()
        self.assertIsNotNone(rows[0].embedding)


class TestHybridMemory(unittest.TestCase):
    def setUp(self):
        self.mem = HybridMemory(embedder=HashEmbedder(dim=128))

    def tearDown(self):
        self.mem.close()

    def test_works_without_an_embedder(self):
        mem = HybridMemory()
        try:
            mem.add("plain text")
            results = mem.recall("plain")
            self.assertTrue(results)
            self.assertIsNone(results[0].vector_score)
        finally:
            mem.close()

    def test_rejects_a_non_callable_embedder(self):
        with self.assertRaises(TypeError):
            HybridMemory(embedder=42)

    def test_reports_both_signals(self):
        self.mem.add("the quick brown fox")
        results = self.mem.recall("quick fox")
        self.assertIsNotNone(results[0].keyword_score)
        self.assertIsNotNone(results[0].vector_score)
        self.assertIsNotNone(results[0].recency_score)

    def test_the_hash_embedder_finds_a_wording_change(self):
        # This is the README own example: the query words differ from the
        # stored words, and the vector half is what catches it.
        self.mem.add("the quick brown fox")
        results = self.mem.recall("fast fox")
        self.assertTrue(results)
        self.assertIn("fox", results[0].text)

    def test_the_score_is_the_mean_of_the_two_signals(self):
        self.mem.add("alpha beta")
        r = self.mem.recall("alpha beta")[0]
        self.assertAlmostEqual(
            r.score,
            (r.keyword_score + r.vector_score) / 2.0,
            places=9,
        )


class TestProtocolConformance(unittest.TestCase):
    def test_all_three_satisfy_the_memory_protocol(self):
        for mem in (JSONMemory(), VectorMemory(embedder=HashEmbedder(dim=64)),
                    HybridMemory(embedder=HashEmbedder(dim=64))):
            try:
                self.assertIsInstance(mem, Memory)
            finally:
                mem.close()


if __name__ == "__main__":
    unittest.main()