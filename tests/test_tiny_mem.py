"""
Tests for tiny-mem.

The package was merged to main on 2026-12-07 from the branch that had been
open since July. It shipped with no test file at all, so these are the
first tests the code has ever run against.
"""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tiny_mem.core import MemoryItem, MemoryScope, RecallResult
from tiny_mem.embedders import (
    HashEmbedder,
    cosine_similarity,
    l2_distance,
    recency_score,
)
from tiny_mem.store import SQLiteStore


class TestMemoryItem(unittest.TestCase):
    def test_roundtrips_through_a_row(self):
        item = MemoryItem(
            text="hello",
            embedding=[0.1, 0.2],
            user_id="u1",
            session_id="s1",
            metadata={"k": "v"},
            importance=2.0,
        )
        row = item.to_row()
        back = MemoryItem.from_row(row)

        self.assertEqual(back.id, item.id)
        self.assertEqual(back.text, "hello")
        self.assertEqual(back.user_id, "u1")
        self.assertEqual(back.session_id, "s1")
        self.assertEqual(back.metadata, {"k": "v"})
        self.assertEqual(back.importance, 2.0)
        self.assertEqual(back.embedding, [0.1, 0.2])

    def test_generates_a_unique_id(self):
        self.assertNotEqual(MemoryItem().id, MemoryItem().id)

    def test_defaults_are_usable(self):
        item = MemoryItem()
        self.assertEqual(item.text, "")
        self.assertIsNone(item.embedding)
        self.assertEqual(item.metadata, {})
        self.assertEqual(item.importance, 1.0)
        self.assertGreater(item.created_at, 0)

    def test_metadata_survives_a_non_dict_row(self):
        # A row from an older schema may carry NULL metadata.
        item = MemoryItem.from_row(
            {"id": "x", "text": "t", "embedding": None, "user_id": None,
             "session_id": None, "metadata": None, "created_at": 1.0,
             "importance": 1.0}
        )
        self.assertEqual(item.metadata, {})


class TestRecallResult(unittest.TestCase):
    def test_exposes_the_items_fields(self):
        item = MemoryItem(text="remembered")
        r = RecallResult(item=item, score=0.5)
        self.assertEqual(r.text, "remembered")
        self.assertEqual(r.id, item.id)
        self.assertEqual(r.score, 0.5)
        self.assertIsNone(r.vector_score)


class TestHashEmbedder(unittest.TestCase):
    def test_deterministic(self):
        a = HashEmbedder(dim=64)("hello world")
        b = HashEmbedder(dim=64)("hello world")
        self.assertEqual(a, b)

    def test_dimension_is_respected(self):
        self.assertEqual(len(HashEmbedder(dim=32)("x")), 32)
        self.assertEqual(len(HashEmbedder(dim=256)("x")), 256)

    def test_rejects_a_tiny_dimension(self):
        with self.assertRaises(ValueError):
            HashEmbedder(dim=4)

    def test_output_is_l2_normalised(self):
        vec = HashEmbedder(dim=64)("some text with several tokens")
        norm = math.sqrt(sum(x * x for x in vec))
        self.assertAlmostEqual(norm, 1.0, places=9)

    def test_identical_text_scores_1(self):
        e = HashEmbedder(dim=128)
        self.assertAlmostEqual(cosine_similarity(e("same"), e("same")), 1.0, places=9)

    def test_different_text_scores_below_one(self):
        e = HashEmbedder(dim=128)
        score = cosine_similarity(e("alpha beta"), e("gamma delta"))
        self.assertLess(score, 1.0)


class TestSimilarity(unittest.TestCase):
    def test_cosine_of_identical_vectors_is_one(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 2.0], [1.0, 2.0]), 1.0, places=9)

    def test_cosine_of_orthogonal_vectors_is_zero(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=9)

    def test_cosine_of_opposite_vectors_is_minus_one(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0, places=9)

    def test_cosine_of_a_zero_vector_is_zero_not_an_error(self):
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 1.0]), 0.0)

    def test_l2_distance_is_zero_for_equal_vectors(self):
        self.assertAlmostEqual(l2_distance([1.0, 2.0], [1.0, 2.0]), 0.0, places=9)

    def test_l2_distance_is_the_euclidean_norm(self):
        self.assertAlmostEqual(l2_distance([0.0, 0.0], [3.0, 4.0]), 5.0, places=9)


class TestRecencyScore(unittest.TestCase):
    def test_a_fresh_item_scores_one(self):
        import time
        now = time.time()
        self.assertAlmostEqual(recency_score(now, now=now), 1.0, places=9)

    def test_an_old_item_scores_below_one(self):
        import time
        now = time.time()
        old = now - 60 * 60 * 24 * 30
        self.assertLess(recency_score(old, now=now), 1.0)

    def test_half_life_halves_the_score(self):
        import time
        now = time.time()
        half = now - 60 * 60 * 24 * 30
        self.assertAlmostEqual(recency_score(half, now=now), 0.5, places=6)


class TestSQLiteStore(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore(":memory:")

    def tearDown(self):
        self.store.close()

    def test_insert_then_get(self):
        item = MemoryItem(text="stored")
        self.store.insert(item)
        got = self.store.get(item.id)
        self.assertIsNotNone(got)
        self.assertEqual(got.text, "stored")

    def test_get_returns_none_for_an_unknown_id(self):
        self.assertIsNone(self.store.get("does-not-exist"))

    def test_count_reflects_inserts(self):
        self.assertEqual(self.store.count(), 0)
        self.store.insert(MemoryItem(text="a"))
        self.store.insert(MemoryItem(text="b"))
        self.assertEqual(self.store.count(), 2)

    def test_count_filters_by_user(self):
        self.store.insert(MemoryItem(text="a", user_id="u1"))
        self.store.insert(MemoryItem(text="b", user_id="u2"))
        self.assertEqual(self.store.count(user_id="u1"), 1)

    def test_count_filters_by_session(self):
        self.store.insert(MemoryItem(text="a", session_id="s1"))
        self.store.insert(MemoryItem(text="b", session_id="s2"))
        self.assertEqual(self.store.count(session_id="s2"), 1)

    def test_query_filters_by_user(self):
        self.store.insert(MemoryItem(text="mine", user_id="u1"))
        self.store.insert(MemoryItem(text="theirs", user_id="u2"))
        rows = self.store.query(user_id="u1")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].text, "mine")

    def test_query_respects_the_limit(self):
        for i in range(5):
            self.store.insert(MemoryItem(text="item %d" % i))
        self.assertEqual(len(self.store.query(limit=2)), 2)

    def test_delete_removes_one(self):
        item = MemoryItem(text="doomed")
        self.store.insert(item)
        self.assertTrue(self.store.delete(item.id))
        self.assertIsNone(self.store.get(item.id))

    def test_delete_of_an_unknown_id_is_false(self):
        self.assertFalse(self.store.delete("nope"))

    def test_delete_where_filters(self):
        self.store.insert(MemoryItem(text="a", user_id="u1"))
        self.store.insert(MemoryItem(text="b", user_id="u2"))
        removed = self.store.delete_where(user_id="u1")
        self.assertEqual(removed, 1)
        self.assertEqual(self.store.count(), 1)

    def test_clear_empties_the_store(self):
        self.store.insert(MemoryItem(text="a"))
        self.store.clear()
        self.assertEqual(self.store.count(), 0)

    def test_works_as_a_context_manager(self):
        with SQLiteStore(":memory:") as s:
            s.insert(MemoryItem(text="ctx"))
            self.assertEqual(s.count(), 1)


class TestFileBackedStore(unittest.TestCase):
    def test_survives_a_reopen(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "mem.db")
        with SQLiteStore(path) as s:
            s.insert(MemoryItem(text="persisted"))
        with SQLiteStore(path) as s2:
            rows = s2.query()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].text, "persisted")


class TestMemoryScope(unittest.TestCase):
    def test_forwards_the_scope_to_the_store(self):
        class FakeMemory:
            def __init__(self):
                self.calls = []

            def add(self, text, user_id=None, session_id=None, metadata=None, importance=1.0):
                self.calls.append(("add", text, user_id, session_id))
                return "id-1"

            def recall(self, query, user_id=None, session_id=None, limit=5, min_score=0.0):
                self.calls.append(("recall", query, user_id, session_id))
                return []

            def forget(self, user_id=None, session_id=None):
                self.calls.append(("forget", user_id, session_id))
                return 0

            def count(self, user_id=None):
                self.calls.append(("count", user_id))
                return 0

        mem = FakeMemory()
        scope = MemoryScope(mem).user("u1").session("s1")
        scope.add("note")
        scope.recall("q")
        scope.forget()
        scope.count()

        self.assertEqual(mem.calls[0], ("add", "note", "u1", "s1"))
        self.assertEqual(mem.calls[1], ("recall", "q", "u1", "s1"))
        self.assertEqual(mem.calls[2], ("forget", "u1", "s1"))
        self.assertEqual(mem.calls[3], ("count", "u1"))


if __name__ == "__main__":
    unittest.main()