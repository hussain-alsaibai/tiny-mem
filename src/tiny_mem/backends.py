"""The three memory backends: JSON (keyword), Vector, and Hybrid.

`JSONMemory` scores by token overlap only. `VectorMemory` scores by cosine
similarity only. `HybridMemory` combines both. All three implement the
`Memory` protocol in `core.py` and share the same store, so switching
backend is a constructor argument, not a rewrite.

Added 2026-12-07. The README had promised these three backends since
July while the shipped code contained only the store and the embedders -
a README describing an API that did not exist.
"""
from __future__ import annotations

import math
import re
import time
from typing import Any, Callable, Dict, List, Optional

from .core import MemoryItem, RecallResult
from .embedders import cosine_similarity, recency_score
from .store import SQLiteStore

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 1]


def _keyword_score(query: str, text: str) -> float:
    """Fraction of the query tokens that appear in the text.

    1.0 means every query token was found. 0.0 means none were.
    """
    q = set(_tokenize(query))
    if not q:
        return 0.0
    t = set(_tokenize(text))
    return len(q & t) / len(q)


class _BaseMemory:
    """Shared plumbing: the store, the add/retrieve/forget lifecycle.

    Subclasses provide `_score`.
    """

    def __init__(self, path: str = ":memory:"):
        self.store = SQLiteStore(path)

    def add(
        self,
        text: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 1.0,
    ) -> str:
        item = MemoryItem(
            text=text,
            embedding=self._embed(text),
            user_id=user_id,
            session_id=session_id,
            metadata=metadata or {},
            importance=importance,
        )
        self.store.insert(item)
        return item.id

    def _embed(self, text: str) -> Optional[List[float]]:
        return None

    def _score(self, query: str, item: MemoryItem) -> Dict[str, Optional[float]]:
        raise NotImplementedError

    def recall(
        self,
        query: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 5,
        min_score: float = 0.0,
    ) -> List[RecallResult]:
        rows = self.store.query(user_id=user_id, session_id=session_id)
        results: List[RecallResult] = []
        for item in rows:
            parts = self._score(query, item)
            score = parts.get("vector")
            if score is None:
                score = parts.get("keyword") or 0.0
            else:
                keyword = parts.get("keyword")
                if keyword is not None:
                    score = (score + keyword) / 2.0
            if score < min_score:
                continue
            results.append(
                RecallResult(
                    item=item,
                    score=score,
                    vector_score=parts.get("vector"),
                    keyword_score=parts.get("keyword"),
                    recency_score=parts.get("recency"),
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:limit]

    def recall_by_session(self, session_id: str) -> List[MemoryItem]:
        return self.store.query(session_id=session_id)

    def forget(
        self, user_id: Optional[str] = None, session_id: Optional[str] = None
    ) -> int:
        return self.store.delete_where(user_id=user_id, session_id=session_id)

    def count(self, user_id: Optional[str] = None) -> int:
        return self.store.count(user_id=user_id)

    def compact(self) -> None:
        """No-op by default: there is nothing to merge or prune yet."""
        return None

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "_BaseMemory":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class JSONMemory(_BaseMemory):
    """Keyword-only memory. No embeddings, no model, no API key.

    Scoring is token overlap: the fraction of the query tokens that appear
    in the stored text.
    """

    def _score(self, query: str, item: MemoryItem) -> Dict[str, Optional[float]]:
        return {"keyword": _keyword_score(query, item.text)}


class VectorMemory(_BaseMemory):
    """Semantic memory. Scores by cosine similarity of the embeddings.

    The embedder is any callable from a string to a list of floats.
    """

    def __init__(
        self,
        embedder: Callable[[str], List[float]],
        path: str = ":memory:",
    ):
        super().__init__(path=path)
        if not callable(embedder):
            raise TypeError("embedder must be callable")
        self.embedder = embedder

    def _embed(self, text: str) -> Optional[List[float]]:
        vec = self.embedder(text)
        return list(vec) if vec else None

    def _score(self, query: str, item: MemoryItem) -> Dict[str, Optional[float]]:
        if not item.embedding:
            return {"vector": None}
        qv = self.embedder(query)
        if not qv:
            return {"vector": None}
        try:
            score = cosine_similarity(list(qv), list(item.embedding))
        except (ValueError, ZeroDivisionError):
            # Dimension mismatch or a zero vector: not an error, just no match.
            return {"vector": None}
        return {"vector": score}


class HybridMemory(_BaseMemory):
    """Keyword + vector memory. Scores by the mean of both signals.

    This is the backend to reach for when the query wording differs from
    the stored wording: the vector finds "fast fox" -> "the quick brown
    fox", the keyword pass catches the literal overlap, and the mean keeps
    either signal from drowning the other.
    """

    def __init__(
        self,
        embedder: Optional[Callable[[str], List[float]]] = None,
        path: str = ":memory:",
        half_life_days: float = 30.0,
    ):
        super().__init__(path=path)
        if embedder is not None and not callable(embedder):
            raise TypeError("embedder must be callable")
        self.embedder = embedder
        self.half_life_days = half_life_days

    def _embed(self, text: str) -> Optional[List[float]]:
        if self.embedder is None:
            return None
        vec = self.embedder(text)
        return list(vec) if vec else None

    def _score(self, query: str, item: MemoryItem) -> Dict[str, Optional[float]]:
        keyword = _keyword_score(query, item.text)
        vector: Optional[float] = None
        if self.embedder is not None and item.embedding:
            qv = self.embedder(query)
            if qv:
                try:
                    vector = cosine_similarity(list(qv), list(item.embedding))
                except (ValueError, ZeroDivisionError):
                    vector = None
        recency = recency_score(item.created_at, half_life_days=self.half_life_days)
        return {"keyword": keyword, "vector": vector, "recency": recency}