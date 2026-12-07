"""tiny-mem — local-first memory for AI agents.

Zero dependencies. JSON, vector, or hybrid backends.

>>> from tiny_mem import HybridMemory, HashEmbedder
>>> mem = HybridMemory(embedder=HashEmbedder(dim=64))
>>> mem.add("the quick brown fox")
>>> [r.text for r in mem.recall("fast fox")]
"""
from .backends import HybridMemory, JSONMemory, VectorMemory
from .core import (
    Embedder,
    Memory,
    MemoryItem,
    MemoryScope,
    RecallResult,
)
from .embedders import (
    HashEmbedder,
    OpenAIEmbedder,
    cosine_similarity,
    l2_distance,
    recency_score,
)
from .store import SQLiteStore

__version__ = "0.1.0"

__all__ = [
    "Embedder",
    "HashEmbedder",
    "HybridMemory",
    "JSONMemory",
    "Memory",
    "MemoryItem",
    "MemoryScope",
    "OpenAIEmbedder",
    "RecallResult",
    "SQLiteStore",
    "VectorMemory",
    "__version__",
    "cosine_similarity",
    "l2_distance",
    "recency_score",
]
