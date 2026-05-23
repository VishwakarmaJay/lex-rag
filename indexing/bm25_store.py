"""
LexRAG - BM25 Keyword Index (Sprint 2)
Exact keyword search using rank_bm25.

Why BM25 alongside vector search:
- Legal queries often contain exact terms that MUST match precisely
  e.g. "Section 302", "culpable homicide", "non-bailable"
- BM25 guarantees exact term matching where vector search may miss
- Combined (hybrid) retrieval in Sprint 3 uses both

One BM25 index per act, persisted to disk via pickle.
Loaded into memory at query time (fast for legal act sizes).
"""

import os
import re
import pickle
from dataclasses import dataclass, field
from loguru import logger
from rank_bm25 import BM25Okapi
from indexing.chunker import Chunk

# ── Storage path ──────────────────────────────────────────────────────────────
BM25_INDEX_PATH = os.environ.get("LEXRAG_BM25_PATH", "./data/bm25_indexes")


def _tokenize(text: str) -> list[str]:
    """
    Tokenizes text for BM25 indexing.

    Strategy:
    - Lowercase everything
    - Split on whitespace and punctuation
    - Keep legal section numbers intact (302, 66D, 2b)
    - Remove stopwords that don't carry legal meaning
    """
    text = text.lower()

    # Keep section numbers together before splitting
    # e.g. "section 302" → keep "302" as a token
    tokens = re.findall(r'\b[\w]+\b', text)

    # Minimal stopwords — keep most words since legal text is precise
    stopwords = {
        'the', 'a', 'an', 'and', 'or', 'of', 'in', 'to', 'is', 'it',
        'be', 'as', 'at', 'by', 'for', 'on', 'with', 'that', 'this',
        'from', 'are', 'was', 'were', 'has', 'have', 'had', 'not',
        'but', 'if', 'its', 'into', 'than', 'then', 'such', 'any', 'under',
    }
    return [t for t in tokens if t not in stopwords and len(t) > 1]


@dataclass
class BM25Index:
    """
    Wraps BM25Okapi with chunk metadata for result retrieval.
    """
    act_short: str
    act_year: str
    chunk_ids: list[str] = field(default_factory=list)
    chunk_texts: list[str] = field(default_factory=list)
    chunk_metadatas: list[dict] = field(default_factory=list)
    _bm25: BM25Okapi = field(default=None, repr=False)

    def build(self, chunks: list[Chunk]) -> None:
        """
        Builds the BM25 index from a list of chunks.
        Must be called before search().
        """
        self.chunk_ids = [c.chunk_id for c in chunks]
        self.chunk_texts = [c.text for c in chunks]
        self.chunk_metadatas = [c.to_chroma_document()["metadata"] for c in chunks]

        tokenized_corpus = [_tokenize(text) for text in self.chunk_texts]
        self._bm25 = BM25Okapi(tokenized_corpus)
        logger.info(
            f"BM25 index built for {self.act_short}_{self.act_year}: "
            f"{len(chunks)} documents"
        )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        BM25 keyword search.

        Args:
            query: Search query string
            top_k: Number of results to return

        Returns:
            List of result dicts with chunk_id, document, metadata, score
        """
        if self._bm25 is None:
            raise RuntimeError("BM25 index not built. Call build() first.")

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)

        # Get top_k indices sorted by score descending
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only return results with positive score
                results.append({
                    "chunk_id": self.chunk_ids[idx],
                    "document": self.chunk_texts[idx],
                    "metadata": self.chunk_metadatas[idx],
                    "score": round(float(scores[idx]), 4),
                    "source": "bm25"
                })

        return results


class BM25Store:
    """
    Manages BM25 indexes for all acts.
    Persists indexes to disk, loads on demand.
    """

    def __init__(self, index_path: str | None = None):
        if index_path is None:
            index_path = os.environ.get("LEXRAG_BM25_PATH", "./data/bm25_indexes")
        os.makedirs(index_path, exist_ok=True)
        self.index_path = index_path
        self._loaded_indexes: dict[str, BM25Index] = {}
        logger.info(f"BM25Store initialized at: {index_path}")

    def _index_file(self, act_short: str, act_year: str) -> str:
        """Returns the pickle file path for an act's BM25 index."""
        name = f"{act_short.lower()}_{act_year}"
        return os.path.join(self.index_path, f"{name}.pkl")

    def build_and_save(self, chunks: list[Chunk], act_short: str, act_year: str) -> None:
        """
        Builds a BM25 index from chunks and persists it to disk.

        Args:
            chunks: List of Chunk objects for this act
            act_short: e.g. "IPC"
            act_year: e.g. "1860"
        """
        index = BM25Index(act_short=act_short, act_year=act_year)
        index.build(chunks)

        # Save to disk
        file_path = self._index_file(act_short, act_year)
        with open(file_path, 'wb') as f:
            pickle.dump(index, f)

        # Cache in memory
        key = f"{act_short}_{act_year}"
        self._loaded_indexes[key] = index
        logger.info(f"BM25 index saved to: {file_path}")

    def load(self, act_short: str, act_year: str) -> BM25Index | None:
        """
        Loads a BM25 index from disk (or memory cache if already loaded).

        Returns:
            BM25Index or None if not found
        """
        key = f"{act_short}_{act_year}"

        # Return cached version if available
        if key in self._loaded_indexes:
            return self._loaded_indexes[key]

        file_path = self._index_file(act_short, act_year)
        if not os.path.exists(file_path):
            logger.warning(f"BM25 index not found: {file_path}")
            return None

        with open(file_path, 'rb') as f:
            index = pickle.load(f)

        self._loaded_indexes[key] = index
        logger.info(f"BM25 index loaded: {file_path}")
        return index

    def search(
        self,
        query: str,
        act_short: str,
        act_year: str,
        top_k: int = 5
    ) -> list[dict]:
        """
        Search a single act's BM25 index.

        Returns:
            List of result dicts or empty list if index not found
        """
        index = self.load(act_short, act_year)
        if index is None:
            logger.warning(f"No BM25 index for {act_short}_{act_year}")
            return []
        return index.search(query, top_k=top_k)

    def search_all_acts(self, query: str, top_k_per_act: int = 5) -> list[dict]:
        """
        Searches all available BM25 indexes.

        Returns:
            Merged results from all acts, sorted by score descending
        """
        all_results = []
        for filename in os.listdir(self.index_path):
            if not filename.endswith('.pkl'):
                continue
            # Parse act_short and act_year from filename
            name = filename.replace('.pkl', '')
            parts = name.rsplit('_', 1)
            if len(parts) == 2:
                act_short, act_year = parts[0].upper(), parts[1]
            else:
                continue

            results = self.search(query, act_short, act_year, top_k=top_k_per_act)
            for r in results:
                r["act_short"] = act_short
                r["act_year"] = act_year
            all_results.extend(results)

        all_results.sort(key=lambda x: x["score"], reverse=True)
        return all_results

    def index_exists(self, act_short: str, act_year: str) -> bool:
        """Checks if a BM25 index exists on disk for this act."""
        return os.path.exists(self._index_file(act_short, act_year))

    def delete_index(self, act_short: str, act_year: str) -> bool:
        """Deletes a BM25 index from disk and memory cache."""
        key = f"{act_short}_{act_year}"
        file_path = self._index_file(act_short, act_year)

        self._loaded_indexes.pop(key, None)

        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Deleted BM25 index: {file_path}")
            return True
        return False
