"""
LexRAG - Vector Store (Sprint 2)
ChromaDB wrapper that maintains one collection per uploaded act.

Design decisions:
- One ChromaDB collection per act (e.g. 'ipc_1860', 'ita_2000')
- Collection names are sanitized act identifiers
- Embeddings are stored externally (we pass them in) so we control
  the embedding model and can swap it without re-creating the DB
- Metadata stored with every chunk for filtered retrieval

ChromaDB persists to disk at CHROMA_DB_PATH.
No server needed — runs as an embedded library.
"""

import re
import os
import chromadb
from chromadb.config import Settings
from loguru import logger
from indexing.chunker import Chunk

# ── Storage path ──────────────────────────────────────────────────────────────
CHROMA_DB_PATH = os.environ.get("LEXRAG_CHROMA_PATH", "./data/chroma_db")


def _sanitize_collection_name(act_short: str, act_year: str) -> str:
    """
    ChromaDB collection names must be 3-63 chars,
    start/end with alphanumeric, only contain alphanumeric and underscores.
    e.g. "IPC" + "1860" → "ipc_1860"
    """
    name = f"{act_short}_{act_year}".lower()
    name = re.sub(r'[^a-z0-9_]', '_', name)
    name = re.sub(r'_+', '_', name)
    name = name.strip('_')
    # Ensure minimum length
    if len(name) < 3:
        name = f"act_{name}"
    return name[:63]  # ChromaDB max length


class VectorStore:
    """
    Manages ChromaDB collections for LexRAG.
    One collection = one act.
    """

    def __init__(self, db_path: str | None = None):
        """
        Args:
            db_path: Directory where ChromaDB persists data.
                     Defaults to LEXRAG_CHROMA_PATH env var (resolved at call time).
        """
        if db_path is None:
            db_path = os.environ.get("LEXRAG_CHROMA_PATH", "./data/chroma_db")
        os.makedirs(db_path, exist_ok=True)
        self.db_path = db_path
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        logger.info(f"VectorStore initialized at: {db_path}")

    def _get_or_create_collection(self, collection_name: str):
        """Gets existing collection or creates a new one."""
        return self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )

    def collection_name_for(self, act_short: str, act_year: str) -> str:
        """Returns the collection name for a given act."""
        return _sanitize_collection_name(act_short, act_year)

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        act_short: str,
        act_year: str
    ) -> str:
        """
        Upserts chunks with their embeddings into the act's collection.
        Uses upsert (not add) so re-ingesting the same act is safe.

        Args:
            chunks: List of Chunk objects
            embeddings: Corresponding embedding vectors (same order)
            act_short: e.g. "IPC"
            act_year: e.g. "1860"

        Returns:
            Collection name used
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                f"must have the same length"
            )

        collection_name = _sanitize_collection_name(act_short, act_year)
        collection = self._get_or_create_collection(collection_name)

        # Build ChromaDB batch
        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            doc = chunk.to_chroma_document()
            ids.append(doc["id"])
            documents.append(doc["document"])
            metadatas.append(doc["metadata"])

        # ChromaDB upsert in batches of 500 (avoid memory issues)
        batch_size = 500
        total = len(ids)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )
            logger.debug(f"Upserted batch {start}:{end} into '{collection_name}'")

        count = collection.count()
        logger.info(
            f"Upsert complete: {total} chunks → collection '{collection_name}' "
            f"(total in collection: {count})"
        )
        return collection_name

    def query(
        self,
        query_embedding: list[float],
        act_short: str,
        act_year: str,
        top_k: int = 5
    ) -> list[dict]:
        """
        Semantic search in a single act's collection.

        Args:
            query_embedding: Embedded query vector
            act_short: Act to search in
            act_year: Act year
            top_k: Number of results to return

        Returns:
            List of result dicts with keys:
            chunk_id, document, metadata, distance, score
        """
        collection_name = _sanitize_collection_name(act_short, act_year)

        try:
            collection = self.client.get_collection(collection_name)
        except Exception:
            logger.warning(f"Collection '{collection_name}' not found.")
            return []

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        # Format results
        formatted = []
        if results and results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i]
                # Convert cosine distance to similarity score (0-1)
                score = 1.0 - distance
                formatted.append({
                    "chunk_id": chunk_id,
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": distance,
                    "score": round(score, 4),
                    "source": "semantic"
                })

        return formatted

    def query_all_acts(
        self,
        query_embedding: list[float],
        top_k_per_act: int = 5
    ) -> list[dict]:
        """
        Queries ALL act collections simultaneously.
        Results are tagged with their source act and returned merged.

        Args:
            query_embedding: Embedded query vector
            top_k_per_act: How many results to fetch per act

        Returns:
            Merged list of results from all acts, sorted by score descending
        """
        collections = self.client.list_collections()
        all_results = []

        for collection_obj in collections:
            name = collection_obj.name
            # Parse act_short and act_year back from collection name
            # collection name format: "ipc_1860" → act_short="ipc", act_year="1860"
            parts = name.rsplit('_', 1)
            if len(parts) == 2:
                act_short, act_year = parts[0].upper(), parts[1]
            else:
                act_short, act_year = name.upper(), "0000"

            results = self.query(
                query_embedding=query_embedding,
                act_short=act_short,
                act_year=act_year,
                top_k=top_k_per_act
            )
            # Tag each result with its source collection
            for r in results:
                r["collection"] = name
            all_results.extend(results)

        # Sort by score descending
        all_results.sort(key=lambda x: x["score"], reverse=True)
        return all_results

    def get_chunk_by_id(self, chunk_id: str, act_short: str, act_year: str) -> dict | None:
        """
        Fetches a specific chunk by its ID.
        Used for cross-reference expansion in Sprint 3.

        Returns:
            Chunk dict or None if not found
        """
        collection_name = _sanitize_collection_name(act_short, act_year)
        try:
            collection = self.client.get_collection(collection_name)
            result = collection.get(
                ids=[chunk_id],
                include=["documents", "metadatas"]
            )
            if result["ids"]:
                return {
                    "chunk_id": result["ids"][0],
                    "document": result["documents"][0],
                    "metadata": result["metadatas"][0],
                }
        except Exception as e:
            logger.warning(f"Error fetching chunk {chunk_id}: {e}")
        return None

    def list_acts(self) -> list[dict]:
        """
        Returns all indexed acts as a list of dicts.

        Returns:
            List of {collection_name, chunk_count} dicts
        """
        collections = self.client.list_collections()
        return [
            {
                "collection_name": c.name,
                "chunk_count": self.client.get_collection(c.name).count()
            }
            for c in collections
        ]

    def delete_act(self, act_short: str, act_year: str) -> bool:
        """
        Removes an act's collection entirely.

        Returns:
            True if deleted, False if collection didn't exist
        """
        collection_name = _sanitize_collection_name(act_short, act_year)
        try:
            self.client.delete_collection(collection_name)
            logger.info(f"Deleted collection: {collection_name}")
            return True
        except Exception:
            logger.warning(f"Collection '{collection_name}' not found for deletion.")
            return False

    def collection_exists(self, act_short: str, act_year: str) -> bool:
        """Checks if an act's collection already exists."""
        collection_name = _sanitize_collection_name(act_short, act_year)
        try:
            self.client.get_collection(collection_name)
            return True
        except Exception:
            return False
