"""
LexRAG - Embedder (Sprint 2)
Converts chunk text into dense vector embeddings using
sentence-transformers running fully locally — no API calls, no cost.

Model hierarchy:
  Development : all-MiniLM-L6-v2   (22MB, fast, good enough to start)
  Production  : LEGAL-BERT          (switch in Sprint 3+)

The embedder is stateless — it just takes text and returns vectors.
The vector store (ChromaDB) handles persistence.
"""

from typing import Optional
from loguru import logger
from sentence_transformers import SentenceTransformer
from indexing.chunker import Chunk

# ── Available models ──────────────────────────────────────────────────────────
MODELS = {
    "mini": "all-MiniLM-L6-v2",          # 22MB — fast dev model
    "mpnet": "all-mpnet-base-v2",         # 420MB — better quality
    "legal": "nlpaueb/legal-bert-base-uncased",  # Legal domain model (Sprint 3+)
}

DEFAULT_MODEL = "mini"


class Embedder:
    """
    Wraps sentence-transformers for chunk embedding.
    Lazy-loads the model on first use to avoid startup overhead.
    """

    def __init__(self, model_key: str = DEFAULT_MODEL):
        """
        Args:
            model_key: One of 'mini', 'mpnet', 'legal'
        """
        if model_key not in MODELS:
            raise ValueError(
                f"Unknown model key '{model_key}'. "
                f"Choose from: {list(MODELS.keys())}"
            )
        self.model_key = model_key
        self.model_name = MODELS[model_key]
        self._model: Optional[SentenceTransformer] = None
        logger.info(f"Embedder initialized with model: {self.model_name}")

    def _load_model(self) -> SentenceTransformer:
        """Lazy load — only downloads/loads model when first needed."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}...")
            self._model = SentenceTransformer(self.model_name)
            logger.info("Model loaded.")
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of raw text strings.

        Args:
            texts: List of strings to embed

        Returns:
            List of embedding vectors (list of floats)
        """
        if not texts:
            return []

        model = self._load_model()
        logger.debug(f"Embedding {len(texts)} texts...")
        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=len(texts) > 50,
            convert_to_numpy=True,
            normalize_embeddings=True   # L2 normalize for cosine similarity
        )
        return embeddings.tolist()

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        """
        Embed a list of Chunk objects using chunk.text.

        Args:
            chunks: List of Chunk objects

        Returns:
            List of embedding vectors, same order as input chunks
        """
        texts = [chunk.text for chunk in chunks]
        logger.info(f"Embedding {len(chunks)} chunks with {self.model_name}...")
        vectors = self.embed_texts(texts)
        logger.info(f"Embedding complete. Vector dim: {len(vectors[0]) if vectors else 0}")
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """
        Embed a single query string at retrieval time.
        Uses same model and normalization as chunk embedding
        so similarity scores are comparable.

        Args:
            query: User query string

        Returns:
            Single embedding vector
        """
        vectors = self.embed_texts([query])
        return vectors[0] if vectors else []

    @property
    def embedding_dim(self) -> int:
        """Returns the dimensionality of embeddings for this model."""
        dims = {
            "mini": 384,
            "mpnet": 768,
            "legal": 768,
        }
        return dims.get(self.model_key, 384)
