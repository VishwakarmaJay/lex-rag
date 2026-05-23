"""
LexRAG API - Shared dependencies and process-wide state.

Holds readiness flags populated by the app lifespan (main.py) and a helper
for the PDF upload temp directory. No central Settings class — env vars are
read where needed, consistent with the rest of the codebase.
"""

import os
import tempfile
from dataclasses import dataclass, field


@dataclass
class Readiness:
    """Set during app startup; surfaced by GET /health."""
    models_loaded: bool = False
    llm_ready: bool = False
    errors: list[str] = field(default_factory=list)


# Process-wide readiness, mutated by the lifespan startup in main.py.
readiness = Readiness()


def upload_dir() -> str:
    """Directory for temporarily storing uploaded PDFs before ingestion."""
    path = os.environ.get("LEXRAG_UPLOAD_DIR", os.path.join(tempfile.gettempdir(), "lexrag_uploads"))
    os.makedirs(path, exist_ok=True)
    return path
