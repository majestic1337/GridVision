"""Embedding implementations owned by the indexing subsystem."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from config.constants import DEFAULT_IMAGE_MODEL

try:
    from PIL import Image
except ImportError:  # pragma: no cover - dependency is declared in requirements
    Image = None

logger = logging.getLogger("GridVision_IndexEmbedders")


class ImageEmbedder:
    """Compute normalized CLIP image vectors for the asset indexer."""

    def __init__(
        self,
        model_name: str = DEFAULT_IMAGE_MODEL,
        *,
        model=None,
        enabled: bool = True,
    ):
        self.model_name = model_name
        self.model = model
        if self.model is not None or not enabled:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except Exception:
            logger.warning("sentence-transformers is unavailable; image embedding is disabled")
            return
        try:
            logger.info("Loading image embedding model: %s", model_name)
            self.model = SentenceTransformer(model_name, device="cpu")
        except Exception as exc:
            logger.warning("Failed to load image embedding model %s: %s", model_name, exc)
            self.model = None

    @property
    def active(self) -> bool:
        return self.model is not None and Image is not None

    @property
    def dimension(self) -> Optional[int]:
        if self.model is None:
            return None
        getter = getattr(self.model, "get_sentence_embedding_dimension", None)
        if callable(getter):
            try:
                return int(getter())
            except (TypeError, ValueError):
                pass
        return None

    def encode(self, image_path: Path) -> Optional[List[float]]:
        if not self.active or not image_path.exists():
            return None
        try:
            with Image.open(image_path) as image:
                vector = self.model.encode([image.convert("RGB")], normalize_embeddings=True)
            if len(vector) == 0:
                return None
            values = vector[0]
            return values.tolist() if hasattr(values, "tolist") else [float(value) for value in values]
        except Exception as exc:
            logger.warning("Image embedding failed for %s: %s", image_path, exc)
            return None
