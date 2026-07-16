from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clip_encoder import ClipEncoder
from .config import RetrievalConfig
from .faiss_store import FaissStore
from .utils import ensure_directory, iter_image_paths


@dataclass(frozen=True)
class IndexBuildResult:
    artifact_dir: Path
    num_images: int


class ImageIndexer:
    def __init__(self, config: RetrievalConfig | None = None) -> None:
        self._config = config or RetrievalConfig()
        self._encoder = ClipEncoder(self._config)

    def build(self, image_dir: Path | str, artifact_dir: Path | str | None = None) -> IndexBuildResult:
        source_dir = Path(image_dir)
        output_dir = ensure_directory(Path(artifact_dir) if artifact_dir is not None else self._config.artifact_dir)
        image_paths = iter_image_paths(source_dir, self._config.image_extensions)
        embeddings = self._encoder.encode_image_paths(image_paths)
        if embeddings.shape[0] != len(image_paths):
            raise RuntimeError("Image embedding count does not match the number of image paths")

        try:
            import faiss
        except ImportError as exc:
            raise ImportError("faiss is required for indexing") from exc

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings.astype(np.float32, copy=False))
        store = FaissStore(index=index, embeddings=embeddings, image_paths=[str(path) for path in image_paths])
        store.save(output_dir)
        return IndexBuildResult(artifact_dir=output_dir, num_images=len(image_paths))
