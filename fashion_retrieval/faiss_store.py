from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .utils import load_json, save_json


@dataclass(frozen=True)
class FaissArtifacts:
    index_path: Path
    embeddings_path: Path
    metadata_path: Path


class FaissStore:
    def __init__(self, index: object, embeddings: np.ndarray, image_paths: Sequence[str]) -> None:
        self._index = index
        self._embeddings = embeddings.astype(np.float32, copy=False)
        self._image_paths = tuple(image_paths)

    @property
    def embeddings(self) -> np.ndarray:
        return self._embeddings

    @property
    def image_paths(self) -> tuple[str, ...]:
        return self._image_paths

    @classmethod
    def load(cls, artifact_dir: Path) -> "FaissStore":
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("faiss is required for retrieval") from exc

        artifacts = cls._artifacts(artifact_dir)
        if not artifacts.index_path.exists():
            raise FileNotFoundError(f"Missing FAISS index: {artifacts.index_path}")
        if not artifacts.embeddings_path.exists():
            raise FileNotFoundError(f"Missing embeddings file: {artifacts.embeddings_path}")
        if not artifacts.metadata_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {artifacts.metadata_path}")

        index = faiss.read_index(str(artifacts.index_path))
        embeddings = np.load(artifacts.embeddings_path)
        metadata = load_json(artifacts.metadata_path)
        if not isinstance(metadata, dict) or "image_paths" not in metadata:
            raise ValueError(f"Invalid metadata file: {artifacts.metadata_path}")
        image_paths = metadata["image_paths"]
        if not isinstance(image_paths, list):
            raise ValueError(f"Invalid image path metadata: {artifacts.metadata_path}")
        return cls(index=index, embeddings=embeddings, image_paths=image_paths)

    def save(self, artifact_dir: Path) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("faiss is required for indexing") from exc

        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifacts = self._artifacts(artifact_dir)
        faiss.write_index(self._index, str(artifacts.index_path))
        np.save(artifacts.embeddings_path, self._embeddings)
        save_json(
            artifacts.metadata_path,
            {
                "image_paths": list(self._image_paths),
                "num_images": len(self._image_paths),
                "embedding_dim": int(self._embeddings.shape[1]),
            },
        )

    def search(self, query_embedding: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        scores, indices = self._index.search(query, min(top_k, len(self._image_paths)))
        return indices[0].astype(np.int64, copy=False), scores[0].astype(np.float32, copy=False)

    def candidate_embeddings(self, indices: np.ndarray) -> np.ndarray:
        return self._embeddings[indices]

    def image_path(self, index: int) -> str:
        return self._image_paths[index]

    @staticmethod
    def _artifacts(artifact_dir: Path) -> FaissArtifacts:
        return FaissArtifacts(
            index_path=artifact_dir / "index.faiss",
            embeddings_path=artifact_dir / "embeddings.npy",
            metadata_path=artifact_dir / "metadata.json",
        )
