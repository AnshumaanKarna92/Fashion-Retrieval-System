from __future__ import annotations

from pathlib import Path

import numpy as np

from fashion_retrieval.clip_encoder import ClipEncoder
from fashion_retrieval.config import RetrievalConfig
from fashion_retrieval.faiss_store import FaissStore
from fashion_retrieval.utils import ensure_directory, iter_image_paths


def main() -> None:
    config = RetrievalConfig()
    encoder = ClipEncoder(config)

    image_paths = iter_image_paths(config.dataset_dir, config.image_extensions)
    print(f"Found {len(image_paths)} images")
    print("Encoding images...")
    embeddings = encoder.encode_image_paths(image_paths)

    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss is required for indexing") from exc

    print("Building FAISS index...")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype(np.float32, copy=False))

    print("Saving artifacts...")
    artifact_dir = ensure_directory(config.artifact_dir)
    store = FaissStore(index=index, embeddings=embeddings, image_paths=[str(path) for path in image_paths])
    store.save(artifact_dir)

    print("Done.")


if __name__ == "__main__":
    main()