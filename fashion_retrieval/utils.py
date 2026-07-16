from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Sequence, TypeVar

import numpy as np
from PIL import Image

T = TypeVar("T")


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def iter_image_paths(image_dir: Path, extensions: Sequence[str]) -> list[Path]:
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    suffixes = {extension.lower() for extension in extensions}
    paths = [path for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in suffixes]
    paths.sort()
    if not paths:
        raise ValueError(f"No image files found in: {image_dir}")
    return paths


def batch_iterable(items: Sequence[T], batch_size: int) -> Iterator[Sequence[T]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for index in range(0, len(items), batch_size):
        yield items[index : index + batch_size]


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return vectors / norms


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def save_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))
