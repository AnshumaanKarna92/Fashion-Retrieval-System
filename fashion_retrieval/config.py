from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


def _default_artifact_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "artifacts"


def _default_dataset_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "dataset" / "test"


@dataclass(frozen=True)
class RetrievalConfig:
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "openai"
    device: str = "auto"
    batch_size: int = 64
    initial_retrieval_k: int = 50
    disable_reranking: bool = False
    enable_query_enrichment: bool = True
    phrase_attribute_weight: float = 1.15
    rerank_global_weight: float = 0.65
    rerank_attribute_weight: float = 0.35
    rerank_phrase_weight: float = 0.15
    attribute_type_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "color": 1.1,
            "garment": 1.7,
            "style": 1.0,
            "scene": 0.9,
            "object": 0.8,
            "action": 0.6,
        }
    )
    max_attributes: int = 8
    dataset_dir: Path = field(default_factory=_default_dataset_dir)
    image_extensions: tuple[str, ...] = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tif",
        ".tiff",
    )
    artifact_dir: Path = field(default_factory=_default_artifact_dir)
