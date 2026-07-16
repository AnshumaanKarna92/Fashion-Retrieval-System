from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .config import RetrievalConfig
from .utils import batch_iterable, load_image, l2_normalize


class ClipEncoder:
    def __init__(self, config: RetrievalConfig) -> None:
        self._config = config
        try:
            import open_clip
        except ImportError as exc:
            raise ImportError("open_clip is required for CLIP encoding") from exc

        device = self._resolve_device(config.device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            config.clip_model_name,
            pretrained=config.clip_pretrained,
        )
        self._model = model.to(device).eval()
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(config.clip_model_name)
        self._device = device

    @property
    def embedding_dim(self) -> int:
        text_projection = getattr(self._model, "text_projection", None)
        if text_projection is not None and hasattr(text_projection, "shape"):
            return int(text_projection.shape[-1])
        output_dim = getattr(getattr(self._model, "visual", None), "output_dim", None)
        if output_dim is None:
            raise RuntimeError("Unable to infer CLIP embedding dimension")
        return int(output_dim)

    def encode_image_paths(self, image_paths: Sequence[Path]) -> np.ndarray:
        if not image_paths:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        embeddings: list[np.ndarray] = []
        for batch in batch_iterable(list(image_paths), self._config.batch_size):
            images = [self._preprocess(load_image(path)) for path in batch]
            batch_tensor = torch.stack(images, dim=0).to(self._device)
            with torch.inference_mode():
                features = self._model.encode_image(batch_tensor)
                features = features.float()
                features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            embeddings.append(features.cpu().numpy().astype(np.float32, copy=False))
        return l2_normalize(np.concatenate(embeddings, axis=0))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        embeddings: list[np.ndarray] = []
        for batch in batch_iterable(list(texts), self._config.batch_size):
            tokens = self._tokenizer(list(batch)).to(self._device)
            with torch.inference_mode():
                features = self._model.encode_text(tokens)
                features = features.float()
                features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            embeddings.append(features.cpu().numpy().astype(np.float32, copy=False))
        return l2_normalize(np.concatenate(embeddings, axis=0))

    def encode_text(self, text: str) -> np.ndarray:
        encoded = self.encode_texts([text])
        if encoded.shape[0] != 1:
            raise RuntimeError("Unexpected text encoding shape")
        return encoded[0]

    def _resolve_device(self, device: str) -> torch.device:
        if device != "auto":
            return torch.device(device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
