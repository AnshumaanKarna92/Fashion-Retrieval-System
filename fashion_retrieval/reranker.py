from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RetrievalConfig
from .query_understanding import AttributeTerm


@dataclass(frozen=True)
class RerankResult:
    indices: np.ndarray
    scores: np.ndarray


class AttributeAwareReranker:
    def __init__(self, config: RetrievalConfig) -> None:
        self._config = config

    def rerank(
        self,
        candidate_indices: np.ndarray,
        candidate_embeddings: np.ndarray,
        global_scores: np.ndarray,
        attribute_terms: tuple[AttributeTerm, ...],
        attribute_embeddings: np.ndarray | None,
    ) -> RerankResult:
        if candidate_indices.size == 0:
            return RerankResult(indices=candidate_indices, scores=global_scores)
        if attribute_embeddings is None or attribute_embeddings.size == 0 or not attribute_terms:
            return self._sort(candidate_indices, global_scores)

        category_similarities: dict[str, list[np.ndarray]] = {}
        phrase_scores: list[np.ndarray] = []
        for term, term_embedding in zip(attribute_terms, attribute_embeddings, strict=False):
            similarities = (candidate_embeddings @ term_embedding).astype(np.float32)
            category_similarities.setdefault(term.category, []).append(similarities)
            if term.is_phrase:
                phrase_scores.append(similarities)

        category_scores: list[float] = []
        category_weights: list[float] = []
        for category, similarities_list in category_similarities.items():
            stacked_similarities = np.stack(similarities_list, axis=0)
            category_score = stacked_similarities.mean(axis=0)
            category_scores.append(float(self._config.attribute_type_weights.get(category, 1.0)))
            category_weights.append(category_score)

        if category_weights:
            attribute_scores = np.average(
                np.stack(category_weights, axis=0),
                axis=0,
                weights=np.asarray(category_scores, dtype=np.float32),
            ).astype(np.float32)
        else:
            attribute_scores = np.zeros(candidate_embeddings.shape[0], dtype=np.float32)

        if phrase_scores:
            phrase_stack = np.stack(phrase_scores, axis=0)
            if phrase_stack.shape[0] == 1:
                phrase_scores_agg = phrase_stack[0]
            else:
                eps = np.float32(1e-6)
                phrase_scores_agg = np.float32(phrase_stack.shape[0]) / np.sum(1.0 / (phrase_stack + eps), axis=0)
        else:
            phrase_scores_agg = np.zeros(candidate_embeddings.shape[0], dtype=np.float32)

        combined = (
            self._config.rerank_global_weight * global_scores.astype(np.float32)
            + self._config.rerank_attribute_weight * attribute_scores
            + self._config.rerank_phrase_weight * phrase_scores_agg
        )
        return self._sort(candidate_indices, combined)

    def _sort(self, candidate_indices: np.ndarray, scores: np.ndarray) -> RerankResult:
        order = np.lexsort((candidate_indices.astype(np.int64), -scores.astype(np.float64)))
        return RerankResult(indices=candidate_indices[order], scores=scores[order])
