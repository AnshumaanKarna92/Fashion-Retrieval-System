from __future__ import annotations

from dataclasses import dataclass

from .clip_encoder import ClipEncoder
from .config import RetrievalConfig
from .faiss_store import FaissStore
from .query_understanding import QueryUnderstanding
from .reranker import AttributeAwareReranker


@dataclass(frozen=True)
class RetrievalResult:
    image_paths: list[str]
    scores: list[float]


class RetrievalPipeline:
    def __init__(self, config: RetrievalConfig | None = None) -> None:
        self._config = config or RetrievalConfig()
        self._encoder = ClipEncoder(self._config)
        self._store = FaissStore.load(self._config.artifact_dir)
        self._query_understanding = QueryUnderstanding(self._config)
        self._reranker = AttributeAwareReranker(self._config)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        if top_k <= 0:
            return RetrievalResult(image_paths=[], scores=[])

        if self._config.enable_query_enrichment:
            plan = self._query_understanding.parse(query)
            query_text = plan.enriched_query
        else:
            plan = None
            query_text = query

        query_embedding = self._encoder.encode_text(query_text)
        candidate_indices, global_scores = self._store.search(query_embedding, self._config.initial_retrieval_k)
        if candidate_indices.size == 0:
            return RetrievalResult(image_paths=[], scores=[])

        if self._config.disable_reranking:
            selected = candidate_indices[: min(top_k, candidate_indices.shape[0])]
            selected_scores = global_scores[: min(top_k, global_scores.shape[0])]
            image_paths = [self._store.image_path(int(index)) for index in selected]
            return RetrievalResult(image_paths=image_paths, scores=[float(score) for score in selected_scores])
        if plan is None:
            plan = self._query_understanding.parse(query)
        candidate_embeddings = self._store.candidate_embeddings(candidate_indices)
        attribute_terms = plan.terms[: self._config.max_attributes]
        attribute_texts = [self._attribute_prompt(term) for term in attribute_terms]
        attribute_embeddings = self._encoder.encode_texts(attribute_texts) if attribute_texts else None
        reranked = self._reranker.rerank(
            candidate_indices=candidate_indices,
            candidate_embeddings=candidate_embeddings,
            global_scores=global_scores,
            attribute_terms=attribute_terms,
            attribute_embeddings=attribute_embeddings,
        )

        selected = reranked.indices[: min(top_k, reranked.indices.shape[0])]
        selected_scores = reranked.scores[: min(top_k, reranked.scores.shape[0])]
        image_paths = [self._store.image_path(int(index)) for index in selected]
        return RetrievalResult(image_paths=image_paths, scores=[float(score) for score in selected_scores])

    def _attribute_prompt(self, term) -> str:
        if term.category == "color":
            return f"{term.text} color"
        if term.category == "garment":
            return f"{term.text} garment"
        if term.category == "scene":
            return f"{term.text} scene"
        if term.category == "style":
            return f"{term.text} clothing style"
        if term.category == "object":
            return f"{term.text} object"
        if term.category == "action":
            return f"{term.text} action"
        return term.text


_DEFAULT_PIPELINE: RetrievalPipeline | None = None


def retrieve(query: str, top_k: int = 5) -> list[str]:
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = RetrievalPipeline()
    return _DEFAULT_PIPELINE.retrieve(query, top_k=top_k).image_paths
