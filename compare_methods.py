from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from fashion_retrieval.config import RetrievalConfig
from fashion_retrieval.retriever import RetrievalPipeline


QUERIES = [
    "yellow raincoat",
    "professional business attire inside a modern office",
    "someone wearing a blue shirt sitting on a park bench",
    "casual weekend outfit",
    "red tie with a white shirt",
]


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def create_pipeline(
    *,
    enable_query_enrichment: bool,
    disable_reranking: bool,
) -> RetrievalPipeline:
    config = RetrievalConfig(
        enable_query_enrichment=enable_query_enrichment,
        disable_reranking=disable_reranking,
    )
    return RetrievalPipeline(config)


vanilla_pipeline = create_pipeline(
    enable_query_enrichment=False,
    disable_reranking=True,
)

enriched_pipeline = create_pipeline(
    enable_query_enrichment=True,
    disable_reranking=True,
)

proposed_pipeline = create_pipeline(
    enable_query_enrichment=True,
    disable_reranking=False,
)

ROW_LABELS = [
    "Vanilla CLIP",
    "Query Enrichment",
    "Proposed Method",
]


def run_pipeline(
    pipeline: RetrievalPipeline,
    query: str,
):
    return pipeline.retrieve(query, top_k=5)


def draw_row(
    axes,
    row: int,
    title: str,
    image_paths,
    scores,
):
    axes[row][0].set_ylabel(
        title,
        fontsize=12,
        fontweight="bold",
        rotation=90,
        labelpad=20,
    )

    for col in range(5):
        ax = axes[row][col]
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)

        if col >= len(image_paths):
            continue

        image = Image.open(image_paths[col]).convert("RGB")
        ax.imshow(image)

        if col < len(scores):
            ax.set_xlabel(
                f"{scores[col]:.3f}",
                fontsize=9,
            )

def save_comparison(query: str) -> None:
    vanilla = run_pipeline(vanilla_pipeline, query)
    enriched = run_pipeline(enriched_pipeline, query)
    proposed = run_pipeline(proposed_pipeline, query)

    methods = [
        vanilla,
        enriched,
        proposed,
    ]

    fig, axes = plt.subplots(
        3,
        5,
        figsize=(15, 9),
    )

    fig.suptitle(
        query,
        fontsize=18,
        fontweight="bold",
    )

    for row, (label, result) in enumerate(zip(ROW_LABELS, methods)):
        draw_row(
            axes=axes,
            row=row,
            title=label,
            image_paths=result.image_paths,
            scores=result.scores,
        )

    plt.tight_layout(rect=[0.03, 0.03, 1, 0.95])

    filename = (
        query.lower()
        .replace(" ", "_")
        .replace("/", "_")
    )

    plt.savefig(
        RESULTS_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:
    for query in QUERIES:
        print(f"Generating comparison for: {query}")
        save_comparison(query)

    print("\nDone! Comparison figures saved in 'results/'.")


if __name__ == "__main__":
    main()