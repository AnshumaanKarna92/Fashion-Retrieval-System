from fashion_retrieval.retriever import RetrievalPipeline


def main() -> None:
    pipeline = RetrievalPipeline()
    for query in [
        "yellow raincoat",
        "professional business attire inside a modern office",
        "someone wearing a blue shirt sitting on a park bench",
        "casual weekend outfit",
        "red tie with a white shirt",
    ]:
        result = pipeline.retrieve(query, top_k=5)
        print("=========================================")
        print(f"Query:\n{query}\n")
        print("Results:\n")
        for index, (image_path, score) in enumerate(zip(result.image_paths, result.scores), start=1):
            print(f"{index}. {image_path}\n{score}\n")


if __name__ == "__main__":
    main()