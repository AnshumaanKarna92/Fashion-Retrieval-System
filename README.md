# Fashion Retrieval System

This project implements a text to image fashion retrieval system using CLIP and FAISS. Given a natural language query, the system retrieves the most relevant fashion images from a dataset and then improves the ranking using semantic information extracted from the query.

Instead of relying only on the global CLIP similarity score, the retrieval pipeline performs query understanding, extracts important attributes and reranks the retrieved candidates to better match the user's intent.

## Architecture

```
                Text Query
                     │
                     ▼
          Query Understanding
                     │
      ┌──────────────┼──────────────┐
      │              │              │
 Normalization   Attribute      Phrase
                 Extraction     Binding
      └──────────────┼──────────────┘
                     │
                     ▼
            Query Enrichment
                     │
                     ▼
            CLIP Text Encoder
                     │
                     ▼
           FAISS Similarity Search
                     │
             Top K Candidate Images
                     │
                     ▼
        Attribute Based Reranking
                     │
                     ▼
           Final Retrieved Images
```

## Features

- CLIP based image and text embeddings
- FAISS indexing for efficient retrieval
- Query normalization and enrichment
- Attribute extraction from natural language queries
- Phrase binding for compositional queries
- Attribute based reranking
- Harmonic phrase aggregation for improved ranking

## Project Structure

```
fashion_retrieval/
├── clip_encoder.py
├── config.py
├── faiss_store.py
├── query_understanding.py
├── reranker.py
├── retriever.py
└── utils.py

artifacts/
build_index.py
compare_methods.py
main.py
requirements.txt
test_queries.py
```

## Example Queries

```
yellow raincoat

professional business attire inside a modern office

someone wearing a blue shirt sitting on a park bench

casual weekend outfit

red tie with a white shirt
```

## Comparison

The project includes an evaluation script that compares three retrieval pipelines.

- Vanilla CLIP
- Query Enrichment
- Proposed Retrieval Pipeline

The generated comparison figures are saved in the `results` directory and can be used to visually compare retrieval quality.

## Running the Project

Build the retrieval index

```bash
python build_index.py
```

Run sample queries

```bash
python test_queries.py
```

Generate comparison figures

```bash
python compare_methods.py
```