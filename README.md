# Module 8 Integration — Retrieval-Augmented Service
## Overview
 This project implements a small RAG service that answers questions using retrieved context from Weaviate.
 The pipeline retrieves the top 5 relevant Stack Exchange posts with hybrid search,builds a context-injected prompt, generates an answer with "google/flan-t5-base", and evaluates the result using answer keyword recall, borderline abstention rate, and groundedness. 
 The goal is to follow the required methodology exactly, not to force a high score.


## Setup

1. First, start Weaviate locally:
   ```bash
   docker run -d --name weaviate-int \
     -p 8080:8080 \
     -e DEFAULT_VECTORIZER_MODULE=none \
     -e ENABLE_MODULES= \
     -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
     semitechnologies/weaviate:1.24.10
   ```

2. Install dependencies (cached from the lab — should be fast):
   ```bash
   pip install -r requirements.txt
   ```

3. Ingest the corpus once (idempotent — safe to re-run):
   ```bash
   python ingest.py
   ```

4. Implement `rag_service.py` (the 6 functions: `retrieve`, `build_prompt`,
   `generate`, `rag_pipeline`, `groundedness_score`, `evaluate_rag`).

5. Replace the `pytest.fail(...)` stubs in `tests/test_rag.py` with real
   assertions (3 required tests).

6. Run the autograder locally:
   ```bash
   pytest tests/ -v
   ```
## How to run it

Example pipeline call:
from rag_service import rag_pipeline

result = rag_pipeline("What is semantic search?", k=5)
print(result)

The response is a dictionary with this shape:

{
    "query": "...",
    "answer": "...",
    "contexts": [
        {
            "doc_id": "...",
            "title": "...",
            "answer_text": "..."
        }
    ],
    "prompt": "..."
}

To run the evaluation:

python rag_service.py 

## Eval output

My evaluation result:

answer_keyword_recall_main: 0.0
borderline_abstain_rate: 1.0
mean_groundedness_main: 0.0
mean_groundedness_borderline: 0.0

Example answerable row:

{
    "row_index": 0,
    "difficulty": "single_fact",
    "question": "What is the fastboot command parameter '-i 0x0fce' used for when unlocking an HTC bootloader?",
    "answer": "I don't know",
    "groundedness": 0.0,
    "matched_keywords": []
}

Example borderline row:

{
    "row_index": 25,
    "difficulty": "borderline",
    "question": "What is the exact kernel build number recommended for backing up a non-rooted Android 4.0.3 ROM in this corpus?",
    "answer": "I don't know.",
    "groundedness": 0.0,
    "abstained": True
}

## Known limitations
The expected answer_keyword_recall_main baseline is low because flan-t5-base often abstains instead of answering under the required prompt.
The model has a 512-token input limit, so useful retrieved context may be truncated before generation.
The groundedness_score metric uses word overlap, so it can miss correct paraphrases.
The STOPWORDS list is English-only, so groundedness may not work well for other languages.
The service depends on Weaviate running locally and the corpus being correctly ingested.


