# LexAI: AI-Powered Legal Case Intelligence System

LexAI is a production-oriented legal case intelligence system for Indian court judgements. It ingests PDF or text judgements, cleans and chunks them, builds sparse and dense retrieval indexes, reranks results, extracts legal entities, answers legal questions with RAG, and explains charges and outcomes in plain language for non-lawyer users.

## Architecture

```text
data/raw PDFs + TXT
  -> data/fetch_data.py cleans and writes data/processed/*.json
  -> data/chunk_documents.py writes data/chunks/chunks.json
  -> embeddings/bm25_index.py builds sparse BM25 index
  -> embeddings/embed_chunks.py creates dense embeddings with W&B tracking
  -> retrieval/faiss_store.py and retrieval/chroma_store.py store vectors
  -> retrieval/hybrid_retriever.py fuses BM25 and dense scores
  -> retrieval/reranker.py reranks candidates
  -> ner/* extracts legal entities
  -> rag/* answers questions and explains outcomes
  -> api/main.py exposes FastAPI endpoints
```

## Why LexAI Is More Than Keyword Search

Keyword search is good at exact legal citations such as `Section 420 IPC`, but it can miss semantically similar facts. LexAI combines BM25 for exact terms, dense embeddings for meaning, score fusion for hybrid retrieval, cross-encoder reranking for precision, NER for legal structure, and a plain-language layer for accessible explanations.

## Setup

```bash
git clone <repo-url>
cd lexai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Optional environment variables:

```text
WANDB_API_KEY=...
HF_TOKEN=...
OPENAI_API_KEY=...
DATA_DIR=data
FAISS_INDEX_PATH=faiss_index/legal_chunks.index
CHROMA_DB_PATH=chroma_db
```

Optional spaCy model:

```bash
python -m spacy download en_core_web_sm
```

The code runs in degraded mode when API keys or model downloads are unavailable. In this local build, Legal-BERT and the cross-encoder may fall back because of disk/cache limits.

## Phase Scripts

```bash
python data/fetch_data.py
python data/chunk_documents.py
python embeddings/bm25_index.py
python embeddings/embed_chunks.py
python retrieval/faiss_store.py
python retrieval/chroma_store.py
python retrieval/hybrid_retriever.py
python retrieval/reranker.py
python ner/prepare_ner_data.py
python ner/train_ner.py
python ner/ner_pipeline.py
python rag/plain_language.py
python rag/rag_chain.py
python rag/agent.py
python embeddings/evaluate_retrieval.py
```

## API

Start the backend:

```bash
uvicorn api.main:app --reload
```

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Component health status |
| POST | `/search` | Hybrid search, reranking, and NER over retrieved chunks |
| POST | `/qa` | Agentic RAG answer with sources |
| POST | `/entities` | Extract entities for a `doc_id` |
| POST | `/explain` | Explain IPC/BNS charges in plain language |

Example search request:

```json
{
  "query": "Section 420 IPC forged bank approval letter",
  "top_k": 3,
  "alpha": 0.5
}
```

Example output shape:

```json
{
  "query": "Section 420 IPC forged bank approval letter",
  "results": [
    {
      "chunk_id": "state_vs_arjun_mehta_chunk_5",
      "doc_id": "state_vs_arjun_mehta",
      "text": "Use of the forged approval letter...",
      "score": 0.37,
      "entities": {"IPC_SECTION": ["Section 471 IPC"]}
    }
  ],
  "latency_ms": 120.5
}
```

## Evaluation

Run:

```bash
python embeddings/evaluate_retrieval.py
```

The sample corpus currently reports BM25, dense, hybrid, and hybrid plus reranked metrics for 15 manual query-relevance pairs. W&B logging is enabled automatically when `WANDB_API_KEY` is set.

W&B dashboard: `<add-your-wandb-dashboard-link>`

## Tests And Linting

```bash
python -m pytest -q
python -m ruff check .
```

GitHub Actions runs pytest with coverage and ruff on pushes to `main` and pull requests.

## Limitations

The included data is synthetic and tiny, so retrieval metrics are illustrative rather than benchmark-grade. The NER fallback is pattern-based when spaCy is unavailable. Legal-BERT, ChromaDB, FAISS, and cross-encoder components are implemented, but production deployments should provide persistent storage, enough model cache space, stronger observability, and real annotated Indian legal datasets.

## Future Improvements

- Fine-tune Legal-BERT NER on real judgement annotations.
- Add citation-aware judgement parsers for courts with consistent formats.
- Add role-based access, audit logs, and document-level permissions.
- Add calibration dashboards for retrieval quality by court, offence, and outcome.
- Expand plain-language explanations with verified statutory penalty references.
