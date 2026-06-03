# API reference

This reference documents the LexAI FastAPI surface for health checks, legal search, agentic RAG question answering, document-level entity extraction, and plain-language charge explanation.

## GET /health

Return component health status for the LexAI API.

### Request body

No request body is required.

### Response body

| Field | Type | Description |
| --- | --- | --- |
| `status` | `string` | Overall API status. |
| `components` | `object` | Component readiness flags keyed by component name. |
| `components.hybrid_retriever` | `boolean` | Whether the hybrid retriever is initialized. |
| `components.reranker` | `boolean` | Whether the reranker is initialized. |
| `components.rag_agent` | `boolean` | Whether the RAG agent is initialized. |
| `components.ner_pipeline` | `boolean` | Whether the NER pipeline is initialized. |
| `components.plain_language` | `boolean` | Whether the plain-language explanation layer is initialized. |

### Example request

```json
{}
```

### Example response

```json
{
  "status": "ok",
  "components": {
    "hybrid_retriever": true,
    "reranker": true,
    "rag_agent": true,
    "ner_pipeline": true,
    "plain_language": true
  }
}
```

## POST /search

Run hybrid BM25 and dense retrieval, rerank candidates, and enrich returned chunks with legal NER entities.

### Request body

| Field | Type | Required | Description | Default |
| --- | --- | --- | --- | --- |
| `query` | `string` | Required | Natural-language legal search query. | N/A |
| `top_k` | `integer` | Optional | Number of reranked chunks to return. Must be between 1 and 50. | `5` |
| `alpha` | `number` | Optional | Dense-score fusion weight. `1 - alpha` is applied to BM25 scores. Must be between 0.0 and 1.0. | `0.5` |

### Response body

| Field | Type | Description |
| --- | --- | --- |
| `query` | `string` | Echo of the submitted query. |
| `results` | `array<object>` | Ranked retrieved chunks. |
| `results[].chunk_id` | `string` | Unique chunk identifier. |
| `results[].doc_id` | `string` | Source judgement document identifier. |
| `results[].text` | `string` | Retrieved judgement chunk text. |
| `results[].score` | `number` | Final reranking score when available, otherwise fused retrieval score. |
| `results[].entities` | `object` | NER entities extracted from the returned chunk. |
| `results[].entities.IPC_SECTION` | `array<string>` | Extracted IPC section mentions. |
| `results[].entities.BNS_SECTION` | `array<string>` | Extracted BNS section mentions. |
| `results[].entities.PARTY_PETITIONER` | `array<string>` | Extracted petitioner or appellant party names. |
| `results[].entities.PARTY_RESPONDENT` | `array<string>` | Extracted respondent party names. |
| `results[].entities.COURT_NAME` | `array<string>` | Extracted court names. |
| `results[].entities.CASE_OUTCOME` | `array<string>` | Extracted outcome labels or phrases. |
| `results[].entities.DATE_JUDGEMENT` | `array<string>` | Extracted judgement dates. |
| `results[].entities.JUDGE_NAME` | `array<string>` | Extracted judge names. |
| `latency_ms` | `number` | End-to-end endpoint latency in milliseconds. |

### Example request

```json
{
  "query": "Section 420 IPC forged bank approval letter",
  "top_k": 3,
  "alpha": 0.5
}
```

### Example response

```json
{
  "query": "Section 420 IPC forged bank approval letter",
  "results": [
    {
      "chunk_id": "state_vs_arjun_mehta_chunk_003",
      "doc_id": "state_vs_arjun_mehta",
      "text": "The prosecution alleged that the accused used forged bank approval letters to induce release of funds. The court considered charges under Section 420 IPC and Section 468 IPC.",
      "score": 0.8731,
      "entities": {
        "IPC_SECTION": ["Section 420 IPC", "Section 468 IPC"],
        "BNS_SECTION": [],
        "PARTY_PETITIONER": ["State"],
        "PARTY_RESPONDENT": ["Arjun Mehta"],
        "COURT_NAME": [],
        "CASE_OUTCOME": ["convicted"],
        "DATE_JUDGEMENT": [],
        "JUDGE_NAME": []
      }
    }
  ],
  "latency_ms": 128.42
}
```

## POST /qa

Answer a legal question using the agentic RAG workflow and return cited source identifiers.

### Request body

| Field | Type | Required | Description | Default |
| --- | --- | --- | --- | --- |
| `question` | `string` | Required | Natural-language legal question. | N/A |
| `top_k` | `integer` | Optional | Requested number of source chunks for RAG retrieval. Must be between 1 and 20. | `5` |

### Response body

| Field | Type | Description |
| --- | --- | --- |
| `question` | `string` | Echo of the submitted question. |
| `answer` | `string` | RAG or agent-generated answer grounded in retrieved judgement chunks. |
| `sources` | `array<string>` | Source identifiers formatted as `doc_id:chunk_id`. |
| `plain_language_summary` | `string` | Plain-English summary generated from the answer. |
| `latency_ms` | `number` | End-to-end endpoint latency in milliseconds. |

### Example request

```json
{
  "question": "Can criticism of government policy be treated as sedition?",
  "top_k": 5
}
```

### Example response

```json
{
  "question": "Can criticism of government policy be treated as sedition?",
  "answer": "Based on the retrieved judgement chunks, criticism of government policy is not treated as sedition unless the facts show incitement to violence or public disorder. The cited sources should be reviewed for the exact holding.",
  "sources": [
    "union_vs_kavita_rao:union_vs_kavita_rao_chunk_002",
    "state_vs_farhan_ali:state_vs_farhan_ali_chunk_005"
  ],
  "plain_language_summary": "In plain English, the court record suggests that protected criticism and punishable incitement are treated differently, and the practical result depends on the facts in the cited judgement chunks.",
  "latency_ms": 214.77
}
```

## POST /entities

Extract legal entities from all chunks associated with a document ID.

### Request body

| Field | Type | Required | Description | Default |
| --- | --- | --- | --- | --- |
| `doc_id` | `string` | Required | Source judgement document identifier. | N/A |

### Response body

| Field | Type | Description |
| --- | --- | --- |
| `doc_id` | `string` | Echo of the submitted document identifier. |
| `entities` | `object` | Aggregated entities extracted across all chunks for the document. |
| `entities.IPC_SECTION` | `array<string>` | Extracted IPC section mentions. |
| `entities.BNS_SECTION` | `array<string>` | Extracted BNS section mentions. |
| `entities.PARTY_PETITIONER` | `array<string>` | Extracted petitioner or appellant party names. |
| `entities.PARTY_RESPONDENT` | `array<string>` | Extracted respondent party names. |
| `entities.COURT_NAME` | `array<string>` | Extracted court names. |
| `entities.CASE_OUTCOME` | `array<string>` | Extracted outcome labels or phrases. |
| `entities.DATE_JUDGEMENT` | `array<string>` | Extracted judgement dates. |
| `entities.JUDGE_NAME` | `array<string>` | Extracted judge names. |

### Example request

```json
{
  "doc_id": "state_vs_arjun_mehta"
}
```

### Example response

```json
{
  "doc_id": "state_vs_arjun_mehta",
  "entities": {
    "IPC_SECTION": ["Section 420 IPC", "Section 468 IPC", "Section 471 IPC"],
    "BNS_SECTION": [],
    "PARTY_PETITIONER": ["State"],
    "PARTY_RESPONDENT": ["Arjun Mehta"],
    "COURT_NAME": ["High Court of Delhi"],
    "CASE_OUTCOME": ["convicted"],
    "DATE_JUDGEMENT": ["12 March 2021"],
    "JUDGE_NAME": ["Justice R. K. Sharma"]
  }
}
```

## POST /explain

Explain IPC or BNS charges in plain language using charge labels and case context.

### Request body

| Field | Type | Required | Description | Default |
| --- | --- | --- | --- | --- |
| `ipc_sections` | `array<string>` | Required | IPC or BNS charge labels to explain. The API field name is `ipc_sections` even when BNS sections are included. | N/A |
| `context` | `string` | Required | Case facts or judgement excerpt used to tailor the explanation. | N/A |

### Response body

| Field | Type | Description |
| --- | --- | --- |
| `explanation` | `string` | Plain-language explanation of the submitted charges. |

### Example request

```json
{
  "ipc_sections": ["Section 420 IPC", "Section 468 IPC"],
  "context": "The accused allegedly submitted forged bank approval letters and induced the bank to release loan funds."
}
```

### Example response

```json
{
  "explanation": "Section 420 IPC: This generally refers to cheating and dishonestly inducing delivery of property, often punishable with imprisonment up to seven years and fine. In this case, it should be read with the surrounding facts: The accused allegedly submitted forged bank approval letters and induced the bank to release loan funds...\nSection 468 IPC: This generally refers to forgery for the purpose of cheating, often punishable with imprisonment up to seven years and fine. In this case, it should be read with the surrounding facts: The accused allegedly submitted forged bank approval letters and induced the bank to release loan funds..."
}
```
