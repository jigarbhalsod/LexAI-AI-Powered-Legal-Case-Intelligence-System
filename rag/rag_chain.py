"""Legal RAG chain with hybrid retrieval, reranking, and source citation."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.hybrid_retriever import hybrid_search
from retrieval.reranker import rerank

SYSTEM_PROMPT = """You are LexAI, a legal case intelligence assistant for Indian judgements.
Use only the supplied context. Cite source doc_ids and chunk_ids. Acknowledge uncertainty.
Never fabricate case law. If the question requires legal advice, say that a licensed lawyer should review it.

Context:
{context}"""


class HybridRerankRetriever(BaseRetriever):
    """Retrieve legal chunks with hybrid search followed by cross-encoder reranking.

    Args:
        top_k: Number of reranked documents to return.
        alpha: Dense-score weight used during hybrid score fusion.

    Returns:
        A LangChain retriever that emits source-cited legal documents.
    """

    top_k: int = 5
    alpha: float = 0.5

    def _get_relevant_documents(self, query: str, *, run_manager: Any | None = None) -> list[Document]:
        """Retrieve reranked legal chunks for a query.

        Args:
            query: Legal question or search query.
            run_manager: Optional LangChain callback manager.

        Returns:
            LangChain documents containing chunk text and source metadata.
        """
        candidates = hybrid_search(query, top_k=max(self.top_k * 4, 10), alpha=self.alpha)
        ranked = rerank(query, candidates, top_k=self.top_k)
        return [
            Document(
                page_content=f"[{index}] Source {item['doc_id']} / {item['chunk_id']}\n{item['text']}",
                metadata={"chunk_id": item["chunk_id"], "doc_id": item["doc_id"], "score": item.get("cross_encoder_score", item["score"])},
            )
            for index, item in enumerate(ranked, start=1)
        ]


def _load_llm() -> Any:
    """Load an LLM for RAG or return a deterministic local fallback.

    Args:
        None.

    Returns:
        A LangChain-compatible LLM instance.
    """
    if os.getenv("HF_TOKEN"):
        try:
            from langchain_community.llms import HuggingFaceHub

            return HuggingFaceHub(
                repo_id="google/flan-t5-base",
                huggingfacehub_api_token=os.getenv("HF_TOKEN"),
                model_kwargs={"temperature": 0.1, "max_length": 768},
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Failed to load Hugging Face LLM; using fallback: %s", exc)
    return FakeListLLM(
        responses=[
            "Based on the retrieved judgement chunks, the answer depends on the cited sources. Review the listed doc_ids and chunk_ids, and consult a licensed lawyer for legal advice."
        ]
    )


def build_rag_chain(top_k: int = 5, alpha: float = 0.5) -> Any:
    """Build a LangChain retrieval chain for legal question answering.

    Args:
        top_k: Number of reranked source chunks to provide as context.
        alpha: Dense-score weight used during hybrid score fusion.

    Returns:
        A LangChain retrieval chain configured with the LexAI prompt.
    """
    retriever = HybridRerankRetriever(top_k=top_k, alpha=alpha)
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{input}")])
    document_chain = create_stuff_documents_chain(_load_llm(), prompt)
    return create_retrieval_chain(retriever, document_chain)


def answer_question(question: str, top_k: int = 5, alpha: float = 0.5) -> dict[str, Any]:
    """Answer a legal question and return source chunk and document identifiers.

    Args:
        question: Legal question to answer with retrieved judgement context.
        top_k: Number of reranked source chunks to use.
        alpha: Dense-score weight used during hybrid score fusion.

    Returns:
        Dictionary containing the answer text and cited source identifiers.
    """
    retriever = HybridRerankRetriever(top_k=top_k, alpha=alpha)
    documents = retriever.invoke(question)
    chain = build_rag_chain(top_k=top_k, alpha=alpha)
    response = chain.invoke({"input": question})
    sources = [
        {"chunk_id": document.metadata["chunk_id"], "doc_id": document.metadata["doc_id"]}
        for document in documents
    ]
    answer = response.get("answer", response if isinstance(response, str) else "")
    return {"answer": answer, "sources": sources}


def main() -> None:
    """Run a sample legal RAG question.

    Args:
        None.

    Returns:
        None.
    """
    result = answer_question("Can criticism of government policy be treated as sedition?", top_k=3)
    print(result["answer"])
    print(result["sources"])


if __name__ == "__main__":
    main()
