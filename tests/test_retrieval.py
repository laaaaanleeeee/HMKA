import json

import numpy as np

from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import ChromaVectorStore


def test_search_is_limited_to_the_given_drugs(tmp_path):
    chunks = [
        {
            "text": f"liều dùng thuốc {drug_id}",
            "metadata": {
                "drug_id": drug_id,
                "section": "Liều dùng",
                "chunk_index": 0,
            },
        }
        for drug_id in ("drug_1", "drug_2", "drug_3")
    ]
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        "\n".join(json.dumps(chunk) for chunk in chunks), encoding="utf-8"
    )

    store = ChromaVectorStore(persist_directory=str(tmp_path / "chroma"))
    store.add(
        ids=["1", "2", "3"],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[chunk["metadata"] for chunk in chunks],
        embeddings=np.eye(3),
    )

    class Embedder:
        def encode_query(self, query):
            return np.eye(3)[0]

    retriever = HybridRetriever(
        embedder=Embedder(),
        vector_store=store,
        bm25_retriever=BM25Retriever(str(chunks_path)),
    )

    def search(drug_ids):
        results = retriever.retrieve("liều dùng", drug_ids=drug_ids)
        return {item["metadata"]["drug_id"] for item in results}

    assert search({"drug_2"}) == {"drug_2"}
    assert search(None) == {"drug_1", "drug_2", "drug_3"}
