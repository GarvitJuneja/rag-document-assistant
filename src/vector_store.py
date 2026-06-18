import chromadb
from typing import List, Dict
from src.embeddings import embed_texts, embed_query


class VectorStore:
    def __init__(self, persist_dir: str = "chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )

    def add_document(self, doc_id: str, chunks: List[Dict], source_name: str):
        texts = [c["text"] for c in chunks]
        embeddings = embed_texts(texts)
        ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
        metadatas = [
            {"source": source_name, "chunk_index": i, "doc_id": doc_id}
            for i in range(len(chunks))
        ]
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def search(self, query: str, n_results: int = 5) -> List[Dict]:
        query_embedding = embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({
                "text": doc,
                "source": meta["source"],
                "score": round(1 - dist, 4),
            })
        return hits

    def document_exists(self, doc_id: str) -> bool:
        results = self.collection.get(where={"doc_id": doc_id})
        return len(results["ids"]) > 0

    def clear(self):
        self.client.delete_collection("documents")
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )
