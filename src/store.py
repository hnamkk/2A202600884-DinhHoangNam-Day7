from __future__ import annotations

from typing import Any, Callable

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        try:
            import chromadb
            import os

            persist_dir = os.environ.get("CHROMA_PERSIST_DIR")
            if persist_dir and "test" not in collection_name:
                client = chromadb.PersistentClient(path=persist_dir)
                self._collection = client.get_or_create_collection(name=collection_name)
            else:
                client = chromadb.EphemeralClient()
                try:
                    client.delete_collection(name=collection_name)
                except Exception:
                    pass
                self._collection = client.create_collection(name=collection_name)
            self._use_chroma = True
        except Exception:
            self._use_chroma = False
            self._collection = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        embedding = self._embedding_fn(doc.content)
        meta = dict(doc.metadata) if doc.metadata is not None else {}
        meta['doc_id'] = doc.id
        return {
            "id": doc.id,
            "content": doc.content,
            "embedding": embedding,
            "metadata": meta,
        }

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        query_emb = self._embedding_fn(query)
        scored = []
        for r in records:
            score = _dot(query_emb, r["embedding"])
            scored.append({
                "id": r["id"],
                "content": r["content"],
                "embedding": r["embedding"],
                "metadata": r["metadata"],
                "score": score
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        For ChromaDB: use collection.add(ids=[...], documents=[...], embeddings=[...])
        For in-memory: append dicts to self._store
        """
        if self._use_chroma and self._collection is not None:
            ids = []
            documents = []
            embeddings = []
            metadatas = []
            for doc in docs:
                ids.append(f"{doc.id}_{self._next_index}")
                self._next_index += 1
                documents.append(doc.content)
                embeddings.append(self._embedding_fn(doc.content))
                meta = dict(doc.metadata) if doc.metadata is not None else {}
                meta['doc_id'] = doc.id
                metadatas.append(meta)
            self._collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )
        else:
            for doc in docs:
                record = self._make_record(doc)
                self._store.append(record)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.

        For in-memory: compute dot product of query embedding vs all stored embeddings.
        """
        if self._use_chroma and self._collection is not None:
            query_emb = self._embedding_fn(query)
            res = self._collection.query(
                query_embeddings=[query_emb],
                n_results=top_k
            )
            output = []
            if res and 'documents' in res and res['documents']:
                for idx in range(len(res['documents'][0])):
                    doc_text = res['documents'][0][idx]
                    metadata = res['metadatas'][0][idx]
                    dist = res['distances'][0][idx] if 'distances' in res and res['distances'] else 0.0
                    score = 1.0 - dist
                    output.append({
                        "id": res['ids'][0][idx],
                        "content": doc_text,
                        "metadata": metadata,
                        "score": score
                    })
            return output
        else:
            return self._search_records(query, self._store, top_k)

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        if self._use_chroma and self._collection is not None:
            return self._collection.count()
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        if not metadata_filter:
            return self.search(query, top_k)

        if self._use_chroma and self._collection is not None:
            query_emb = self._embedding_fn(query)
            res = self._collection.query(
                query_embeddings=[query_emb],
                n_results=top_k,
                where=metadata_filter
            )
            output = []
            if res and 'documents' in res and res['documents']:
                for idx in range(len(res['documents'][0])):
                    doc_text = res['documents'][0][idx]
                    metadata = res['metadatas'][0][idx]
                    dist = res['distances'][0][idx] if 'distances' in res and res['distances'] else 0.0
                    score = 1.0 - dist
                    output.append({
                        "id": res['ids'][0][idx],
                        "content": doc_text,
                        "metadata": metadata,
                        "score": score
                    })
            return output
        else:
            filtered_records = []
            for r in self._store:
                match = True
                for k, v in metadata_filter.items():
                    if r["metadata"].get(k) != v:
                        match = False
                        break
                if match:
                    filtered_records.append(r)
            return self._search_records(query, filtered_records, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        if self._use_chroma and self._collection is not None:
            before = self._collection.count()
            self._collection.delete(where={"doc_id": doc_id})
            after = self._collection.count()
            return after < before
        else:
            before_len = len(self._store)
            self._store = [r for r in self._store if r["metadata"].get("doc_id") != doc_id]
            return len(self._store) < before_len
