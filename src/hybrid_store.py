import os
import re
from typing import List, Dict, Any, Optional
import numpy as np

try:
    import chromadb
    from chromadb.utils import embedding_functions
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "can", "could", "should", "would",
    "this", "that", "these", "those", "it", "its", "as", "from", "into",
    "about", "over", "after", "before", "between", "under", "above"
}


class HybridSearchEngine:
    """
    Multi-Document Hybrid Search Engine with Absolute Relevance Metric Tracking.
    Combines Dense Vector Retrieval with Sparse Lexical Retrieval (BM25 Okapi)
    using Reciprocal Rank Fusion (RRF).
    
    Filters stopword pollution in sparse retrieval and calculates substantive
    content-term overlap so the hallucination guardrail can make deterministic,
    grounded rejection decisions.
    """

    def __init__(
        self,
        persist_dir: str = "./data/chroma_db",
        model_name: Optional[str] = None
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.custom_trained_path = "./models/custom_scholarlens_embedder"
        if model_name:
            self.model_name = model_name
        elif os.path.exists(self.custom_trained_path) and os.listdir(self.custom_trained_path):
            self.model_name = self.custom_trained_path
            print(f"[+] Loaded CUSTOM TRAINED student embedding weights from: {self.custom_trained_path}")
        else:
            self.model_name = "all-MiniLM-L6-v2"

        self.client = None
        self.collection = None
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None

        if HAS_CHROMADB:
            try:
                self.client = chromadb.PersistentClient(path=self.persist_dir)
                self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=self.model_name
                )
                self.collection = self.client.get_or_create_collection(
                    name="scholarlens_corpus",
                    embedding_function=self.emb_fn,
                    metadata={"hnsw:space": "cosine"}
                )
            except Exception as e:
                print(f"[*] ChromaDB initialized in fallback mode: {e}")
                self.client = None
                self.collection = None

        self.bm25: Optional[BM25Okapi] = None
        self.indexed_chunks: List[Dict[str, Any]] = []
        self.chunk_id_map: Dict[str, Dict[str, Any]] = {}
        self.indexed_docs: List[str] = []

    def reset(self):
        if self.client and self.collection:
            try:
                self.client.delete_collection("scholarlens_corpus")
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(
                name="scholarlens_corpus",
                embedding_function=self.emb_fn,
                metadata={"hnsw:space": "cosine"}
            )
        self.bm25 = None
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.indexed_chunks.clear()
        self.chunk_id_map.clear()
        self.indexed_docs.clear()

    def index_corpus(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            return

        self.reset()
        self.indexed_chunks = chunks
        self.chunk_id_map = {c["chunk_id"]: c for c in chunks}
        self.indexed_docs = sorted(list(set(c["doc_name"] for c in chunks)))

        # 1. Dense Indexing (ChromaDB or TF-IDF Vector Space)
        if self.collection:
            ids = [c["chunk_id"] for c in chunks]
            documents = [c["text"] for c in chunks]
            metadatas = [
                {
                    "doc_name": str(c["doc_name"]),
                    "page": int(c["page"]),
                    "global_id": int(c["global_id"])
                }
                for c in chunks
            ]
            batch_size = 64
            for i in range(0, len(ids), batch_size):
                self.collection.add(
                    ids=ids[i:i + batch_size],
                    documents=documents[i:i + batch_size],
                    metadatas=metadatas[i:i + batch_size]
                )
        else:
            corpus_texts = [c["text"] for c in chunks]
            self.tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus_texts)

        # 2. Sparse Indexing (BM25 Okapi with Content-Term Tokenization)
        tokenized_corpus = [self._tokenize(c["text"], remove_stopwords=True) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _tokenize(self, text: str, remove_stopwords: bool = False) -> List[str]:
        words = re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", text.lower())
        if remove_stopwords:
            return [w for w in words if w not in STOPWORDS]
        return words

    def hybrid_search(
        self,
        query: str,
        top_k: int = 4,
        doc_filter: Optional[str] = None,
        rrf_k: int = 60,
        candidate_pool: int = 15
    ) -> List[Dict[str, Any]]:
        if not self.indexed_chunks or self.bm25 is None:
            return []

        query_pool = min(candidate_pool, len(self.indexed_chunks))
        content_query_tokens = self._tokenize(query, remove_stopwords=True)
        content_terms_set = set(content_query_tokens)

        # 1. Dense Search with Absolute Similarity Extraction
        dense_ids = []
        dense_sim_map: Dict[str, float] = {}

        if self.collection:
            where_filter = {"doc_name": doc_filter} if doc_filter else None
            dense_response = self.collection.query(
                query_texts=[query],
                n_results=query_pool,
                where=where_filter,
                include=["documents", "metadatas", "distances"]
            )
            dense_ids = dense_response["ids"][0] if dense_response["ids"] else []
            dense_distances = dense_response["distances"][0] if "distances" in dense_response and dense_response["distances"] else []
            for cid, dist in zip(dense_ids, dense_distances):
                dense_sim_map[cid] = max(0.0, min(1.0, 1.0 - float(dist)))
        elif self.tfidf_vectorizer is not None and self.tfidf_matrix is not None:
            q_vec = self.tfidf_vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
            top_dense_indices = np.argsort(sims)[::-1][:query_pool]
            dense_ids = [self.indexed_chunks[i]["chunk_id"] for i in top_dense_indices]
            for i in top_dense_indices:
                cid = self.indexed_chunks[i]["chunk_id"]
                dense_sim_map[cid] = float(sims[i])

        # 2. Sparse BM25 Search using Content Tokens (prevents stopword pollution)
        if content_query_tokens:
            bm25_scores = self.bm25.get_scores(content_query_tokens)
        else:
            bm25_scores = np.zeros(len(self.indexed_chunks))

        valid_indices = range(len(self.indexed_chunks))
        if doc_filter:
            valid_indices = [
                idx for idx, c in enumerate(self.indexed_chunks)
                if c["doc_name"] == doc_filter
            ]

        if not valid_indices:
            return []

        filtered_scores = [(idx, float(bm25_scores[idx])) for idx in valid_indices]
        filtered_scores.sort(key=lambda x: x[1], reverse=True)
        bm25_top_candidates = filtered_scores[:query_pool]

        bm25_score_map: Dict[str, float] = {}
        for idx, score in filtered_scores:
            cid = self.indexed_chunks[idx]["chunk_id"]
            bm25_score_map[cid] = score

        # 3. Reciprocal Rank Fusion
        rrf_scores: Dict[str, float] = {}
        dense_ranks: Dict[str, int] = {}
        sparse_ranks: Dict[str, int] = {}

        for rank, cid in enumerate(dense_ids):
            dense_ranks[cid] = rank + 1
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank + 1))

        for rank, (idx, score) in enumerate(bm25_top_candidates):
            cid = self.indexed_chunks[idx]["chunk_id"]
            sparse_ranks[cid] = rank + 1
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank + 1))

        # Sort candidate pool by RRF score
        sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

        results = []
        for cid in sorted_cids:
            chunk = self.chunk_id_map[cid].copy()
            chunk_content_tokens = set(self._tokenize(chunk["text"], remove_stopwords=True))
            matched_terms = content_terms_set.intersection(chunk_content_tokens)
            overlap_ratio = len(matched_terms) / len(content_terms_set) if content_terms_set else 0.0

            chunk["rrf_score"] = float(rrf_scores[cid])
            chunk["dense_rank"] = dense_ranks.get(cid, -1)
            chunk["sparse_rank"] = sparse_ranks.get(cid, -1)
            chunk["dense_similarity"] = round(dense_sim_map.get(cid, 0.0), 4)
            chunk["bm25_score"] = round(bm25_score_map.get(cid, 0.0), 4)
            chunk["query_overlap_ratio"] = round(overlap_ratio, 4)
            chunk["matched_terms"] = sorted(list(matched_terms))
            results.append(chunk)

        return results
