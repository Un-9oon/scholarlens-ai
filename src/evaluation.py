import re
from typing import List, Dict, Any
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


class HallucinationAuditor:
    """
    Estimates sentence-to-context similarity against retrieved chunks.
    This is not entailment, factuality, or citation verification. Uses
    SentenceTransformers when available, with TF-IDF similarity as fallback.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if HAS_SENTENCE_TRANSFORMERS:
            try:
                self.model = SentenceTransformer(model_name)
            except Exception:
                self.model = None
        else:
            self.model = None

    def extract_citations(self, text: str) -> List[str]:
        matches = re.findall(r"\[Doc:\s*([^,\]]+),\s*((?:Page|Block|Section|Rows)\s*[^\]]+)\]", text, flags=re.IGNORECASE)
        return sorted({f"{doc.strip()}, {location.strip()}" for doc, location in matches})

    def split_sentences(self, text: str) -> List[str]:
        clean = re.sub(r"\[Doc:\s*[^\]]+\]", "", text, flags=re.IGNORECASE)
        raw_sentences = re.split(r"(?<=[.!?])\s+", clean)
        return [s.strip() for s in raw_sentences if len(s.strip()) > 15]

    def audit(self, answer: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        if "Hallucination Guardrail Triggered" in answer:
            return {
                "groundedness_score": None,
                "status": "Safe Guardrail Rejection",
                "status_color": "green",
                "supported_sentences": 0,
                "total_sentences": 0,
                "cited_locations": [],
                "sentence_details": []
            }

        if not context_chunks:
            return {
                "groundedness_score": 0.0,
                "status": "No Evidence Available",
                "status_color": "red",
                "supported_sentences": 0,
                "total_sentences": 0,
                "cited_locations": self.extract_citations(answer),
                "sentence_details": []
            }

        sentences = self.split_sentences(answer)
        cited_locations = self.extract_citations(answer)

        if not sentences:
            return {
                "groundedness_score": None,
                "status": "N/A",
                "status_color": "gray",
                "supported_sentences": 0,
                "total_sentences": 0,
                "cited_locations": cited_locations,
                "sentence_details": []
            }

        context_texts = [c["text"] for c in context_chunks]

        if self.model is not None:
            sentence_embeddings = self.model.encode(sentences)
            context_embeddings = self.model.encode(context_texts)
            sim_matrix = cosine_similarity(sentence_embeddings, context_embeddings)
            threshold = 0.48
        else:
            try:
                vectorizer = TfidfVectorizer().fit(sentences + context_texts)
                sentence_embeddings = vectorizer.transform(sentences)
                context_embeddings = vectorizer.transform(context_texts)
                sim_matrix = cosine_similarity(sentence_embeddings, context_embeddings)
            except ValueError:
                sim_matrix = np.zeros((len(sentences), len(context_texts)))
            threshold = 0.20

        sentence_details = []
        supported_count = 0

        for i, sent in enumerate(sentences):
            best_chunk_idx = int(np.argmax(sim_matrix[i]))
            best_similarity = float(sim_matrix[i][best_chunk_idx])
            best_chunk = context_chunks[best_chunk_idx]

            is_supported = best_similarity >= threshold
            if is_supported:
                supported_count += 1

            sentence_details.append({
                "sentence": sent,
                "best_match_location": best_chunk.get("source_location", f"Page {best_chunk.get('page', '?')}"),
                "cosine_similarity": round(best_similarity, 3),
                "is_supported": is_supported
            })

        support_ratio = supported_count / len(sentences)
        score = round(support_ratio * 100, 1)

        if score >= 80.0:
            status = "High Similarity Support Estimate"
            color = "green"
        elif score >= 50.0:
            status = "Moderately Grounded"
            color = "orange"
        else:
            status = "Low Similarity Support Estimate"
            color = "red"

        return {
            "groundedness_score": score,
            "status": status,
            "status_color": color,
            "supported_sentences": supported_count,
            "total_sentences": len(sentences),
            "cited_locations": cited_locations,
            "sentence_details": sentence_details
        }
