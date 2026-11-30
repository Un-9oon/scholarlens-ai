import os
import re
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

# Safe PyTorch import
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Safe Google GenAI import
try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# Safe Transformers import
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class ScholarLensPipeline:
    """
    Multi-Document RAG Synthesis Engine with Grounded Self-Reflective Guardrail.
    Supports local offline models (CUDA / CPU auto-detection), Cloud API fallback,
    and extractive evidence synthesis.
    """

    def __init__(
        self,
        mode: str = "local",
        local_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        gemini_api_key: Optional[str] = None
    ):
        self.mode = mode.lower()
        self.local_model_name = local_model_name
        self.gemini_api_key = gemini_api_key

        if HAS_TORCH and torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.float16
            self.device_desc = f"NVIDIA GPU ({torch.cuda.get_device_name(0)})"
        elif HAS_TORCH and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
            self.dtype = torch.float16
            self.device_desc = "Apple Silicon (MPS)"
        else:
            self.device = "cpu"
            self.dtype = None
            self.device_desc = "Standard CPU (Multi-threaded)"

        self.generator = None
        self.gemini_model = None

        if self.mode == "cloud":
            self._init_cloud()
        elif HAS_TRANSFORMERS and HAS_TORCH:
            self._init_local()
        else:
            print("[*] Running in CPU-native Extractive Synthesis mode (PyTorch not installed on this machine).")

    def _init_local(self):
        print(f"[*] Initializing local engine on {self.device_desc} with {self.local_model_name}...")
        try:
            # Explicitly enforce trust_remote_code=False for security integrity
            tokenizer = AutoTokenizer.from_pretrained(self.local_model_name, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(
                self.local_model_name,
                torch_dtype=self.dtype or torch.float32,
                device_map="auto" if self.device != "cpu" else None,
                trust_remote_code=False,
                low_cpu_mem_usage=True
            )
            if self.device == "cpu":
                model = model.to("cpu")

            self.generator = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=600,
                temperature=0.15,
                top_p=0.9,
                repetition_penalty=1.15
            )
            print("[+] Local engine ready.")
        except Exception as e:
            print(f"[*] Local transformers failed to load ({e}). Using Extractive Synthesis.")
            self.generator = None

    def _init_cloud(self):
        if not HAS_GENAI:
            raise ImportError("google-generativeai package missing.")
        if not self.gemini_api_key:
            raise ValueError("API key required for cloud mode.")
        genai.configure(api_key=self.gemini_api_key)
        self.gemini_model = genai.GenerativeModel("gemini-1.5-flash")

    def grade_relevance(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        min_dense_threshold: float = 0.35,
        min_bm25_threshold: float = 0.50
    ) -> Tuple[bool, float, str]:
        """
        Grounded Self-Reflective Guardrail:
        Evaluates absolute semantic similarity, BM25 content keyword score, and content-term overlap.
        
        Fixes the mathematical vulnerability where relative RRF score alone (>= 1/61)
        prevented out-of-domain queries from ever being rejected.
        """
        if not chunks:
            return False, 0.0, "No candidate chunks were retrieved from the corpus."

        max_dense_sim = max(c.get("dense_similarity", 0.0) for c in chunks)
        max_bm25 = max(c.get("bm25_score", 0.0) for c in chunks)
        max_overlap = max(c.get("query_overlap_ratio", 0.0) for c in chunks)

        # Composite absolute confidence index in [0.0, 1.0]
        confidence = round(float(np.clip(
            (max_dense_sim * 0.50) + (min(1.0, max_bm25 / 4.0) * 0.30) + (max_overlap * 0.20),
            0.0, 1.0
        )), 4)

        # 1. Total content lexical absence: if NO substantive query words exist in the document,
        # require a very high dense semantic similarity (>= 0.45) to accept it as a synonym.
        if max_overlap <= 0.0 and max_bm25 <= 0.0:
            if max_dense_sim < 0.45:
                return False, confidence, (
                    f"Query content words have zero occurrence in the document corpus, and semantic "
                    f"similarity ({max_dense_sim:.3f}) is insufficient to infer an answer."
                )

        # 2. Strict lower boundary: dense similarity below 0.20 with low overlap is noise
        if max_dense_sim < 0.20 and max_overlap < 0.25:
            return False, confidence, (
                f"Maximum dense similarity ({max_dense_sim:.3f}) and lexical overlap ({max_overlap:.1%}) "
                f"are beneath the safety confidence threshold."
            )

        # 3. Acceptance condition:
        # Either solid semantic similarity (>= 0.35)
        # OR verified keyword presence (BM25 >= 0.50) with at least one matching content token (overlap > 0)
        if max_dense_sim >= min_dense_threshold or (max_bm25 >= min_bm25_threshold and max_overlap > 0.0):
            return True, confidence, "Sufficient evidence grounding detected."

        return False, confidence, f"Confidence score ({confidence:.3f}) fell below minimum acceptance threshold."

    def _format_multi_doc_context(self, chunks: List[Dict[str, Any]]) -> str:
        formatted = []
        for c in chunks:
            formatted.append(
                f"[DOCUMENT: {c['doc_name']} | PAGE: {c['page']}]\n{c['text']}\n[END SNIPPET]"
            )
        return "\n\n".join(formatted)

    def generate_grounded_answer(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        is_comparative: bool = False
    ) -> Tuple[str, List[Dict[str, Any]], bool, float]:
        is_relevant, confidence, reason = self.grade_relevance(query, retrieved_chunks)

        if not is_relevant:
            rejection = (
                f"⚠️ **Hallucination Guardrail Triggered:**\n\n"
                f"The question *\"{query}\"* cannot be answered truthfully from the uploaded documents.\n\n"
                f"**Guardrail Diagnostic:** {reason}\n\n"
                f"*Confidence Score:* `{confidence * 100:.1f}%` (Below safety threshold). "
                f"Generation suppressed to avoid fabricated facts."
            )
            return rejection, [], True, confidence

        context_str = self._format_multi_doc_context(retrieved_chunks)

        comparison_instruction = (
            "You are performing a Cross-Document Comparative Synthesis. "
            "Highlight points of agreement, divergence, and distinct metrics between the documents."
            if is_comparative else ""
        )

        system_instruction = f"""You are ScholarLens, an advanced academic research assistant.
Answer the question using ONLY the provided Document Evidence blocks.

CRITICAL CITATION RULES:
1. Every claim must have an inline citation specifying the document and page, e.g., [Doc: filename.pdf, Page X].
2. {comparison_instruction}
3. If multiple documents support a finding, cite both: [Doc: file1.pdf, Page X; Doc: file2.pdf, Page Y].
4. Never introduce outside facts not in the evidence.
5. If certain aspects are not mentioned in the text, explicitly state they are not covered.
6. Maintain a rigorous, objective academic tone."""

        user_prompt = f"Evidence:\n{context_str}\n\nQuestion: {query}\n\nAcademic Answer with Provenance Citations:"

        # 1. Cloud Mode
        if self.mode == "cloud" and self.gemini_model:
            resp = self.gemini_model.generate_content(f"{system_instruction}\n\n{user_prompt}")
            return resp.text, retrieved_chunks, False, confidence

        # 2. Local Neural Model
        if self.generator is not None:
            messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ]
            if hasattr(self.generator.tokenizer, "apply_chat_template"):
                formatted_input = self.generator.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                formatted_input = f"{system_instruction}\n\n{user_prompt}"

            out = self.generator(formatted_input, max_new_tokens=600, do_sample=False)
            gen = out[0]["generated_text"]
            ans = gen.replace(formatted_input, "").strip() if formatted_input in gen else gen.strip()
            return ans, retrieved_chunks, False, confidence

        # 3. CPU-Native Extractive Synthesis Fallback
        extracted_paragraphs = []
        for c in retrieved_chunks[:3]:
            doc = c['doc_name']
            pg = c['page']
            snippet = c['text'].strip()
            extracted_paragraphs.append(
                f"**Based on [{doc}, Page {pg}]:**\n\n> {snippet}"
            )
        
        fallback_answer = (
            f"### Verified Evidence Synthesis for: *'{query}'*\n\n"
            + "\n\n".join(extracted_paragraphs)
            + f"\n\n*Grounded across {len(retrieved_chunks)} verified citations.*"
        )
        return fallback_answer, retrieved_chunks, False, confidence
