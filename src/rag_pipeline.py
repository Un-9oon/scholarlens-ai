import os
import re
from typing import List, Dict, Any, Tuple, Optional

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
    Final-Year Grade Multi-Document RAG Synthesis Engine.
    Supports local offline models (CUDA / CPU auto-detection), Cloud API fallback,
    and zero-dependency extractive synthesis mode if deep learning packages are missing.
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
            tokenizer = AutoTokenizer.from_pretrained(self.local_model_name, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                self.local_model_name,
                torch_dtype=self.dtype or torch.float32,
                device_map="auto" if self.device != "cpu" else None,
                trust_remote_code=True,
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

    def grade_relevance(self, chunks: List[Dict[str, Any]], threshold: float = 0.010) -> bool:
        if not chunks:
            return False
        return max(c.get("rrf_score", 0.0) for c in chunks) >= threshold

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
    ) -> Tuple[str, List[Dict[str, Any]], bool]:
        if not self.grade_relevance(retrieved_chunks):
            rejection = (
                "⚠️ **Hallucination Guardrail Triggered:**\n\n"
                "The retrieved evidence across indexed documents does not meet our confidence "
                "threshold to answer this query truthfully. Generation was suppressed to avoid speculation."
            )
            return rejection, [], True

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
            return resp.text, retrieved_chunks, False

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
            return ans, retrieved_chunks, False

        # 3. CPU-Native Extractive Synthesis Fallback (when torch/transformers is not installed)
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
        return fallback_answer, retrieved_chunks, False
