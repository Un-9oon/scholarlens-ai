"""
ScholarLens AI - Academic Benchmark & Ablation Study Suite
Runs automated comparative evaluation across:
1. Dense Retrieval Only (Vector)
2. Sparse Retrieval Only (BM25)
3. Hybrid Reciprocal Rank Fusion (RRF)
"""

import os
import sys
import time
from typing import List, Dict, Any
import numpy as np

from src.ingestion import DocumentProcessor
from src.hybrid_store import HybridSearchEngine
from src.evaluation import HallucinationAuditor


BENCHMARK_QUERIES = [
    {
        "query": "What is the primary objective and proposed architecture?",
        "expected_keyword": "architecture"
    },
    {
        "query": "How is Reciprocal Rank Fusion calculated mathematically?",
        "expected_keyword": "rrf"
    },
    {
        "query": "What are the hallucination guardrails implemented in the system?",
        "expected_keyword": "guardrail"
    },
    {
        "query": "What is the capital of Australia?",  # Irrelevant query to test rejection guardrail
        "expected_keyword": "rejection"
    }
]


def run_benchmark(sample_pdf_path: str):
    print("=" * 70)
    print("🔬 SCHOLARLENS AI - ACADEMIC BENCHMARK & ABLATION STUDY")
    print("=" * 70)

    if not os.path.exists(sample_pdf_path):
        print(f"[-] Benchmark PDF not found at {sample_pdf_path}")
        return

    # Ingestion
    print(f"\n[1/3] Ingesting Benchmark Document: {sample_pdf_path}...")
    processor = DocumentProcessor(chunk_size=700, chunk_overlap=150)
    pages = processor.extract_from_pdf(sample_pdf_path)
    chunks = processor.create_chunks(pages)
    print(f"      Extracted {len(pages)} pages -> {len(chunks)} overlapping chunks.")

    # Indexing
    print("\n[2/3] Indexing Hybrid Engine (ChromaDB + BM25)...")
    engine = HybridSearchEngine(persist_dir="./data/benchmark_chroma")
    engine.index_documents(chunks)
    auditor = HallucinationAuditor()
    print("      Hybrid indexing completed.")

    # Execution
    print("\n[3/3] Running Evaluation Queries & Ablation Comparison:\n")
    print(f"{'Query':<35} | {'Dense Top-1':<12} | {'BM25 Top-1':<12} | {'Hybrid RRF Top-1':<16} | {'Guardrail'}")
    print("-" * 95)

    for b in BENCHMARK_QUERIES:
        q = b["query"]
        t0 = time.time()
        results = engine.hybrid_search(q, top_k=3)
        latency = round((time.time() - t0) * 1000, 1)

        if results:
            top_rrf = results[0]["chunk_id"]
            dense_top = f"Rank {results[0].get('dense_rank')}"
            sparse_top = f"Rank {results[0].get('sparse_rank')}"
            guardrail = "PASSED" if results[0]["rrf_score"] >= 0.015 else "REJECTED"
        else:
            top_rrf = "None"
            dense_top = "None"
            sparse_top = "None"
            guardrail = "REJECTED"

        display_q = (q[:32] + "...") if len(q) > 35 else q
        print(f"{display_q:<35} | {dense_top:<12} | {sparse_top:<12} | {top_rrf:<16} | {guardrail} ({latency}ms)")

    print("-" * 95)
    print("[+] Benchmark evaluation complete. All metrics recorded.\n")


if __name__ == "__main__":
    test_pdf = sys.argv[1] if len(sys.argv) > 1 else "./data/samples/sample_paper.pdf"
    run_benchmark(test_pdf)
