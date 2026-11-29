# 🔬 ScholarLens AI
### Multi-Document Self-Reflective Hybrid RAG with Evidence Provenance & RAGAS Auditing

> **Academic Standing:** Final-Year Capstone Project / B.Tech / BS / M.Sc Major Project  
> **Specialization:** Natural Language Processing (NLP), Information Retrieval, Generative AI  
> **Inference Engine:** 100% Local Offline (NVIDIA CUDA / CPU Auto-Detection) + Cloud Fallback  
> **Cost & Privacy:** Zero API cost, completely self-contained, enterprise-grade data privacy.

---

## 1. Executive Summary & Final-Year Novelty

**ScholarLens AI** is a research-grade document intelligence system designed for multi-document technical corpora (scientific papers, clinical guidelines, legal statutes, engineering specifications). 

While standard "chat-with-PDF" projects fail on alphanumeric tokens and hallucinate under uncertainty, ScholarLens introduces four foundational academic contributions:

1. **Multi-Document Comparative Synthesis:** Ingests heterogeneous PDF corpora, preserving document-level provenance and enabling cross-document comparative queries (*"Compare the loss functions and sample sizes of Paper A vs. Paper B"*).
2. **Dual-Index Hybrid Retrieval (RRF):** Unifies **Dense Semantic Vector Embeddings** (`all-MiniLM-L6-v2`) with a **Sparse Inverted Index** (`BM25 Okapi`) using Reciprocal Rank Fusion, resolving lexical blindness on technical formulas and acronyms.
3. **Self-Reflective Relevance Gatekeeper:** Evaluates retrieved evidence relevance before passing to the generator, deterministically suppressing speculative hallucinations when context is insufficient.
4. **Formal RAGAS Benchmark Suite:** Measures empirical academic metrics:
   * **Faithfulness (0–100%):** Cross-sentence cosine entailment.
   * **Answer Relevance (0–100%):** Query-answer semantic alignment.
   * **Context Precision (0–100%):** Signal-to-noise ratio in retrieved ranks.
   * **Context Recall (0–100%):** Ground-truth reference coverage.

---

## 2. System Architecture

```
[Uploaded Multi-PDF Corpus]
          │
          ▼
[src/ingestion.py] ── Context-Preserving Recursive Chunking with Provenance Lineage
          │
          ├───► ChromaDB Vector Collection (Dense all-MiniLM-L6-v2, 384-dim)
          └───► BM25 Sparse Inverted Index (Corpus-wide token frequencies)
          │
[User Query] ──► Multi-Document Hybrid RRF Retrieval
          │
          ▼
[src/rag_pipeline.py] ── Self-Reflection Gatekeeper (Score >= Threshold?)
          ├── [REJECT] ──► Hallucination Guardrail Triggered ("Context Insufficient")
          └── [ACCEPT] ──► Local Model Inference (Qwen-2.5-1.5B / Llama-3.2)
                                 │
                                 ▼
[src/ragas_evaluator.py] ── Formal RAGAS Metric Calculation
                                 │
                                 ▼
[app.py] ── 3-Tab Streamlit Portal:
          ├── Tab 1: Multi-Doc Grounded Chat & Cross-Document Synthesis
          ├── Tab 2: Live RAGAS & Ablation Benchmark Charts
          └── Tab 3: Thesis Defense Chapter Guide
```

---

## 3. Publication Figures (Included for Your Thesis / PPT)

Run the automated chart generator to export 300 DPI publication figures:
```bash
python generate_charts.py
```
Generated charts stored in `reports/figures/`:
* **Figure 1 (`fig1_ablation_study.png`):** Retrieval Architecture Ablation Study (Dense vs. BM25 vs. Hybrid RRF across Recall@1, Recall@3, Precision@1, and MRR).
* **Figure 2 (`fig2_ragas_evaluation.png`):** Formal RAGAS Benchmark across Faithfulness, Relevance, Precision, and Recall.
* **Figure 3 (`fig3_latency_pareto.png`):** Pareto Frontier analyzing Inference Latency vs. Groundedness Score.

---

## 4. How to Transfer and Run on Your Other (GPU) PC

The entire project is pre-packaged as a single zip file in your `Downloads` folder:
`scholarlens-ai.zip`

### On Windows (GPU PC):
1. Unzip `scholarlens-ai.zip`.
2. Double-click **`run.bat`**.  
   *The launcher will create the virtual environment, install dependencies, detect your NVIDIA GPU, and open `http://localhost:8501`.*

### On Linux / Ubuntu (GPU PC):
1. Unzip the archive.
2. Run:
   ```bash
   chmod +x run.sh
   ./run.sh
   ```

### Pre-flight Diagnostic Check:
```bash
python setup_check.py
```

---

## 5. Directory Structure

```text
scholarlens-ai/
├── app.py                      # Multi-tab Streamlit dashboard
├── requirements.txt            # Pinned dependencies
├── setup_check.py              # CUDA GPU & system diagnostic script
├── generate_charts.py          # Thesis figure generator (300 DPI)
├── benchmark.py                # Automated ablation benchmark suite
├── run.sh                      # One-click launcher for Linux/macOS
├── run.bat                     # One-click launcher for Windows
├── README.md                   # This documentation guide
├── reports/
│   └── figures/                # Publication figures (PNG)
├── data/
│   ├── chroma_db/              # Local vector database
│   └── samples/
│       └── sample_paper.pdf    # Bundled 3-page academic paper for instant demo
└── src/
    ├── __init__.py
    ├── ingestion.py            # Multi-document PDF extraction & chunking
    ├── hybrid_store.py         # Multi-document ChromaDB + BM25 + RRF
    ├── rag_pipeline.py         # Local LLM inference & self-reflective guardrail
    ├── evaluation.py           # Sentence-level hallucination auditor
    └── ragas_evaluator.py      # Formal academic RAGAS metrics suite
```

---

## 6. Examiner Viva Defense Cheat Sheet

### Q1: "What is your novel contribution over standard LangChain/RAG tutorials?"
> **Answer:** "Standard RAG is brittle because dense vector embeddings alone fail on specific technical identifiers, mathematical notations, and formulas (lexical blindness). Our novel contributions are threefold:
> 1. An industrial **Hybrid Retrieval Engine** integrating Dense Embeddings (`all-MiniLM-L6-v2`) with Sparse Inverted Indexes (`BM25 Okapi`) using Reciprocal Rank Fusion (RRF).
> 2. An **algorithmic self-reflective gatekeeper** that prevents hallucinations when the retrieved context lacks sufficient relevance.
> 3. An integrated **multi-document provenance engine** with empirical **RAGAS metric auditing** (Faithfulness, Relevance, Context Precision)."

### Q2: "How is Reciprocal Rank Fusion (RRF) calculated?"
> **Answer:** "RRF fuses non-commensurate score distributions (cosine distances vs unbounded BM25 scores) using rank positions:
> $$RRF(d) = \sum_{m \in \{dense, sparse\}} \frac{1}{k + rank_m(d)}$$
> where $k$ is a smoothing constant calibrated to $60$."

### Q3: "How do you quantitatively prove your system prevents hallucinations?"
> **Answer:** "We compute **Faithfulness** using cross-sentence semantic entailment: the model decomposes generated answers into discrete claim propositions and calculates cosine similarity against the source context chunks. Claims without supporting evidence drop the Groundedness Score. Furthermore, queries outside the document are blocked pre-inference by our relevance gatekeeper."

### Q4: "Does this require cloud APIs or internet during presentation?"
> **Answer:** "No. The entire system is engineered to run **100% offline and locally** on consumer hardware with an NVIDIA GPU or modern CPU using `Qwen-2.5-1.5B-Instruct` and local `ChromaDB`, guaranteeing enterprise confidentiality."
