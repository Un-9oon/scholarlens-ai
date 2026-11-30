# ScholarLens AI: Architectural Master Plan & Engineering Specification
### Multi-Document Self-Reflective Hybrid RAG with Evidence Provenance, RAGAS Auditing & Neural Model Training

> **Academic Standing:** Final-Year Capstone Project / B.Tech / BS / M.Sc Major Project  
> **Specialization:** Natural Language Processing (NLP), Information Retrieval, Generative AI  
> **Inference Engine:** 100% Local Offline (NVIDIA CUDA / Multi-threaded CPU Auto-Detection) + Cloud Fallback  
> **Data Privacy:** 100% on-premise execution, zero data leakage, enterprise-grade document confidentiality.

---

## 1. Executive Summary & Problem Statement

### 1.1 The Vulnerabilities of Standard Undergraduate RAG
Most academic RAG implementations suffer from critical engineering and scientific shortcomings:
1. **Lexical Blindness:** Dense bi-encoders compress paragraphs into fixed-dimension vectors, inevitably losing exact alphanumeric identifiers, mathematical equations, gene markers, and acronyms.
2. **False Guardrails (The RRF Fallback Trap):** Naive relevance checks that test relative rank scores (e.g. RRF score $\ge 1/61 \approx 0.01639$) can never mathematically reject any query, because dense search always returns an arbitrary top-1 rank.
3. **Stopword Sparse Pollution:** Standard tokenization matches ubiquitous function words ("what", "is", "the", "of"), allowing queries about unrelated topics to produce artificial positive BM25 scores.
4. **Unverifiable Lineage:** Citations pointing to random temporary filenames rather than the original canonical documents undermine auditability.

### 1.2 The ScholarLens AI Solution
ScholarLens AI introduces a hardened, empirical pipeline:
* **Stopword-Filtered Sparse Indexing + Dense Vectors:** BM25 operates strictly on substantive content tokens, paired with Dense Embeddings via Reciprocal Rank Fusion ($k=60$).
* **Grounded Self-Reflective Guardrail:** Evaluates absolute dense cosine similarity ($S_{dense} \ge 0.35$), BM25 content score ($S_{bm25} \ge 0.50$), and content-term overlap ($O \ge 0.20$). Any query with zero lexical content match and low semantic proximity is deterministically rejected.
* **Multi-Format Provenance Engine:** Uniformly indexes `.pdf`, `.docx`, `.txt`, `.md`, and `.csv` files, preserving original canonical document names and page/section coordinates.
* **Empirical Metric Logging:** Evaluates real Precision@1, Recall@3, and RAGAS-inspired indicators (Faithfulness, Answer Relevance, Context Precision, Context Recall), exporting real experimental measurements to `reports/benchmark_results.json`.
* **Neural Training Module:** Includes contrastive triplet fine-tuning (`train_model.py`) that logs actual convergence loss across epochs.

```mermaid
flowchart TD
    A["Multi-Format Corpus (.pdf, .docx, .txt, .md, .csv)"] --> B["MultiDocumentProcessor\n(Canonical Filenames & Lineage)"]
    B --> C["Context-Preserving Recursive Chunking"]
    
    C --> D1["Dense Store: ChromaDB / TF-IDF Vector Space"]
    C --> D2["Sparse Store: BM25 with Content-Term Filtering"]
    
    E["User Query"] --> F1["Dense Semantic Search (Cosine Similarity)"]
    E --> F2["Content-Filtered Sparse Search (BM25)"]
    
    D1 -.-> F1
    D2 -.-> F2
    
    F1 & F2 --> G["Reciprocal Rank Fusion (RRF, k=60)"]
    G --> H{"Self-Reflection Guardrail\n(Absolute Dense Sim >= 0.35 OR\nBM25 >= 0.50 with Content Overlap?)"}
    
    H -- "Irrelevant (e.g., Australia Query)" --> I["Truthful Rejection:\n'Hallucination Guardrail Triggered'"]
    H -- "Grounded Context" --> J["Multi-Doc Prompt Assembly with [Doc, Page] Lineage"]
    
    J --> K["Local Inference Engine (Qwen-2.5 / Extractive / Gemini)"]
    K --> L["RAGAS-Inspired Metric Auditor\n(Faithfulness, Relevance, Precision, Recall)"]
    L --> M["Streamlit 3-Tab Research Portal"]
```

---

## 2. Mathematical Formulations

### 2.1 Reciprocal Rank Fusion (RRF)
To fuse disparate score distributions between dense cosine similarity and unbounded BM25 scores:
$$RRF(d) = \sum_{m \in \{dense, sparse\}} \frac{1}{k + rank_m(d)}$$
where $k = 60$.

### 2.2 Grounded Self-Reflective Guardrail
Given substantive content query tokens $Q_{content}$ and candidate chunk content tokens $C_{content}$:
$$Overlap(Q, C) = \frac{|Q_{content} \cap C_{content}|}{|Q_{content}|}$$
A query is verified grounded if and only if:
$$\text{Grounded} = (S_{dense} \ge 0.35) \lor (S_{bm25} \ge 0.50 \land Overlap > 0.0)$$
If $Overlap = 0.0$ and $S_{dense} < 0.35$, generation is halted immediately.

### 2.3 Faithfulness (Zero-Hallucination Metric)
Given generated answer claims $\{c_1, \dots, c_n\}$ and retrieved context passages $\{p_1, \dots, p_m\}$:
$$\text{Faithfulness} = \frac{1}{n} \sum_{i=1}^n \mathbb{I}\left(\max_j \cos(E(c_i), E(p_j)) \ge \tau\right)$$
where $\tau = 0.45$ for dense bi-encoders and $0.18$ for TF-IDF representations.

---

## 3. Directory Layout & Key Executables

* `app.py`: Streamlit 3-tab web dashboard with cached language model inference and HTML-escaped evidence cards.
* `benchmark.py`: Empirical ablation benchmark measuring real retrieval precision, latency, and guardrail accuracy, saving results to `reports/benchmark_results.json`.
* `generate_charts.py`: Generates 300-DPI thesis figures based on measured benchmark data.
* `train_model.py`: Fine-tunes embedding representations with AdamW and logs measured epoch loss.
* `test_pipeline.py`: Automated assertion unit and integration tests.
* `setup_check.py`: Hardware, CUDA, and environment diagnostics.
