# ScholarLens AI: Architectural Master Plan & Engineering Specification
### ScholarLens AI: Current Prototype Design and Known Limits

> **Academic Standing:** Final-Year Capstone Project / B.Tech / BS / M.Sc Major Project  
> **Specialization:** Natural Language Processing (NLP), Information Retrieval, Generative AI  
> **Inference:** Local model or optional Gemini API. Local weights may require an initial download.
> **Data handling:** Cloud mode sends prompts and retrieved excerpts to Gemini; local mode performs inference on the host.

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
* **Heuristic evidence gate:** Checks dense similarity, BM25, and content-token overlap. It can make false accepts and false rejections and does not guarantee factuality.
* **Multi-Format Source References:** PDF chunks use physical page numbers; DOCX, TXT/MD, and CSV use block, section, and row-group coordinates.
* **Diagnostic Benchmark:** Reports expected-keyword hit@1, hand-labeled guardrail classification metrics, and channel latency on a small sample. Chat similarity diagnostics are not entailment metrics.
* **Neural Training Module:** Optional sentence-transformer contrastive fine-tuning on a small set of example query/passage pairs, reporting observed mean batch loss.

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
    G --> H{"Self-Reflection Guardrail\n(Dense >= 0.35 OR BM25 >= 0.50 with overlap\nOR Dense >= 0.15 and overlap >= 0.40?)"}
    
    H -- "Below heuristic thresholds" --> I["Refusal with evidence-gate diagnostic"]
    H -- "Grounded Context" --> J["Multi-Doc Prompt Assembly with [Doc, Page] Lineage"]
    
    J --> K["Local Inference Engine or Gemini API"]
    K --> L["Similarity Diagnostics\n(Not factuality verification)"]
    L --> M["Streamlit Research Portal"]
```

---

## 2. Mathematical Formulations

### 2.1 Reciprocal Rank Fusion (RRF)
To fuse disparate score distributions between dense cosine similarity and unbounded BM25 scores:
$$RRF(d) = \sum_{m \in \{dense, sparse\}} \frac{1}{k + rank_m(d)}$$
where $k = 60$.

### 2.2 Heuristic Evidence Gate
Given substantive content query tokens $Q_{content}$ and candidate chunk content tokens $C_{content}$:
$$Overlap(Q, C) = \frac{|Q_{content} \cap C_{content}|}{|Q_{content}|}$$
A candidate passage passes the gate when:
$$\text{Accept} = (S_{dense} \ge 0.35) \lor (S_{bm25} \ge 0.50 \land Overlap > 0.0) \lor (S_{dense} \ge 0.15 \land Overlap \ge 0.40)$$
Each retrieved passage is evaluated on its own. The combined dense-match and overlap path supports small corpora where raw BM25 can be negative. These thresholds are heuristics and do not establish that an answer is supported.

### 2.3 Similarity Support Estimate
Given generated answer claims $\{c_1, \dots, c_n\}$ and retrieved context passages $\{p_1, \dots, p_m\}$:
$$\text{Faithfulness} = \frac{1}{n} \sum_{i=1}^n \mathbb{I}\left(\max_j \cos(E(c_i), E(p_j)) \ge \tau\right)$$
where $\tau = 0.45$ for sentence embeddings and $0.18$ for TF-IDF fallback. This score measures similarity only; it is not entailment or zero-hallucination verification.

---

## 3. Directory Layout & Key Executables

* `app.py`: Streamlit 3-tab web dashboard with cached language model inference and HTML-escaped evidence cards.
* `benchmark.py`: Small diagnostic benchmark measuring expected-keyword hit@1, retrieval latency, and guardrail classification metrics, saving results to `reports/benchmark_results.json`.
* `generate_charts.py`: Generates 300-DPI figures from the current benchmark schema.
* `train_model.py`: Fine-tunes sentence embeddings with AdamW and records observed mean batch loss.
* `test_pipeline.py`: Automated assertion unit and integration tests.
* `setup_check.py`: Hardware, CUDA, and environment diagnostics.
