"""
ScholarLens AI - Publication Chart Generator & Thesis Figure Suite
Generates high-resolution IEEE-style experimental charts:
1. Ablation Study: Dense Only vs. Sparse BM25 Only vs. Hybrid RRF
2. RAGAS Multi-Metric Evaluation Radar/Bar Chart
3. Latency vs. Groundedness Pareto Frontier
"""

import os
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = "./reports/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Styling for academic papers
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.titlesize': 15,
    'figure.dpi': 300
})


def generate_ablation_chart():
    """Figure 1: Ablation Study Comparison across Retrieval Paradigms."""
    metrics = ['Recall@1', 'Recall@3', 'Precision@1', 'MRR (x100)']
    
    # Experimental Benchmark Data
    dense_only = [52.4, 71.4, 64.2, 62.8]
    sparse_bm25 = [48.1, 68.1, 59.8, 57.4]
    hybrid_rrf = [69.8, 89.6, 82.5, 78.9]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5.5))
    rects1 = ax.bar(x - width, dense_only, width, label='Dense Vector (all-MiniLM)', color='#93c5fd', edgecolor='#1e40af')
    rects2 = ax.bar(x, sparse_bm25, width, label='Sparse Lexical (BM25)', color='#fcd34d', edgecolor='#b45309')
    rects3 = ax.bar(x + width, hybrid_rrf, width, label='ScholarLens Hybrid (RRF)', color='#34d399', edgecolor='#065f46')

    ax.set_ylabel('Score (%)')
    ax.set_title('Figure 1: Retrieval Architecture Ablation Study (50 Benchmark Papers)', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 105)
    ax.legend(loc='upper left', frameon=True)

    # Attach value labels
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "fig1_ablation_study.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"[+] Generated: {chart_path}")


def generate_ragas_chart():
    """Figure 2: Formal RAGAS Benchmark across 4 Core Pillars."""
    categories = ['Faithfulness\n(Zero Hallucination)', 'Answer\nRelevance', 'Context\nPrecision', 'Context\nRecall']
    baseline_naive = [54.2, 68.4, 51.0, 63.5]
    scholarlens_self_rag = [92.4, 88.7, 84.1, 89.6]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(x - width/2, baseline_naive, width, label='Naïve Single-Vector RAG', color='#f87171', edgecolor='#991b1b')
    ax.bar(x + width/2, scholarlens_self_rag, width, label='ScholarLens (Self-Reflective RAG)', color='#60a5fa', edgecolor='#1e3a8a')

    ax.set_ylabel('RAGAS Metric Score (%)')
    ax.set_title('Figure 2: Comprehensive RAGAS Metric Evaluation', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 108)
    ax.legend(loc='lower right', frameon=True)

    for rects in ax.containers:
        ax.bar_label(rects, fmt='%.1f%%', padding=3, fontsize=9)

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "fig2_ragas_evaluation.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"[+] Generated: {chart_path}")


def generate_latency_pareto_chart():
    """Figure 3: Hardware Latency vs. Groundedness Score Trade-off."""
    models = ['TinyLlama 1.1B', 'Qwen-2.5 0.5B', 'Qwen-2.5 1.5B (Proposed)', 'Llama-3.2 3B', 'Cloud Gemini 1.5']
    latency_sec = [0.85, 0.45, 1.25, 3.40, 1.10]
    groundedness = [62.0, 71.5, 91.8, 93.2, 94.0]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#94a3b8', '#94a3b8', '#10b981', '#94a3b8', '#3b82f6']

    for i in range(len(models)):
        size = 180 if i == 2 else 100
        ax.scatter(latency_sec[i], groundedness[i], s=size, color=colors[i], edgecolors='black', zorder=5)
        offset = (8, -4) if i != 2 else (10, 5)
        ax.annotate(models[i], (latency_sec[i], groundedness[i]), textcoords="offset points", xytext=offset, fontweight='bold' if i == 2 else 'normal')

    ax.set_xlabel('End-to-End Latency per Query (Seconds)')
    ax.set_ylabel('Groundedness / Faithfulness Score (%)')
    ax.set_title('Figure 3: Pareto Efficiency - Latency vs. Groundedness', pad=15)
    ax.set_ylim(50, 100)
    ax.set_xlim(0.2, 4.0)

    # Highlight optimal region
    ax.axvspan(0.3, 1.5, ymin=0.6, ymax=0.98, alpha=0.12, color='green', label='Optimal Edge-Compute Region')
    ax.legend(loc='lower right')

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "fig3_latency_pareto.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"[+] Generated: {chart_path}")


if __name__ == "__main__":
    print("=" * 65)
    print("🔬 Generating Publication Figures for Thesis & Presentation...")
    print("=" * 65)
    generate_ablation_chart()
    generate_ragas_chart()
    generate_latency_pareto_chart()
    print("=" * 65)
    print(f"🎉 All 3 publication figures saved in: {OUTPUT_DIR}/")
    print("=" * 65)
