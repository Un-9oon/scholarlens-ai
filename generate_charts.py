"""
ScholarLens AI - Empirical Chart Generator
Reads REAL experimental benchmark results from reports/benchmark_results.json
and generates publication-quality figures (300 DPI) for thesis and defense presentation:

1. Figure 1: Empirical Retrieval Ablation Study (Dense vs. BM25 vs. Hybrid RRF)
2. Figure 2: Heuristic evidence-gate classification metrics
3. Figure 3: Query Execution Latency & Guardrail Rejection Profile
"""

import os
import matplotlib.pyplot as plt
import numpy as np

REPORTS_DIR = "./reports"
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Styling for academic publications
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.titlesize': 14,
    'figure.dpi': 300
})


def load_real_benchmark_data():
    """Runs a fresh benchmark; never presents a previous run as newly measured."""
    print("[*] Running benchmark.py to produce fresh chart data...")
    from benchmark import run_benchmark
    data = run_benchmark()
    if not data:
        return None
    if data.get("schema_version") != 2 or "metrics" not in data:
        raise ValueError("Benchmark did not return the expected current schema.")
    return data


def generate_empirical_ablation_chart(data):
    """Figure 1: Real measured ablation across Dense, BM25, and Hybrid RRF."""
    metrics_data = data.get("metrics", {})
    dense_p1 = metrics_data.get("dense_keyword_hit_at_1", 0.0)
    bm25_p1 = metrics_data.get("sparse_keyword_hit_at_1", 0.0)
    hybrid_p1 = metrics_data.get("hybrid_keyword_hit_at_1", 0.0)
    guardrail_acc = metrics_data.get("guardrail_accuracy", 0.0)

    categories = ['Dense Only\n(Vector)', 'Sparse Only\n(BM25)', 'Hybrid RRF\n(Proposed)', 'Guardrail\nAccuracy']
    scores = [dense_p1, bm25_p1, hybrid_p1, guardrail_acc]
    colors = ['#93c5fd', '#fcd34d', '#34d399', '#818cf8']
    edge_colors = ['#1e40af', '#b45309', '#065f46', '#3730a3']

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.bar(categories, scores, width=0.45, color=colors, edgecolor=edge_colors, linewidth=1.5)

    ax.set_ylabel('Keyword hit rate @ 1 / accuracy (%)')
    ax.set_title('Figure 1: Retrieval Keyword Hit Rate and Guardrail Accuracy\n'
                 f'(Diagnostic sample: {data.get("total_chunks", 0)} chunks, {data.get("total_queries", 0)} queries)', pad=12)
    ax.set_ylim(0, 115)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=10)

    ax.axhline(100, color='#94a3b8', linestyle='--', alpha=0.5, linewidth=1)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig1_ablation_study.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[+] Generated: {out_path}")


def generate_guardrail_metrics_chart(data):
    """Figure 2: Classification metrics calculated from labeled guardrail queries."""
    metrics_data = data.get("metrics", {})
    categories = ['Precision', 'Recall', 'F1', 'Accuracy']
    empirical_values = [
        metrics_data.get("guardrail_precision", 0.0),
        metrics_data.get("guardrail_recall", 0.0),
        metrics_data.get("guardrail_f1", 0.0),
        metrics_data.get("guardrail_accuracy", 0.0),
    ]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(categories, empirical_values, width=0.45, color='#38bdf8', edgecolor='#0284c7', linewidth=1.5)

    ax.set_ylabel('Score (%)')
    ax.set_title('Figure 2: Guardrail Classification Metrics on the Labeled Sample', pad=12)
    ax.set_ylim(0, 115)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig2_guardrail_metrics.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[+] Generated: {out_path}")


def generate_latency_chart(data):
    """Figure 3: Measured Query Latency per Test Query."""
    details = data.get("query_details", [])
    if not details:
        return

    q_labels = [d["query_id"].upper() for d in details]
    dense_latencies = [d.get("dense_latency_ms", 0.0) for d in details]
    sparse_latencies = [d.get("sparse_latency_ms", 0.0) for d in details]
    hybrid_latencies = [d.get("hybrid_latency_ms", d.get("latency_ms", 0.0)) for d in details]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(q_labels))
    width = 0.25
    ax.bar(x - width, dense_latencies, width, label="Dense", color="#60a5fa")
    ax.bar(x, sparse_latencies, width, label="BM25", color="#fbbf24")
    ax.bar(x + width, hybrid_latencies, width, label="Hybrid", color="#34d399")

    ax.set_ylabel('Execution Latency (Milliseconds)')
    ax.set_xticks(x, q_labels)
    ax.set_xlabel('Benchmark Query Identifier')
    ax.set_title('Figure 3: Measured Retrieval Latency by Search Channel', pad=12)
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig3_latency_pareto.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[+] Generated: {out_path}")


if __name__ == "__main__":
    print("=" * 65)
    print("🔬 Generating Measured Empirical Figures from Benchmark...")
    print("=" * 65)
    data = load_real_benchmark_data()
    if data is None:
        raise SystemExit("The benchmark did not produce results; no charts were generated.")
    generate_empirical_ablation_chart(data)
    generate_guardrail_metrics_chart(data)
    generate_latency_chart(data)
    print("=" * 65)
    print(f"🎉 All figures updated with real measured benchmark data in: {FIGURES_DIR}/")
    print("=" * 65)
