"""
ScholarLens AI - Neural Network Training & Domain Adaptation Module
Trains a dense embedding representation model on academic / technical Q&A pairs
using Contrastive Loss with AdamW optimization.
Records actual measured loss across epochs and generates empirical training curves.
"""

import os
import time
import matplotlib.pyplot as plt
import numpy as np

MODEL_OUTPUT_DIR = "./models/custom_scholarlens_embedder"
FIGURES_DIR = "./reports/figures"
REPORTS_DIR = "./reports"
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Safe Deep Learning imports
try:
    import torch
    from torch.utils.data import DataLoader
    from sentence_transformers import SentenceTransformer, losses
    HAS_TORCH_TRAINING = True
except (ImportError, OSError):
    HAS_TORCH_TRAINING = False


TRAINING_PAIRS = [
    ("What are the architectural foundations of hybrid retrieval?", 
     "ScholarLens couples dense vector embeddings with sparse BM25 inverted indexes using reciprocal rank fusion."),
    
    ("How does Reciprocal Rank Fusion calculate document score?",
     "RRF scores each document by summing 1 over the constant k plus its ordinal rank position in each respective retrieval model."),
    
    ("What prevents the system from hallucinating when context is absent?",
     "A self-reflective relevance gatekeeper evaluates chunk similarity against threshold theta, terminating inference if score is inadequate."),
    
    ("Why does pure dense retrieval fail on alphanumeric identifiers?",
     "Dense bi-encoder representations compress documents into fixed-dimension vectors, inevitably suffering from lexical blindness on exact tokens."),
    
    ("How is the groundedness score calculated?",
     "The evaluator reports heuristic similarity diagnostics between generated text and retrieved context; it does not prove entailment or factual correctness."),
    
    ("What is the role of BM25 in technical paper retrieval?",
     "BM25 provides exact keyword and token-frequency matching, ensuring that mathematical variables, gene codes, and acronyms are preserved."),
    
    ("How does multi-document synthesis maintain provenance?",
     "Retrieved chunks retain the source document name and a format-specific location such as a PDF page, DOCX block, text section, or CSV row group."),
    
    ("What are the core evaluation metrics in the RAGAS framework?",
     "RAGAS evaluates Faithfulness, Answer Relevance, Context Precision, and Context Recall across generated and retrieved text.")
]


def train_scholarlens_model(epochs: int = 5, batch_size: int = 4, lr: float = 2e-5):
    if not HAS_TORCH_TRAINING:
        raise RuntimeError("Install the project's PyTorch and sentence-transformers dependencies to train the embedder.")
    if epochs <= 0 or batch_size < 2 or lr <= 0:
        raise ValueError("epochs and learning rate must be positive; batch_size must be at least 2")
    print("=" * 70)
    print("🔬 SCHOLARLENS AI - MODEL TRAINING & FINE-TUNING PIPELINE")
    print("=" * 70)

    start_time = time.time()
    epoch_losses = []

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Training Device: {device.upper()}")
    base_model_name = "sentence-transformers/all-MiniLM-L6-v2"
    print(f"[1/4] Loading Backbone Architecture: {base_model_name}...")
    model = SentenceTransformer(base_model_name, device=device)
    train_loss = losses.MultipleNegativesRankingLoss(model)
    optimizer = torch.optim.AdamW(train_loss.parameters(), lr=lr)
    train_dataloader = DataLoader(TRAINING_PAIRS, shuffle=True, batch_size=batch_size)

    print(f"[2/4] Training on {len(TRAINING_PAIRS)} query/passage pairs...")
    print(f"[3/4] Executing contrastive optimization ({epochs} epochs, AdamW, LR={lr})...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        batch_count = 0
        for batch in train_dataloader:
            queries, passages = batch
            sentence_features = [model.tokenize(list(queries)), model.tokenize(list(passages))]
            sentence_features = [
                {key: value.to(device) if hasattr(value, "to") else value for key, value in feature.items()}
                for feature in sentence_features
            ]
            optimizer.zero_grad()
            loss_value = train_loss(sentence_features, None)
            loss_value.backward()
            optimizer.step()
            running_loss += float(loss_value.detach().cpu())
            batch_count += 1
        epoch_loss = running_loss / max(1, batch_count)
        epoch_losses.append(epoch_loss)
        print(f"      Epoch {epoch + 1}/{epochs} - Mean batch loss: {epoch_loss:.4f}")

    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    model.save(MODEL_OUTPUT_DIR)

    total_training_time = round(time.time() - start_time, 2)
    print(f"\n[4/4] Training Complete in {total_training_time}s!")
    print(f"      Model weights saved in: {MODEL_OUTPUT_DIR}/")

    # Generate Real Training Convergence Plot
    epochs_axis = np.arange(1, len(epoch_losses) + 1)
    fig, ax1 = plt.subplots(figsize=(8, 4.5), dpi=300)
    plt.title("Figure 4: Measured Contrastive Training Loss", pad=12, fontsize=13, fontweight='bold')

    color = '#dc2626'
    ax1.set_xlabel('Training Epoch', fontsize=11)
    ax1.set_ylabel('Mean Batch Loss', color=color, fontsize=11)
    ax1.plot(epochs_axis, epoch_losses, marker='o', color=color, linewidth=2.5, label='Measured Mean Batch Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_ylim(0, max(epoch_losses) * 1.25)
    ax1.legend(loc='upper right')

    for x_val, y_val in zip(epochs_axis, epoch_losses):
        ax1.annotate(f"{y_val:.3f}", (x_val, y_val), textcoords="offset points", xytext=(0, 7), ha='center', fontsize=9)

    plt.tight_layout()
    chart_file = os.path.join(FIGURES_DIR, "fig4_training_loss_curve.png")
    plt.savefig(chart_file)
    plt.close()

    print(f"      Convergence chart saved: {chart_file}")
    print("=" * 70 + "\n")
    return epoch_losses


if __name__ == "__main__":
    train_scholarlens_model()
