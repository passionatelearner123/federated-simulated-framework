"""Generate publication-ready figures from experiment JSON results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_figures(results: dict, fig_dir: Path) -> None:
    """Create accuracy comparison, privacy-utility, convergence, confusion matrix, and alpha plots."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Accuracy comparison bar chart (Fig 5)
    b = results["baselines"]
    fed_full = results["ablation"]["full_dp_sa"]["final_metrics"]
    names = ["SVM", "CNN", "LSTM", "Centralised\nBERT", "Federated\nBERT (DP+SA)"]
    accs = [
        b["svm"]["accuracy"] * 100,
        b["cnn"]["accuracy"] * 100,
        b["lstm"]["accuracy"] * 100,
        b["centralised_bert"]["accuracy"] * 100,
        fed_full["accuracy"] * 100,
    ]
    colors = ["#7EC8E3", "#F4A261", "#2A9D8F", "#E63946", "#6D28D9"]
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(names, accs, color=colors, width=0.58)
    for bar, val in zip(bars, accs):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.6,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    plt.ylim(0, 108)
    plt.ylabel("Test Accuracy (%)")
    plt.title("Accuracy Comparison on Cervical Cancer Sentiment Dataset")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_accuracy_comparison.png", dpi=200)
    plt.close()

    # 2. Privacy-Utility Trade-off (Fig 2)
    dp_list = results["dp_sweep"]
    sigmas = [d["dp_sigma"] for d in dp_list]
    dp_accs = [d["final_metrics"]["accuracy"] * 100 for d in dp_list]
    plt.figure(figsize=(7.5, 4.5))
    plt.plot(sigmas, dp_accs, marker="o", linewidth=2.2, color="#1B365D")
    for s, a in zip(sigmas, dp_accs):
        plt.annotate(
            f"{a:.2f}%",
            (s, a),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8.5,
        )
    plt.xlabel("Differential Privacy Noise Multiplier (σ)")
    plt.ylabel("Model Accuracy (%)")
    plt.title("Privacy-Utility Trade-off of Federated BERT under Differential Privacy")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_privacy_utility.png", dpi=200)
    plt.close()

    # 3. Training Convergence (Fig 4)
    hist = results["ablation"]["full_dp_sa"]["round_history"]
    rnds = [h["round"] for h in hist]
    tr_loss = [h["avg_client_train_loss"] for h in hist]
    te_loss = [h["test_loss"] for h in hist]
    plt.figure(figsize=(7.5, 4.5))
    plt.plot(rnds, tr_loss, marker="o", label="Avg Client Train Loss", linewidth=2)
    plt.plot(rnds, te_loss, marker="s", label="Global Test Loss", linewidth=2)
    plt.xticks(rnds)
    plt.xlabel("Federated Communication Rounds")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Training Convergence of Privacy-Preserving Federated BERT (DP + SA)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_training_convergence.png", dpi=200)
    plt.close()

    # 4. Confusion Matrix (Fig 6)
    cm = np.array(fed_full["confusion_matrix"])
    plt.figure(figsize=(5.5, 4.8))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xticks([0, 1, 2], ["Negative", "Neutral", "Positive"])
    plt.yticks([0, 1, 2], ["Negative", "Neutral", "Positive"])
    thresh = cm.max() / 2.0
    for i in range(3):
        for j in range(3):
            plt.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10,
                fontweight="bold",
            )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix of Proposed Federated BERT (DP + SA)")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig6_confusion_matrix.png", dpi=200)
    plt.close()

    # 5. Dirichlet Alpha Non-IID Sensitivity (Fig 7)
    if results.get("alpha_sweep"):
        alps = [a["dirichlet_alpha"] for a in results["alpha_sweep"]]
        a_accs = [a["final_metrics"]["accuracy"] * 100 for a in results["alpha_sweep"]]
        a_f1s = [a["final_metrics"]["macro_f1"] * 100 for a in results["alpha_sweep"]]
        plt.figure(figsize=(7.5, 4.5))
        x_pos = np.arange(len(alps))
        plt.plot(x_pos, a_accs, marker="o", linewidth=2.2, label="Accuracy (%)", color="#1B365D")
        plt.plot(x_pos, a_f1s, marker="s", linewidth=2.2, label="Macro F1 (%)", color="#E63946")
        for xp, ac in zip(x_pos, a_accs):
            plt.annotate(
                f"{ac:.2f}%",
                (xp, ac),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.5,
            )
        plt.xticks(x_pos, [f"α = {a}" for a in alps])
        plt.ylim(max(50, min(a_f1s) - 5), 100)
        plt.xlabel("Dirichlet Concentration Parameter (α)")
        plt.ylabel("Score (%)")
        plt.title("Impact of Non-IID Data Heterogeneity (Dirichlet α) on Federated BERT")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig7_alpha_heterogeneity.png", dpi=200)
        plt.close()

    print("Generated PNG figures in:", fig_dir)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Plot experiment figures from JSON.")
    parser.add_argument(
        "--results",
        type=Path,
        default=repo_root / "data" / "all_experiments_results.json",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=repo_root / "data" / "figures",
    )
    args = parser.parse_args()
    with open(args.results, "r", encoding="utf-8") as f:
        results = json.load(f)
    generate_figures(results, args.fig_dir)


if __name__ == "__main__":
    main()
