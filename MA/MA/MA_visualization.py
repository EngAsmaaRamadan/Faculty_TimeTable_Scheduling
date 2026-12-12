"""
Member 4 - MA charts for the local search steps experiment.
Charts are saved as PNG files (for the report) and also shown on screen.
"""

import os
import matplotlib.pyplot as plt


def fitness_to_penalty(fitness):
    # evaluator.py: fitness = 1 / (1 + penalty)  ->  penalty = 1/fitness - 1
    return 1.0 / fitness - 1.0


def plot_steps_comparison(summary, out_dir="MA_results", show=True, name=""):
    os.makedirs(out_dir, exist_ok=True)

    labels = [str(row["steps"]) for row in summary]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].bar(labels, [row["avg_hard"] for row in summary])
    axes[0].set_title("Average hard violations")

    axes[1].bar(labels, [row["avg_soft"] for row in summary])
    axes[1].set_title("Average soft violations")

    axes[2].bar(labels, [row["avg_runtime"] for row in summary])
    axes[2].set_title("Average runtime (s)")

    for ax in axes:
        ax.set_xlabel("Local search steps (0 = GA only)")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Effect of the number of local search steps")
    fig.tight_layout()

    path = os.path.join(out_dir, f"ls_steps_comparison_{name}.png")
    fig.savefig(path, dpi=150)
    print("Saved:", path)

    if show:
        plt.show()
    plt.close(fig)


def plot_steps_convergence(all_results, out_dir="MA_results", show=True, name=""):
    """Best penalty per generation (first run of every setting)."""

    os.makedirs(out_dir, exist_ok=True)

    fig = plt.figure(figsize=(8, 5))

    for steps, results in all_results.items():
        history = results[0]["best_history"]
        penalties = [fitness_to_penalty(f) for f in history]
        label = "GA (0 steps)" if steps == 0 else f"MA ({steps} steps)"
        plt.plot(range(1, len(penalties) + 1), penalties, label=label)

    plt.yscale("symlog")
    plt.xlabel("Generation")
    plt.ylabel("Best total penalty (log scale)")
    plt.title("Convergence for different local search steps (run 1)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(out_dir, f"ls_steps_convergence_{name}.png")
    fig.savefig(path, dpi=150)
    print("Saved:", path)

    if show:
        plt.show()
    plt.close(fig)
