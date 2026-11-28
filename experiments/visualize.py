
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "results" / "tables"
TRAIN_DIR = ROOT / "results" / "training"
FIGURE_DIR = ROOT / "results" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# 读取真实实验数据
summary = pd.read_csv(
    TABLE_DIR / "ablation_summary.csv"
)

details = pd.read_csv(
    TABLE_DIR / "ablation_results.csv"
)

assert len(details) == 15
assert len(summary) == 5
assert (summary["runs"] == 3).all()

COLORS = [
    "#4779AE",
    "#43978D",
    "#D3A35C",
    "#8A79B1"
]


def save_figure(fig, filename):

    fig.tight_layout()

    path = FIGURE_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path.name)


# ==============================================
# Figure 1: 去注意力消融
# ==============================================

def plot_attention_ablation():

    names = ["GAT-8", "Uniform-8"]

    data = summary.set_index(
        "model_name"
    ).loc[names]

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    positions = np.arange(len(names))

    means = data["test_mean"].to_numpy()
    stds = data["test_std"].to_numpy()

    ax.bar(
        positions,
        means,
        yerr=stds,
        capsize=6,
        width=0.55,
        color=COLORS[:2],
        alpha=0.85
    )

    for i, name in enumerate(names):

        rows = details[
            details["model_name"] == name
        ].sort_values("seed")

        values = (
            rows["test_accuracy"].to_numpy()
            * 100
        )

        ax.scatter(
            positions[i] + np.linspace(
                -0.12, 0.12, len(values)
            ),
            values,
            color="black",
            s=25,
            zorder=3
        )

        ax.text(
            positions[i],
            means[i] + stds[i] + 0.5,
            f"{means[i]:.2f}%",
            ha="center"
        )

    ax.set_xticks(positions, names)

    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Attention Mechanism Ablation")

    ax.set_ylim(0, 100)

    ax.grid(
        axis="y",
        alpha=0.2
    )

    save_figure(
        fig,
        "01_attention_ablation.png"
    )


# ==============================================
# Figure 2: 不同注意力头数消融
# ==============================================

def plot_head_ablation():

    names = [
        "GAT-1",
        "GAT-2",
        "GAT-4",
        "GAT-8"
    ]

    data = summary.set_index(
        "model_name"
    ).loc[names]

    positions = np.arange(len(names))

    means = data["test_mean"].to_numpy()
    stds = data["test_std"].to_numpy()

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.bar(
        positions,
        means,
        yerr=stds,
        capsize=6,
        color=COLORS,
        width=0.6,
        alpha=0.85
    )

    for i, name in enumerate(names):

        rows = details[
            details["model_name"] == name
        ].sort_values("seed")

        values = (
            rows["test_accuracy"].to_numpy()
            * 100
        )

        ax.scatter(
            positions[i] + np.linspace(
                -0.12, 0.12, len(values)
            ),
            values,
            color="black",
            s=25,
            zorder=3
        )

        ax.text(
            positions[i],
            means[i] + stds[i] + 0.5,
            f"{means[i]:.2f}%",
            ha="center"
        )

    ax.set_xticks(
        positions,
        ["1 Head", "2 Heads", "4 Heads", "8 Heads"]
    )

    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Number of Attention Heads")

    ax.set_ylim(0, 100)

    ax.grid(
        axis="y",
        alpha=0.2
    )

    save_figure(
        fig,
        "02_head_ablation.png"
    )


# ==============================================
# Figure 3: 配对消融结果
# ==============================================

def plot_paired_difference():

    paired = details.pivot(
        index="seed",
        columns="model_name",
        values="test_accuracy"
    )

    differences = (
        paired["GAT-8"]
        - paired["Uniform-8"]
    ) * 100

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    colors = [
        "#43978D" if value >= 0
        else "#C27E55"
        for value in differences
    ]

    bars = ax.bar(
        differences.index.astype(str),
        differences.values,
        color=colors,
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%+.2f",
        padding=4
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.axhline(
        differences.mean(),
        color="#4779AE",
        linestyle="--",
        label=(
            f"Mean: "
            f"{differences.mean():+.2f} pp"
        )
    )

    ax.set_xlabel("Random Seed")

    ax.set_ylabel(
        "Accuracy Difference (percentage points)"
    )

    ax.set_title("GAT-8 vs Uniform-8")
    ax.margins(y=0.20)
    ax.legend()

    save_figure(
        fig,
        "03_paired_attention_difference.png"
    )


# ==============================================
# Figure 4: 训练损失曲线
# ==============================================

def plot_training_loss():

    experiments = [
        ("gat_h8_seed42", "GAT-8"),
        ("uniform_h8_seed42", "Uniform-8"),
        ("gat_h1_seed42", "GAT-1"),
        ("gat_h2_seed42", "GAT-2"),
        ("gat_h4_seed42", "GAT-4")
    ]

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    for folder, label in experiments:

        history = pd.read_csv(
            TRAIN_DIR / folder / "history.csv"
        )

        ax.plot(
            history["epoch"],
            history["train_loss"],
            label=label,
            linewidth=1.3,
            alpha=0.85
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss")
    ax.set_title("Training Loss Curves (Seed 42)")

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "04_training_loss.png"
    )


# ==============================================
# Figure 5: 验证准确率曲线
# ==============================================

def plot_validation_accuracy():

    experiments = [
        ("gat_h8_seed42", "GAT-8"),
        ("uniform_h8_seed42", "Uniform-8"),
        ("gat_h1_seed42", "GAT-1"),
        ("gat_h2_seed42", "GAT-2"),
        ("gat_h4_seed42", "GAT-4")
    ]

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    for folder, label in experiments:

        history = pd.read_csv(
            TRAIN_DIR / folder / "history.csv"
        )

        ax.plot(
            history["epoch"],
            history["val_accuracy"] * 100,
            label=label,
            linewidth=1.3,
            alpha=0.85
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (%)")

    ax.set_title(
        "Validation Accuracy Curves (Seed 42)"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "05_validation_accuracy.png"
    )


def main():

    plot_attention_ablation()
    plot_head_ablation()
    plot_paired_difference()
    plot_training_loss()
    plot_validation_accuracy()

    print("\nAll visualizations generated.")
    print("Output directory:", FIGURE_DIR)


if __name__ == "__main__":
    main()

