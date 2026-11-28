
import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.models import GATClassifier
from experiments.prepare_cora import load_cora


ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed):
    """设置随机种子。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def accuracy(logits, labels, mask):
    """计算指定节点集合的分类准确率。"""

    predictions = logits[mask].argmax(dim=1)

    correct = (
        predictions == labels[mask]
    ).float()

    return correct.mean().item()


def train(
    num_heads=8,
    seed=42,
    use_attention=True,
    hidden_dim=64,
    max_epochs=200,
    patience=30,
    learning_rate=0.005,
    weight_decay=5e-4,
    dropout=0.6
):

    # 1. 设置实验环境
    set_seed(seed)

    graph, num_classes, _ = load_cora()

    features = graph.ndata["feat"]
    labels = graph.ndata["label"]

    train_mask = graph.ndata["train_mask"]
    val_mask = graph.ndata["val_mask"]
    test_mask = graph.ndata["test_mask"]

    src, dst = graph.edges()

    # 2. 创建模型
    model = GATClassifier(
        in_features=features.shape[1],
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        dropout=dropout,
        use_attention=use_attention
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # 3. 设置实验名称
    attention_name = (
        "gat" if use_attention else "uniform"
    )

    experiment_name = (
        f"{attention_name}_"
        f"h{num_heads}_seed{seed}"
    )

    output_dir = (
        ROOT / "results" / "training"
        / experiment_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("Cora Node Classification")
    print("=" * 60)

    print("Experiment:", experiment_name)
    print("Nodes:", graph.num_nodes())
    print("Edges:", graph.num_edges())
    print("Input dimension:", features.shape[1])
    print("Classes:", num_classes)
    print("Attention heads:", num_heads)
    print("Hidden dimension:", hidden_dim)
    print("Use attention:", use_attention)
    print("Parameters:", parameter_count)
    print("Random seed:", seed)
    print("Device: CPU")
    print("Threads:", torch.get_num_threads())

    # 4. 初始化训练记录
    history = []

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

    no_improvement = 0

    start_time = time.perf_counter()

    # 固定训练阶段随机数起点
    set_seed(seed)

    # 5. 正式训练
    for epoch in range(1, max_epochs + 1):

        model.train()

        optimizer.zero_grad()

        logits, _, _ = model(
            features, src, dst
        )

        # 仅使用训练节点标签计算损失
        loss = F.cross_entropy(
            logits[train_mask],
            labels[train_mask]
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite training loss."
            )

        loss.backward()

        optimizer.step()

        # 6. 训练集和验证集评估
        model.eval()

        with torch.no_grad():

            eval_logits, _, _ = model(
                features, src, dst
            )

            train_acc = accuracy(
                eval_logits,
                labels,
                train_mask
            )

            val_acc = accuracy(
                eval_logits,
                labels,
                val_mask
            )

            val_loss = F.cross_entropy(
                eval_logits[val_mask],
                labels[val_mask]
            ).item()

        # 7. 保存每轮训练记录
        history.append({
            "epoch": epoch,
            "train_loss": loss.item(),
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        # 8. 根据验证集选择最佳模型
        # 优先验证准确率；
        # 准确率相同时比较验证损失
        improved = (
            val_acc > best_val_acc
            or (
                val_acc == best_val_acc
                and val_loss < best_val_loss
            )
        )

        if improved:

            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            no_improvement = 0

        else:
            no_improvement += 1

        # 9. 打印训练进度
        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"Loss {loss.item():.6f} | "
                f"Train {train_acc:.4f} | "
                f"Val {val_acc:.4f}"
            )

        # 10. Early Stopping
        if no_improvement >= patience:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    training_time = (
        time.perf_counter() - start_time
    )

    # 11. 恢复验证集表现最佳的模型
    if best_state is None:
        raise RuntimeError(
            "No valid model checkpoint."
        )

    model.load_state_dict(best_state)

    model.eval()

    # 12. 仅在训练结束后评估测试集
    with torch.no_grad():

        logits, attention1, attention2 = model(
            features, src, dst
        )

        train_acc = accuracy(
            logits, labels, train_mask
        )

        val_acc = accuracy(
            logits, labels, val_mask
        )

        test_acc = accuracy(
            logits, labels, test_mask
        )

    # 13. 验证训练后注意力合法性
    assert torch.isfinite(logits).all()
    assert torch.isfinite(attention1).all()
    assert torch.isfinite(attention2).all()

    attention_sum1 = torch.zeros(
        graph.num_nodes(),
        num_heads
    ).index_add(
        0, dst, attention1
    )

    attention_sum2 = torch.zeros(
        graph.num_nodes(), 1
    ).index_add(
        0, dst, attention2
    )

    torch.testing.assert_close(
        attention_sum1,
        torch.ones_like(attention_sum1),
        atol=1e-6,
        rtol=1e-5
    )

    torch.testing.assert_close(
        attention_sum2,
        torch.ones_like(attention_sum2),
        atol=1e-6,
        rtol=1e-5
    )

    # 14. 汇总实验结果
    result = {
        "experiment": experiment_name,
        "dataset": "Cora",
        "seed": seed,
        "num_heads": num_heads,
        "hidden_dim": hidden_dim,
        "head_dim": hidden_dim // num_heads,
        "use_attention": use_attention,
        "dropout": dropout,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "max_epochs": max_epochs,
        "patience": patience,
        "parameter_count": parameter_count,
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
        "test_accuracy": test_acc,
        "best_val_loss": best_val_loss,
        "training_time_seconds": training_time,
        "attention_normalization_passed": True,
        "device": "CPU",
        "num_threads": torch.get_num_threads()
    }

    # 15. 保存训练历史
    history_path = output_dir / "history.csv"

    with history_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)

    # 16. 保存实验汇总
    result_path = output_dir / "result.json"

    with result_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4,
            ensure_ascii=False
        )

    # 17. 保存最终结果
    print("\n" + "=" * 60)
    print("Final Training Results")
    print("=" * 60)

    print("Experiment:", experiment_name)
    print("Best epoch:", best_epoch)
    print("Epochs trained:", len(history))
    print("Parameters:", parameter_count)

    print(
        f"Train accuracy: {train_acc:.4%}"
    )

    print(
        f"Validation accuracy: {val_acc:.4%}"
    )

    print(
        f"Test accuracy: {test_acc:.4%}"
    )

    print(
        f"Training time: {training_time:.2f}s"
    )

    print(
        "Attention normalization: PASSED"
    )

    print("\nResults saved to:")
    print(output_dir)

    print("\nTraining completed successfully.")

    return result


def main():

    parser = argparse.ArgumentParser(
        description="Train manual GAT on Cora"
    )

    parser.add_argument(
        "--heads",
        type=int,
        choices=[1, 2, 4, 8],
        default=8
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=200
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=30
    )

    parser.add_argument(
        "--no-attention",
        action="store_true"
    )

    args = parser.parse_args()

    train(
        num_heads=args.heads,
        seed=args.seed,
        use_attention=not args.no_attention,
        max_epochs=args.epochs,
        patience=args.patience
    )


if __name__ == "__main__":
    main()
