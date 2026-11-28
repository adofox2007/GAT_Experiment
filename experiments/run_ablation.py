
import json
from pathlib import Path

import pandas as pd

from experiments.train_cora import train


ROOT = Path(__file__).resolve().parents[1]

SEEDS = [42, 123, 2026]

# 五组正式实验配置
EXPERIMENTS = [
    {
        "id": "E01",
        "name": "GAT-8",
        "heads": 8,
        "attention": True
    },
    {
        "id": "E02",
        "name": "Uniform-8",
        "heads": 8,
        "attention": False
    },
    {
        "id": "E03",
        "name": "GAT-1",
        "heads": 1,
        "attention": True
    },
    {
        "id": "E04",
        "name": "GAT-2",
        "heads": 2,
        "attention": True
    },
    {
        "id": "E05",
        "name": "GAT-4",
        "heads": 4,
        "attention": True
    }
]


def run_experiment(config, seed):
    """运行单组实验，复用已经完成的有效结果。"""

    heads = config["heads"]
    use_attention = config["attention"]

    prefix = (
        "gat" if use_attention else "uniform"
    )

    experiment_name = (
        f"{prefix}_h{heads}_seed{seed}"
    )

    output_dir = (
        ROOT / "results" / "training"
        / experiment_name
    )

    result_path = output_dir / "result.json"
    history_path = output_dir / "history.csv"

    # 如果实验已经完成，则直接读取原有结果
    if result_path.is_file() and history_path.is_file():

        with result_path.open(
            "r", encoding="utf-8"
        ) as f:
            result = json.load(f)

        expected_config = {
            "dataset": "Cora",
            "seed": seed,
            "num_heads": heads,
            "use_attention": use_attention,
            "hidden_dim": 64,
            "max_epochs": 200,
            "patience": 30,
            "learning_rate": 0.005,
            "weight_decay": 5e-4,
            "dropout": 0.6,
            "num_threads": 1,
            "attention_normalization_passed": True
        }

        for key, value in expected_config.items():

            if result.get(key) != value:
                raise RuntimeError(
                    f"Existing result mismatch: "
                    f"{experiment_name}, {key}"
                )

        history = pd.read_csv(history_path)

        if len(history) != result["epochs_trained"]:
            raise RuntimeError(
                f"Incomplete history: {experiment_name}"
            )

        print(
            f"Reuse completed experiment: "
            f"{experiment_name}"
        )

    else:

        result = train(
            num_heads=heads,
            seed=seed,
            use_attention=use_attention,
            hidden_dim=64,
            max_epochs=200,
            patience=30,
            learning_rate=0.005,
            weight_decay=5e-4,
            dropout=0.6
        )

    result["experiment_id"] = config["id"]
    result["model_name"] = config["name"]

    return result


def main():

    all_results = []

    total = len(EXPERIMENTS) * len(SEEDS)

    current = 0

    # 1. 依次运行五组实验
    for config in EXPERIMENTS:

        for seed in SEEDS:

            current += 1

            print("\n" + "=" * 60)

            print(
                f"Experiment {current}/{total}: "
                f"{config['name']}, seed={seed}"
            )

            print("=" * 60)

            result = run_experiment(
                config, seed
            )

            all_results.append(result)

            print(
                f"Test accuracy: "
                f"{result['test_accuracy']:.4%}"
            )

    # 2. 检查正式实验数量
    df = pd.DataFrame(all_results)

    assert len(df) == 15

    assert not df.duplicated(
        ["experiment_id", "seed"]
    ).any()

    assert df[
        "attention_normalization_passed"
    ].all()

    # 3. 创建结果保存目录
    output_dir = ROOT / "results" / "tables"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 保存15次训练的完整数据
    detail_path = (
        output_dir / "ablation_results.csv"
    )

    df.to_csv(
        detail_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 4. 计算各组实验均值与样本标准差
    summary = (
        df.groupby(
            ["experiment_id", "model_name"],
            sort=False
        )
        .agg(
            runs=("seed", "count"),
            heads=("num_heads", "first"),
            hidden_dim=("hidden_dim", "first"),
            parameters=("parameter_count", "first"),
            test_mean=("test_accuracy", "mean"),
            test_std=("test_accuracy", "std"),
            val_mean=("val_accuracy", "mean"),
            val_std=("val_accuracy", "std"),
            train_mean=("train_accuracy", "mean"),
            time_mean=(
                "training_time_seconds", "mean"
            ),
            epochs_mean=(
                "epochs_trained", "mean"
            )
        )
        .reset_index()
    )

    assert (summary["runs"] == 3).all()

    # 将准确率转换为百分数
    for column in [
        "test_mean",
        "test_std",
        "val_mean",
        "val_std",
        "train_mean"
    ]:

        summary[column] *= 100

    # 5. 保存消融实验汇总
    summary_path = (
        output_dir / "ablation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 6. 打印最终实验汇总
    print("\n" + "=" * 75)
    print("Final Ablation Experiment Results")
    print("=" * 75)

    for _, row in summary.iterrows():

        print(
            f"{row['model_name']:12s} | "
            f"Test: {row['test_mean']:.2f}% "
            f"+/- {row['test_std']:.2f}% | "
            f"Val: {row['val_mean']:.2f}% | "
            f"Parameters: {int(row['parameters'])}"
        )

    # 7. 去注意力配对比较
    paired = df.pivot(
        index="seed",
        columns="experiment_id",
        values="test_accuracy"
    )

    difference = (
        paired["E01"] - paired["E02"]
    ) * 100

    print("\nAttention Ablation:")

    print(
        "GAT-8 minus Uniform-8 "
        "(percentage points)"
    )

    for seed, value in difference.items():

        print(
            f"Seed {seed}: {value:+.2f}"
        )

    print(
        f"Mean difference: "
        f"{difference.mean():+.2f}"
    )

    print("\nCompleted experiments:", len(df))
    print("Detailed results:", detail_path)
    print("Summary results:", summary_path)

    print(
        "\nAll ablation experiments "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
