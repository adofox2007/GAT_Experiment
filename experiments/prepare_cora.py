
import json
import pickle
import hashlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import dgl


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "planetoid"

DATA_SOURCE = (
    "https://github.com/kimiyoung/planetoid/tree/master/data"
)

DATA_FILES = [
    "ind.cora.x",
    "ind.cora.tx",
    "ind.cora.allx",
    "ind.cora.y",
    "ind.cora.ty",
    "ind.cora.ally",
    "ind.cora.graph",
    "ind.cora.test.index"
]


def read_pickle(name):
    """读取 Planetoid 官方数据文件。"""

    path = DATA_DIR / f"ind.cora.{name}"

    # 仅加载来自可信官方仓库的 pickle 数据
    with path.open("rb") as f:
        return pickle.load(f, encoding="latin1")


def load_cora():
    """从本地 Planetoid 文件加载 Cora 数据集。"""

    # 1. 检查数据文件
    for name in DATA_FILES:
        path = DATA_DIR / name

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(f"Empty file: {path}")

    # 2. 加载特征、标签和图结构
    x = read_pickle("x")
    tx = read_pickle("tx")
    allx = read_pickle("allx")

    y = read_pickle("y")
    ty = read_pickle("ty")
    ally = read_pickle("ally")

    adjacency = read_pickle("graph")

    # 3. 读取测试节点索引
    test_idx_reorder = np.loadtxt(
        DATA_DIR / "ind.cora.test.index",
        dtype=np.int64
    )

    test_idx_range = np.sort(test_idx_reorder)

    # 4. 合并特征和标签
    features = sp.vstack(
        (allx, tx)
    ).toarray().astype(np.float32)

    onehot_labels = np.vstack(
        (ally, ty)
    )

    num_nodes = features.shape[0]
    num_classes = onehot_labels.shape[1]

    assert x.shape[0] == y.shape[0]
    assert tx.shape[0] == ty.shape[0]
    assert len(test_idx_reorder) == tx.shape[0]
    assert len(np.unique(test_idx_reorder)) == len(
        test_idx_reorder
    )

    assert np.array_equal(
        test_idx_range,
        np.arange(allx.shape[0], num_nodes)
    )

    # 恢复测试节点的正确顺序
    features[test_idx_reorder] = (
        features[test_idx_range].copy()
    )

    onehot_labels[test_idx_reorder] = (
        onehot_labels[test_idx_range].copy()
    )

    # 5. 特征行归一化
    row_sum = features.sum(
        axis=1,
        keepdims=True
    )

    features = np.divide(
        features,
        row_sum,
        out=np.zeros_like(features),
        where=row_sum != 0
    )

    # 6. 将独热标签转换为类别索引
    labels = np.full(
        num_nodes,
        -1,
        dtype=np.int64
    )

    labeled = onehot_labels.sum(axis=1) == 1

    labels[labeled] = onehot_labels[
        labeled
    ].argmax(axis=1)

    # 7. 构建无向图对应的双向边
    # 使用集合去除重复边
    edges = set()

    for node, neighbors in adjacency.items():
        for neighbor in neighbors:

            node_id = int(node)
            neighbor_id = int(neighbor)

            assert 0 <= node_id < num_nodes
            assert 0 <= neighbor_id < num_nodes

            edges.add((node_id, neighbor_id))
            edges.add((neighbor_id, node_id))

    original_edges = len(edges)

    # 删除已有自环
    edges = {
        (s, t)
        for s, t in edges
        if s != t
    }

    # 为每个节点添加一个自环
    edges.update(
        (i, i)
        for i in range(num_nodes)
    )

    # 固定边顺序，保证实验可复现
    edges = sorted(edges)

    src = torch.tensor(
        [edge[0] for edge in edges],
        dtype=torch.long
    )

    dst = torch.tensor(
        [edge[1] for edge in edges],
        dtype=torch.long
    )

    graph = dgl.graph(
        (src, dst),
        num_nodes=num_nodes
    )

    # 8. 构造公开数据集划分
    train_mask = torch.zeros(
        num_nodes, dtype=torch.bool
    )

    val_mask = torch.zeros(
        num_nodes, dtype=torch.bool
    )

    test_mask = torch.zeros(
        num_nodes, dtype=torch.bool
    )

    num_train = y.shape[0]

    train_mask[:num_train] = True

    val_mask[
        num_train:num_train + 500
    ] = True

    test_mask[
        torch.from_numpy(test_idx_range)
    ] = True

    # 9. 保存节点属性
    graph.ndata["feat"] = torch.from_numpy(
        features
    )

    graph.ndata["label"] = torch.from_numpy(
        labels
    )

    graph.ndata["train_mask"] = train_mask
    graph.ndata["val_mask"] = val_mask
    graph.ndata["test_mask"] = test_mask

    return graph, num_classes, original_edges


def main():

    torch.manual_seed(20261128)
    torch.set_num_threads(1)

    graph, num_classes, original_edges = load_cora()

    features = graph.ndata["feat"]
    labels = graph.ndata["label"]

    train_mask = graph.ndata["train_mask"]
    val_mask = graph.ndata["val_mask"]
    test_mask = graph.ndata["test_mask"]

    src, dst = graph.edges()

    # 1. 记录数据集信息
    info = {
        "dataset": "Cora",
        "source": DATA_SOURCE,
        "format": "Planetoid",
        "loading_mode": "Local offline loading",
        "dgl_version": dgl.__version__,
        "num_nodes": graph.num_nodes(),
        "original_num_edges": original_edges,
        "processed_num_edges": graph.num_edges(),
        "num_features": features.shape[1],
        "num_classes": num_classes,
        "train_nodes": int(train_mask.sum()),
        "val_nodes": int(val_mask.sum()),
        "test_nodes": int(test_mask.sum()),
        "unassigned_nodes": int(
            (~(
                train_mask | val_mask | test_mask
            )).sum()
        ),
        "self_loops": int((src == dst).sum()),
        "feature_normalization": "Row normalization",
        "split": "Standard public split",
        "self_loop_strategy": "Exactly one per node"
    }

    # 2. 记录数据文件 SHA256
    info["file_sha256"] = {
        name: hashlib.sha256(
            (DATA_DIR / name).read_bytes()
        ).hexdigest()

        for name in DATA_FILES
    }

    print("=" * 60)
    print("Cora Dataset Preparation")
    print("=" * 60)

    for key, value in info.items():
        if key != "file_sha256":
            print(f"{key}: {value}")

    print("\nFeature shape:", features.shape)
    print("Label shape:", labels.shape)

    print("\nTraining label distribution:")

    distribution = torch.bincount(
        labels[train_mask],
        minlength=num_classes
    )

    for class_id, count in enumerate(distribution):
        print(f"Class {class_id}: {count.item()}")

    # 3. 验证 Cora 基本属性
    assert graph.num_nodes() == 2708
    assert features.shape[1] == 1433
    assert num_classes == 7

    assert int(train_mask.sum()) == 140
    assert int(val_mask.sum()) == 500
    assert int(test_mask.sum()) == 1000

    # 4. 验证划分互不重叠
    assert not (train_mask & val_mask).any()
    assert not (train_mask & test_mask).any()
    assert not (val_mask & test_mask).any()

    # 5. 验证特征和标签
    assert features.shape[0] == graph.num_nodes()
    assert labels.shape[0] == graph.num_nodes()
    assert torch.isfinite(features).all()

    used_mask = train_mask | val_mask | test_mask

    assert labels[used_mask].min().item() >= 0

    assert (
        labels[used_mask].max().item()
        < num_classes
    )

    # 6. 检查特征归一化结果
    row_sums = features.sum(dim=1)

    nonzero_rows = row_sums > 0

    assert torch.allclose(
        row_sums[nonzero_rows],
        torch.ones_like(
            row_sums[nonzero_rows]
        ),
        atol=1e-6
    )

    # 7. 验证每个节点恰好有一个自环
    loop_nodes = src[src == dst]

    loop_counts = torch.bincount(
        loop_nodes,
        minlength=graph.num_nodes()
    )

    assert torch.all(loop_counts == 1)

    # 8. 验证不存在零入度节点
    assert torch.all(
        graph.in_degrees() > 0
    )

    # 9. 保存数据集信息
    output_dir = ROOT / "results" / "tables"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "cora_dataset_info.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            info,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\nDataset information saved to:")
    print(output_path)

    print("\nAll Cora dataset checks passed.")


if __name__ == "__main__":
    main()
