
import pytest
import torch
import dgl

from dgl.nn import GATConv
from src.multihead_gat import (
    MultiHeadGAT,
    multihead_softmax
)


torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.manual_seed(20261128)


# ==================================================
# 1. 创建参数完全一致的手动模型和参考模型
# ==================================================

def create_models(in_dim, out_dim, heads):

    manual = MultiHeadGAT(
        in_features=in_dim,
        out_features=out_dim,
        num_heads=heads,
        merge="none",
        feat_drop=0.0,
        attn_drop=0.0
    )

    reference = GATConv(
        in_feats=in_dim,
        out_feats=out_dim,
        num_heads=heads,
        feat_drop=0.0,
        attn_drop=0.0,
        negative_slope=0.2,
        residual=False,
        bias=False,
        allow_zero_in_degree=True
    )

    with torch.no_grad():
        reference.fc.weight.copy_(
            manual.linear.weight
        )

        reference.attn_l.copy_(
            manual.attn_src.unsqueeze(0)
        )

        reference.attn_r.copy_(
            manual.attn_dst.unsqueeze(0)
        )

    manual.eval()
    reference.eval()

    return manual, reference


def assert_close(actual, expected):
    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-6,
        rtol=1e-5
    )


# ==================================================
# 2. 随机图与不同注意力头数
# ==================================================

@pytest.mark.parametrize(
    "in_dim,out_dim,heads",
    [
        (1, 1, 1),
        (4, 2, 2),
        (8, 4, 4),
        (16, 8, 8),
        (16, 2, 1),
        (2, 16, 4)
    ]
)
def test_random_graph(
    in_dim, out_dim, heads
):
    n = 20
    e = 80

    src = torch.randint(0, n, (e,))
    dst = torch.randint(0, n, (e,))

    features = torch.randn(n, in_dim)

    graph = dgl.graph(
        (src, dst), num_nodes=n
    )

    manual, reference = create_models(
        in_dim, out_dim, heads
    )

    output, attention = manual(
        features, src, dst
    )

    ref_output, ref_attention = reference(
        graph,
        features,
        get_attention=True
    )

    assert output.shape == (
        n, heads, out_dim
    )

    assert attention.shape == (e, heads)

    assert_close(output, ref_output)

    assert_close(
        attention,
        ref_attention.squeeze(-1)
    )

    assert torch.isfinite(output).all()
    assert torch.isfinite(attention).all()


# ==================================================
# 3. Softmax 归一化正确性
# ==================================================

def test_neighborhood_softmax():

    scores = torch.tensor([
        [1.0, 3.0],
        [2.0, 2.0],
        [3.0, 1.0],
        [5.0, 6.0]
    ])

    dst = torch.tensor([0, 0, 0, 1])

    attention = multihead_softmax(
        scores, dst, num_nodes=3
    )

    expected = torch.cat([
        torch.softmax(scores[:3], dim=0),
        torch.ones(1, 2)
    ], dim=0)

    assert_close(attention, expected)

    sums = torch.zeros(3, 2).index_add(
        0, dst, attention
    )

    assert_close(
        sums,
        torch.tensor([
            [1.0, 1.0],
            [1.0, 1.0],
            [0.0, 0.0]
        ])
    )


def test_softmax_numerical_stability():

    scores = torch.tensor([
        [10000.0, -10000.0],
        [9999.0, -10001.0],
        [9998.0, -10002.0]
    ])

    dst = torch.tensor([0, 0, 0])

    attention = multihead_softmax(
        scores, dst, num_nodes=1
    )

    expected = torch.softmax(
        scores, dim=0
    )

    assert torch.isfinite(attention).all()

    assert_close(attention, expected)

    assert_close(
        attention.sum(dim=0),
        torch.ones(2)
    )


# ==================================================
# 4. 多头拼接与平均
# ==================================================

@pytest.mark.parametrize(
    "merge",
    ["concat", "mean", "none"]
)
def test_multihead_merge(merge):

    n = 5
    heads = 4
    out_dim = 3

    src = torch.tensor([0, 1, 2, 3, 4])
    dst = torch.tensor([1, 2, 3, 4, 0])

    features = torch.randn(n, 6)

    model = MultiHeadGAT(
        6, out_dim, heads, merge="none"
    )

    raw, _ = model(features, src, dst)

    model.merge = merge

    output, _ = model(
        features, src, dst
    )

    if merge == "concat":
        assert output.shape == (n, 12)

        assert_close(
            output, raw.reshape(n, 12)
        )

    elif merge == "mean":
        assert output.shape == (n, 3)

        assert_close(
            output, raw.mean(dim=1)
        )

    else:
        assert output.shape == (n, 4, 3)
        assert_close(output, raw)


# ==================================================
# 5. 特殊图结构
# ==================================================

@pytest.mark.parametrize(
    "n,src_list,dst_list",
    [
        # 孤立节点
        (4, [0, 1], [1, 0]),

        # 自环
        (3, [0, 1, 2], [0, 1, 2]),

        # 重复边
        (3, [0, 0, 1, 2], [2, 2, 2, 2]),

        # 有向图
        (3, [0, 1], [1, 2]),

        # 无向图
        (3, [0, 1, 1, 2], [1, 0, 2, 1]),

        # 单节点图
        (1, [0], [0])
    ]
)
def test_special_graphs(
    n, src_list, dst_list
):

    src = torch.tensor(
        src_list, dtype=torch.long
    )

    dst = torch.tensor(
        dst_list, dtype=torch.long
    )

    features = torch.randn(n, 4)

    manual, reference = create_models(
        4, 2, 2
    )

    graph = dgl.graph(
        (src, dst), num_nodes=n
    )

    output, attention = manual(
        features, src, dst
    )

    ref_output, ref_attention = reference(
        graph,
        features,
        get_attention=True
    )

    assert_close(output, ref_output)

    assert_close(
        attention,
        ref_attention.squeeze(-1)
    )

    degree = torch.bincount(
        dst, minlength=n
    )

    attention_sum = torch.zeros(
        n, 2
    ).index_add(
        0, dst, attention
    )

    expected = (
        (degree > 0)
        .float()
        .unsqueeze(-1)
        .expand(-1, 2)
    )

    assert_close(
        attention_sum, expected
    )

    # 当前无偏置、无残差模型中，
    # 无入边节点的输出应为零
    assert_close(
        output[degree == 0],
        torch.zeros_like(
            output[degree == 0]
        )
    )


# ==================================================
# 6. 无边图与零节点空图
# ==================================================

@pytest.mark.parametrize("num_nodes", [0, 4])
def test_empty_graph(num_nodes):

    features = torch.randn(
        num_nodes,
        4,
        requires_grad=True
    )

    src = torch.empty(
        0, dtype=torch.long
    )

    dst = torch.empty(
        0, dtype=torch.long
    )

    model = MultiHeadGAT(
        4, 3, 2, merge="concat"
    )

    output, attention = model(
        features, src, dst
    )

    assert output.shape == (
        num_nodes, 6
    )

    assert attention.shape == (0, 2)

    assert_close(
        output, torch.zeros_like(output)
    )

    assert torch.isfinite(output).all()

    output.sum().backward()

    assert features.grad is not None

    assert_close(
        features.grad,
        torch.zeros_like(features)
    )

    assert model.linear.weight.grad is not None

    assert_close(
        model.linear.weight.grad,
        torch.zeros_like(
            model.linear.weight
        )
    )


# ==================================================
# 7. 非法输入检查
# ==================================================

@pytest.mark.parametrize(
    "invalid_src",
    [
        torch.tensor([0.5]),
        torch.tensor([True]),
        torch.tensor([[0]]),
        torch.tensor([-1]),
        torch.tensor([3])
    ]
)
def test_invalid_indices(invalid_src):

    features = torch.randn(3, 4)

    dst = torch.tensor([1])

    model = MultiHeadGAT(4, 2, 2)

    with pytest.raises(
        (TypeError, ValueError)
    ):
        model(
            features, invalid_src, dst
        )


def test_mismatched_edge_lengths():

    model = MultiHeadGAT(4, 2, 2)

    features = torch.randn(3, 4)

    src = torch.tensor([0, 1])
    dst = torch.tensor([2])

    with pytest.raises(ValueError):
        model(features, src, dst)


def test_invalid_feature_shape():

    model = MultiHeadGAT(4, 2, 2)

    src = torch.tensor([0])
    dst = torch.tensor([1])

    with pytest.raises(ValueError):
        model(
            torch.randn(3, 5),
            src,
            dst
        )


# ==================================================
# 8. 反向传播与梯度一致性
# ==================================================

def test_gradient_consistency():

    n = 8
    heads = 3
    in_dim = 5
    out_dim = 4

    src = torch.randint(0, n, (30,))
    dst = torch.randint(0, n, (30,))

    graph = dgl.graph(
        (src, dst), num_nodes=n
    )

    manual, reference = create_models(
        in_dim, out_dim, heads
    )

    features = torch.randn(n, in_dim)

    x_manual = (
        features.clone().requires_grad_(True)
    )

    x_ref = (
        features.clone().requires_grad_(True)
    )

    out_manual, _ = manual(
        x_manual, src, dst
    )

    out_ref = reference(
        graph, x_ref
    )

    target = torch.randn_like(out_manual)

    loss_manual = (
        (out_manual - target) ** 2
    ).mean()

    loss_ref = (
        (out_ref - target) ** 2
    ).mean()

    loss_manual.backward()
    loss_ref.backward()

    pairs = [
        (
            "Input",
            x_manual.grad,
            x_ref.grad
        ),
        (
            "Linear weight",
            manual.linear.weight.grad,
            reference.fc.weight.grad
        ),
        (
            "Source attention",
            manual.attn_src.grad,
            reference.attn_l.grad.squeeze(0)
        ),
        (
            "Destination attention",
            manual.attn_dst.grad,
            reference.attn_r.grad.squeeze(0)
        )
    ]

    for name, actual, expected in pairs:

        assert actual is not None
        assert expected is not None

        assert torch.isfinite(actual).all()

        error = (
            actual - expected
        ).abs().max().item()

        print(
            f"{name} gradient max error: "
            f"{error:.8e}"
        )

        torch.testing.assert_close(
            actual,
            expected,
            atol=1e-6,
            rtol=1e-5
        )


# ==================================================
# 9. 去注意力消融验证
# ==================================================

def test_uniform_attention():

    model = MultiHeadGAT(
        in_features=1,
        out_features=1,
        num_heads=2,
        merge="none",
        use_attention=False
    )

    with torch.no_grad():
        model.linear.weight.fill_(1.0)

    features = torch.tensor([
        [1.0],
        [2.0],
        [3.0]
    ])

    src = torch.tensor([0, 1, 2])
    dst = torch.tensor([2, 2, 2])

    output, attention = model(
        features, src, dst
    )

    expected_attention = torch.full(
        (3, 2), 1.0 / 3.0
    )

    assert_close(
        attention, expected_attention
    )

    # 节点2均匀聚合三个邻居：
    # (1 + 2 + 3) / 3 = 2
    assert_close(
        output[2],
        torch.tensor([
            [2.0],
            [2.0]
        ])
    )

    assert model.attn_src is None
    assert model.attn_dst is None
