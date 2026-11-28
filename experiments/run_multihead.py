
import torch
import dgl
from dgl.nn import GATConv

from src.multihead_gat import MultiHeadGAT


torch.manual_seed(20261128)
torch.set_num_threads(1)
torch.set_printoptions(
    precision=8,
    sci_mode=False
)


# 1. 构建实验图
src = torch.tensor([0, 1, 0, 1, 2])
dst = torch.tensor([2, 2, 0, 1, 2])

features = torch.tensor([
    [1.0],
    [2.0],
    [3.0]
])

graph = dgl.graph(
    (src, dst),
    num_nodes=3
)


# 2. 创建手动双头 GAT
manual = MultiHeadGAT(
    in_features=1,
    out_features=1,
    num_heads=2,
    merge="none",
    feat_drop=0.0,
    attn_drop=0.0
)


# 3. 创建 DGL 双头参考实现
reference = GATConv(
    in_feats=1,
    out_feats=1,
    num_heads=2,
    feat_drop=0.0,
    attn_drop=0.0,
    negative_slope=0.2,
    residual=False,
    bias=False,
    allow_zero_in_degree=True
)


# 4. 设置两个头的固定参数
with torch.no_grad():

    # Head 1: W=1
    # Head 2: W=2
    manual.linear.weight.copy_(
        torch.tensor([
            [1.0],
            [2.0]
        ])
    )

    # 两个头采用不同的注意力参数
    manual.attn_src.copy_(
        torch.tensor([
            [1.0],
            [-0.5]
        ])
    )

    manual.attn_dst.zero_()

    # 将手动实现参数同步给 DGL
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


# 5. 多头前向计算
with torch.no_grad():

    manual_output, manual_attention = manual(
        features, src, dst
    )

    dgl_output, dgl_attention = reference(
        graph,
        features,
        get_attention=True
    )

dgl_attention = dgl_attention.squeeze(-1)


# 6. 输出实验信息
print("=" * 60)
print("Multi-Head GAT Experiment")
print("=" * 60)

print("\nNumber of heads:", manual.num_heads)

print("\nManual GAT output:")
print(manual_output)

print("\nDGL GAT output:")
print(dgl_output)

print("\nRaw output shape:")
print(manual_output.shape)


# 7. 对比每条边、每个头的注意力
print("\nAttention comparison:")

for i in range(len(src)):
    print(
        f"Edge {src[i].item()} -> {dst[i].item()}"
    )

    print(
        "  Manual:",
        manual_attention[i].tolist()
    )

    print(
        "  DGL:   ",
        dgl_attention[i].tolist()
    )


# 8. 检查各头的邻域 Softmax
attention_sum = torch.zeros(3, 2)

attention_sum = attention_sum.index_add(
    0,
    dst,
    manual_attention
)

print("\nAttention sums [N, K]:")
print(attention_sum)


# 9. 计算数值误差
output_error = (
    manual_output - dgl_output
).abs().max().item()

attention_error = (
    manual_attention - dgl_attention
).abs().max().item()

print("\nMaximum output error:", output_error)
print("Maximum attention error:", attention_error)


# 10. 验证 concat 和 mean
with torch.no_grad():

    manual.merge = "concat"

    concat_output, _ = manual(
        features, src, dst
    )

    manual.merge = "mean"

    mean_output, _ = manual(
        features, src, dst
    )

print("\nConcat output:")
print(concat_output)
print("Concat shape:", concat_output.shape)

print("\nMean output:")
print(mean_output)
print("Mean shape:", mean_output.shape)


# 11. 独立理论计算
# 节点2三个入边对应的源特征
source_features = torch.tensor([
    1.0, 2.0, 3.0
])

# Head 1 的理论注意力
expected_alpha_1 = torch.softmax(
    torch.tensor([1.0, 2.0, 3.0]),
    dim=0
)

# Head 2 经过 LeakyReLU 后的理论分数
expected_alpha_2 = torch.softmax(
    torch.tensor([-0.2, -0.4, -0.6]),
    dim=0
)

expected_head_1 = (
    expected_alpha_1 * source_features
).sum()

expected_head_2 = (
    expected_alpha_2 * source_features * 2
).sum()

expected = torch.stack([
    expected_head_1,
    expected_head_2
])

print("\nTheoretical output of node 2:")
print(expected)


# 12. 验证所有结果
assert manual_output.shape == (3, 2, 1)
assert manual_attention.shape == (5, 2)

assert concat_output.shape == (3, 2)
assert mean_output.shape == (3, 1)

assert torch.allclose(
    manual_output,
    dgl_output,
    atol=1e-6,
    rtol=1e-5
)

assert torch.allclose(
    manual_attention,
    dgl_attention,
    atol=1e-6,
    rtol=1e-5
)

assert torch.allclose(
    attention_sum,
    torch.ones(3, 2),
    atol=1e-6
)

assert torch.allclose(
    concat_output,
    manual_output.reshape(3, 2),
    atol=1e-6
)

assert torch.allclose(
    mean_output,
    manual_output.mean(dim=1),
    atol=1e-6
)

assert torch.allclose(
    manual_output[2, :, 0],
    expected,
    atol=1e-6,
    rtol=1e-5
)

assert torch.isfinite(manual_output).all()
assert torch.isfinite(manual_attention).all()

print("\nAll multi-head GAT checks passed.")
