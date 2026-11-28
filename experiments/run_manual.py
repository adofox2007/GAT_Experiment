
import torch
import dgl
from dgl.nn import GATConv

from src.manual_gat import ManualGAT


torch.manual_seed(20261128)
torch.set_num_threads(1)
torch.set_printoptions(precision=8, sci_mode=False)


# 1. 使用与参考基线完全相同的图
src = torch.tensor([0, 1, 0, 1, 2])
dst = torch.tensor([2, 2, 0, 1, 2])

features = torch.tensor([
    [1.0],
    [2.0],
    [3.0]
])

graph = dgl.graph((src, dst), num_nodes=3)


# 2. 创建手动 GAT
manual = ManualGAT(
    in_features=1,
    out_features=1
)


# 3. 创建 DGL 参考 GAT
reference = GATConv(
    in_feats=1,
    out_feats=1,
    num_heads=1,
    feat_drop=0.0,
    attn_drop=0.0,
    negative_slope=0.2,
    residual=False,
    bias=False,
    allow_zero_in_degree=True
)


# 4. 设置相同参数
with torch.no_grad():
    manual.linear.weight.fill_(1.0)
    manual.attn_src.fill_(1.0)
    manual.attn_dst.fill_(0.0)

    reference.fc.weight.fill_(1.0)
    reference.attn_l.fill_(1.0)
    reference.attn_r.fill_(0.0)


# 5. 执行前向计算
manual.eval()
reference.eval()

with torch.no_grad():
    manual_output, manual_attention = manual(
        features, src, dst
    )

    dgl_output, dgl_attention = reference(
        graph,
        features,
        get_attention=True
    )

dgl_output = dgl_output.squeeze(1)
dgl_attention = dgl_attention[:, 0, 0]


# 6. 打印实验结果
print("=" * 60)
print("Manual GAT vs DGL GAT")
print("=" * 60)

print("\nManual GAT output:")
print(manual_output)

print("\nDGL GAT output:")
print(dgl_output)

print("\nAttention comparison:")

for i in range(len(src)):
    print(
        f"Edge {src[i].item()} -> {dst[i].item()}: "
        f"Manual={manual_attention[i].item():.8f}, "
        f"DGL={dgl_attention[i].item():.8f}"
    )


# 7. 验证注意力权重之和
attention_sum = torch.zeros(3).index_add(
    0, dst, manual_attention
)

print("\nAttention sums:")
print(attention_sum)


# 8. 计算误差
output_error = (
    manual_output - dgl_output
).abs().max().item()

attention_error = (
    manual_attention - dgl_attention
).abs().max().item()

print("\nMaximum output error:", output_error)
print("Maximum attention error:", attention_error)


# 9. 正确性断言
expected = torch.tensor([
    [1.0],
    [2.0],
    [2.57521038]
])

assert torch.allclose(
    manual_output, expected, atol=1e-6, rtol=1e-5
)

assert torch.allclose(
    manual_output, dgl_output, atol=1e-6, rtol=1e-5
)

assert torch.allclose(
    manual_attention, dgl_attention, atol=1e-6, rtol=1e-5
)

assert torch.allclose(
    attention_sum, torch.ones(3), atol=1e-6
)

assert torch.isfinite(manual_output).all()
assert torch.isfinite(manual_attention).all()

print("\nAll manual GAT checks passed.")
