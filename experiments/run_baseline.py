
import torch
import dgl
from dgl.nn import GATConv


# 1. 设置实验环境
torch.manual_seed(20261128)
torch.set_num_threads(1)
torch.set_printoptions(precision=8, sci_mode=False)


# 2. 构建图结构
src = torch.tensor([0, 1, 0, 1, 2])
dst = torch.tensor([2, 2, 0, 1, 2])

graph = dgl.graph((src, dst), num_nodes=3)


# 3. 定义输入节点特征
features = torch.tensor([
    [1.0],
    [2.0],
    [3.0]
])


# 4. 创建 DGL GAT 参考模型
gat = GATConv(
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


# 5. 设置固定模型参数
with torch.no_grad():
    gat.fc.weight.fill_(1.0)
    gat.attn_l.fill_(1.0)
    gat.attn_r.fill_(0.0)


# 6. 执行前向计算并获取注意力
gat.eval()

with torch.no_grad():
    output, attention = gat(
        graph,
        features,
        get_attention=True
    )


# 7. 输出实验基本信息
print("=" * 60)
print("DGL GAT Baseline Experiment")
print("=" * 60)

print("\nNode count:", graph.num_nodes())
print("Edge count:", graph.num_edges())

print("\nInput features:")
print(features)
print("Input shape:", features.shape)

print("\nAttention weights:")

edge_src, edge_dst = graph.edges()

for i in range(graph.num_edges()):
    print(
        f"Edge {edge_src[i].item()} -> "
        f"{edge_dst[i].item()}: "
        f"{attention[i, 0, 0].item():.8f}"
    )


# 8. 检查邻域注意力权重之和
attention_sum = torch.zeros(graph.num_nodes())

attention_sum.index_add_(
    0,
    edge_dst,
    attention[:, 0, 0]
)

print("\nAttention sum for each node:")
print(attention_sum)

assert torch.allclose(
    attention_sum,
    torch.ones_like(attention_sum),
    atol=1e-6
)


# 9. 输出节点特征
print("\nGAT output:")
print(output.squeeze(1))

print("Original output shape:", output.shape)


# 10. 与理论结果进行对照
expected = torch.tensor([
    [1.0],
    [2.0],
    [2.57521038]
])

actual = output.squeeze(1)

max_error = (
    actual - expected
).abs().max().item()

print("\nExpected output:")
print(expected)

print("\nMaximum absolute error:", max_error)

assert torch.allclose(
    actual,
    expected,
    atol=1e-6,
    rtol=1e-5
)

print("\nAll baseline checks passed.")
