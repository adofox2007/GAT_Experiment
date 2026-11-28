
import torch
import torch.nn as nn
import torch.nn.functional as F


def neighborhood_softmax(scores, dst, num_nodes):
    """对每个目标节点的所有入边执行 Softmax。"""

    # 1. 计算每个目标节点的最大注意力分数
    max_scores = scores.new_full(
        (num_nodes,), float("-inf")
    )

    max_scores.scatter_reduce_(
        0,
        dst,
        scores.detach(),
        reduce="amax",
        include_self=True
    )

    # 2. 减去最大值，防止指数溢出
    exp_scores = torch.exp(
        scores - max_scores[dst]
    )

    # 3. 计算每个目标节点的指数和
    denominators = scores.new_zeros(num_nodes)

    denominators = denominators.index_add(
        0, dst, exp_scores
    )

    # 4. 计算归一化注意力权重
    attention = exp_scores / denominators[dst]

    return attention


class ManualGAT(nn.Module):
    """基于 PyTorch 基础运算的单头 GAT。"""

    def __init__(self, in_features, out_features):
        super().__init__()

        self.linear = nn.Linear(
            in_features,
            out_features,
            bias=False
        )

        self.attn_src = nn.Parameter(
            torch.empty(out_features)
        )

        self.attn_dst = nn.Parameter(
            torch.empty(out_features)
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear.weight)

        nn.init.xavier_uniform_(
            self.attn_src.unsqueeze(0)
        )

        nn.init.xavier_uniform_(
            self.attn_dst.unsqueeze(0)
        )

    def forward(self, features, src, dst):
        num_nodes = features.shape[0]

        # 1. 节点特征线性变换
        z = self.linear(features)

        # 2. 计算源节点和目标节点的注意力分数
        src_scores = (z[src] * self.attn_src).sum(dim=-1)
        dst_scores = (z[dst] * self.attn_dst).sum(dim=-1)

        scores = src_scores + dst_scores

        # 3. LeakyReLU
        scores = F.leaky_relu(
            scores,
            negative_slope=0.2
        )

        # 4. 邻域 Softmax
        attention = neighborhood_softmax(
            scores, dst, num_nodes
        )

        # 5. 计算加权消息
        messages = attention.unsqueeze(-1) * z[src]

        # 6. 按目标节点聚合
        output = z.new_zeros(
            num_nodes,
            z.shape[1]
        )

        output = output.index_add(
            0, dst, messages
        )

        return output, attention
