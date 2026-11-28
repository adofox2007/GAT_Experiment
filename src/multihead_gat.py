
import torch
import torch.nn as nn
import torch.nn.functional as F


def multihead_softmax(scores, dst, num_nodes):
    """
    按目标节点和注意力头分别执行 Softmax。

    scores: [E, K]
    dst:    [E]
    return: [E, K]
    """

    num_heads = scores.shape[1]

    dst_index = dst.unsqueeze(-1).expand(
        -1, num_heads
    )

    # 计算每个目标节点、每个头的最大分数
    max_scores = scores.new_full(
        (num_nodes, num_heads),
        float("-inf")
    )

    max_scores.scatter_reduce_(
        0,
        dst_index,
        scores.detach(),
        reduce="amax",
        include_self=True
    )

    # 数值稳定的指数计算
    exp_scores = torch.exp(
        scores - max_scores[dst]
    )

    # 按目标节点计算指数和
    denominators = scores.new_zeros(
        (num_nodes, num_heads)
    )

    denominators = denominators.index_add(
        0, dst, exp_scores
    )

    # 各注意力头独立归一化
    attention = exp_scores / denominators[dst]

    return attention


class MultiHeadGAT(nn.Module):
    """基于 PyTorch 基础运算的多头 GAT。"""

    def __init__(
        self,
        in_features,
        out_features,
        num_heads=1,
        merge="concat",
        feat_drop=0.0,
        attn_drop=0.0,
        negative_slope=0.2,
        use_attention=True
    ):
        super().__init__()

        if min(in_features, out_features, num_heads) <= 0:
            raise ValueError(
                "Feature dimensions and head count "
                "must be positive."
            )

        if merge not in ("concat", "mean", "none"):
            raise ValueError(
                "merge must be concat, mean or none."
            )

        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.merge = merge
        self.negative_slope = negative_slope
        self.use_attention = use_attention

        # 多头线性特征变换
        self.linear = nn.Linear(
            in_features,
            num_heads * out_features,
            bias=False
        )

        # 可学习注意力参数
        if use_attention:
            self.attn_src = nn.Parameter(
                torch.empty(num_heads, out_features)
            )

            self.attn_dst = nn.Parameter(
                torch.empty(num_heads, out_features)
            )
        else:
            self.register_parameter("attn_src", None)
            self.register_parameter("attn_dst", None)

        self.feature_dropout = nn.Dropout(feat_drop)

        self.attention_dropout = nn.Dropout(attn_drop)

        self.reset_parameters()

    def reset_parameters(self):
        """初始化模型参数。"""

        nn.init.xavier_uniform_(self.linear.weight)

        if self.use_attention:
            nn.init.xavier_uniform_(self.attn_src)
            nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, features, src, dst):
        """执行 GAT 前向计算。"""

        # 1. 检查节点特征
        if not isinstance(features, torch.Tensor):
            raise TypeError(
                "Features must be a tensor."
            )

        if features.ndim != 2:
            raise ValueError(
                "Features must be a 2D tensor."
            )

        if features.shape[1] != self.in_features:
            raise ValueError(
                "Invalid input feature dimension."
            )

        if not features.is_floating_point():
            raise TypeError(
                "Features must be floating-point."
            )

        num_nodes = features.shape[0]

        # 2. 检查边索引
        for name, index in (
            ("src", src),
            ("dst", dst)
        ):
            if not isinstance(index, torch.Tensor):
                raise TypeError(
                    f"{name} must be a tensor."
                )

            if index.ndim != 1:
                raise ValueError(
                    f"{name} must be one-dimensional."
                )

            if index.dtype not in (
                torch.int32,
                torch.int64
            ):
                raise TypeError(
                    f"{name} must contain integer indices."
                )

            if index.device != features.device:
                raise ValueError(
                    "Indices and features must "
                    "be on the same device."
                )

            if index.numel() > 0:
                if (
                    index.min().item() < 0
                    or index.max().item() >= num_nodes
                ):
                    raise ValueError(
                        f"{name} index out of range."
                    )

        if src.numel() != dst.numel():
            raise ValueError(
                "src and dst must have equal length."
            )

        src = src.long()
        dst = dst.long()

        # 3. 输入特征 Dropout
        features = self.feature_dropout(features)

        # 4. 多头线性变换
        # [N, F_in] -> [N, K, F_out]
        z = self.linear(features).reshape(
            num_nodes,
            self.num_heads,
            self.out_features
        )

        # 5. 计算注意力权重
        if self.use_attention:

            src_scores = (
                z * self.attn_src
            ).sum(dim=-1)

            dst_scores = (
                z * self.attn_dst
            ).sum(dim=-1)

            scores = (
                src_scores[src] + dst_scores[dst]
            )

            scores = F.leaky_relu(
                scores,
                negative_slope=self.negative_slope
            )

            attention = multihead_softmax(
                scores, dst, num_nodes
            )

        else:
            # 去注意力消融：均匀邻域权重
            degree = z.new_zeros(num_nodes)

            degree = degree.index_add(
                0,
                dst,
                z.new_ones(dst.numel())
            )

            attention = (
                degree[dst]
                .clamp_min(1)
                .reciprocal()
                .unsqueeze(-1)
                .expand(-1, self.num_heads)
            )

        # 6. 注意力 Dropout
        dropped_attention = self.attention_dropout(
            attention
        )

        # 7. 加权消息
        # [E, K, F_out]
        messages = (
            dropped_attention.unsqueeze(-1)
            * z[src]
        )

        # 8. 按目标节点聚合
        # [N, K, F_out]
        output = z.new_zeros(
            (
                num_nodes,
                self.num_heads,
                self.out_features
            )
        )

        output = output.index_add(
            0, dst, messages
        )

        # 9. 多头聚合
        if self.merge == "concat":
            output = output.reshape(
                num_nodes,
                self.num_heads * self.out_features
            )

        elif self.merge == "mean":
            output = output.mean(dim=1)

        # merge="none" 保留三维输出

        # 返回 Dropout 前的注意力权重
        return output, attention
