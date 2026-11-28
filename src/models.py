
import torch.nn as nn
import torch.nn.functional as F

from src.multihead_gat import MultiHeadGAT


class GATClassifier(nn.Module):
    """基于手动 GAT 实现的两层节点分类模型。"""

    def __init__(
        self,
        in_features,
        num_classes,
        hidden_dim=64,
        num_heads=8,
        dropout=0.6,
        use_attention=True
    ):
        super().__init__()

        if hidden_dim % num_heads != 0:
            raise ValueError(
                "Hidden dimension must be divisible "
                "by the number of heads."
            )

        head_dim = hidden_dim // num_heads

        # 第一层：多头注意力，拼接输出
        self.gat1 = MultiHeadGAT(
            in_features=in_features,
            out_features=head_dim,
            num_heads=num_heads,
            merge="concat",
            feat_drop=dropout,
            attn_drop=dropout,
            use_attention=use_attention
        )

        # 第二层：单头注意力，输出类别预测
        self.gat2 = MultiHeadGAT(
            in_features=hidden_dim,
            out_features=num_classes,
            num_heads=1,
            merge="mean",
            feat_drop=dropout,
            attn_drop=dropout,
            use_attention=use_attention
        )

    def forward(self, features, src, dst):

        # 第一层 GAT
        hidden, attention1 = self.gat1(
            features, src, dst
        )

        # ELU 激活
        hidden = F.elu(hidden)

        # 第二层 GAT
        logits, attention2 = self.gat2(
            hidden, src, dst
        )

        return logits, attention1, attention2
