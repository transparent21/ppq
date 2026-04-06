from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    # x: [..., T, ...], mask: [B, T]
    while mask.dim() < x.dim():
        mask = mask.unsqueeze(-1)
    mask = mask.to(dtype=x.dtype)
    num = (x * mask).sum(dim=dim)
    den = mask.sum(dim=dim).clamp(min=1e-6)
    return num / den


class ResidualTCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.gelu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.dropout(out)
        return F.gelu(out + residual)


class DilatedTCNClassifier(nn.Module):
    def __init__(self, num_joints: int, in_channels: int, num_classes: int, width: int = 192, dropout: float = 0.2):
        super().__init__()
        feat_dim = num_joints * in_channels
        self.input_proj = nn.Conv1d(feat_dim, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                ResidualTCNBlock(width, dilation=1, dropout=dropout),
                ResidualTCNBlock(width, dilation=2, dropout=dropout),
                ResidualTCNBlock(width, dilation=4, dropout=dropout),
                ResidualTCNBlock(width, dilation=8, dropout=dropout),
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, T, J, C]
        b, t, j, c = x.shape
        x = x.reshape(b, t, j * c).transpose(1, 2)  # [B, F, T]
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = x.transpose(1, 2)  # [B, T, W]

        if mask is None:
            pooled = x.mean(dim=1)
        else:
            pooled = _masked_mean(x, mask, dim=1)
        return self.head(pooled)


class STGCNBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, temporal_kernel: int = 3, dropout: float = 0.2):
        super().__init__()
        pad = temporal_kernel // 2
        self.theta = nn.Linear(in_c, out_c)
        self.temporal = nn.Conv2d(out_c, out_c, kernel_size=(temporal_kernel, 1), padding=(pad, 0))
        self.bn = nn.BatchNorm2d(out_c)
        self.dropout = nn.Dropout(dropout)
        self.residual = None
        if in_c != out_c:
            self.residual = nn.Linear(in_c, out_c)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C]
        residual = x
        x = self.theta(x)  # [B, T, J, C2]
        x = torch.einsum("ij,btjc->btic", adj, x)

        x = x.permute(0, 3, 1, 2)  # [B, C2, T, J]
        x = self.temporal(x)
        x = self.bn(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = x.permute(0, 2, 3, 1)  # [B, T, J, C2]

        if self.residual is not None:
            residual = self.residual(residual)
        return F.gelu(x + residual)


class STGCNClassifier(nn.Module):
    def __init__(self, num_joints: int, in_channels: int, num_classes: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("adj", self._build_adj(num_joints), persistent=False)
        self.blocks = nn.ModuleList(
            [
                STGCNBlock(in_channels, hidden // 2, temporal_kernel=5, dropout=dropout),
                STGCNBlock(hidden // 2, hidden, temporal_kernel=5, dropout=dropout),
                STGCNBlock(hidden, hidden, temporal_kernel=3, dropout=dropout),
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    @staticmethod
    def _build_adj(num_joints: int) -> torch.Tensor:
        adj = torch.eye(num_joints, dtype=torch.float32)
        body_edges = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (1, 5), (5, 6), (6, 7),
            (1, 8), (8, 9), (9, 10),
            (1, 11), (11, 12), (12, 13),
            (0, 14), (14, 16), (0, 15), (15, 17),
        ]
        for a, b in body_edges:
            if a < num_joints and b < num_joints:
                adj[a, b] = 1.0
                adj[b, a] = 1.0
        deg = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
        return adj / deg

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        adj = self.adj.to(device=x.device)
        for block in self.blocks:
            x = block(x, adj)

        if mask is not None:
            # masked average over time then average joints
            x = _masked_mean(x, mask, dim=1)  # [B, J, C]
            x = x.mean(dim=1)                 # [B, C]
        else:
            x = x.mean(dim=1).mean(dim=1)
        return self.head(x)


class SkeletonTransformerClassifier(nn.Module):
    def __init__(
        self,
        num_joints: int,
        in_channels: int,
        num_classes: int,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.2,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(num_joints * in_channels, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, T, J, C]
        b, t, j, c = x.shape
        x = x.reshape(b, t, j * c)
        x = self.in_proj(x)

        if t > self.pos_embed.shape[1]:
            raise ValueError(f"Sequence length {t} exceeds max_len {self.pos_embed.shape[1]}")
        x = x + self.pos_embed[:, :t, :]

        key_padding_mask = None
        if mask is not None:
            key_padding_mask = mask <= 0

        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)

        if mask is None:
            pooled = x.mean(dim=1)
        else:
            pooled = _masked_mean(x, mask, dim=1)
        return self.head(pooled)


def build_model(name: str, num_joints: int, in_channels: int, num_classes: int, kwargs: Optional[Dict] = None) -> nn.Module:
    kwargs = kwargs or {}
    key = name.lower()
    if key == "tcn":
        return DilatedTCNClassifier(num_joints=num_joints, in_channels=in_channels, num_classes=num_classes, **kwargs)
    if key == "stgcn":
        return STGCNClassifier(num_joints=num_joints, in_channels=in_channels, num_classes=num_classes, **kwargs)
    if key in {"transformer", "skeleton-transformer", "stformer"}:
        return SkeletonTransformerClassifier(
            num_joints=num_joints,
            in_channels=in_channels,
            num_classes=num_classes,
            **kwargs,
        )
    raise ValueError(f"Unknown model name: {name}")


def list_models() -> Dict[str, str]:
    return {
        "tcn": "Dilated residual temporal convolution baseline",
        "stgcn": "Spatial-temporal graph convolution network",
        "transformer": "Skeleton Transformer encoder",
    }
