from typing import Dict, List, Optional, Sequence, Tuple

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


def _joint_id_map(num_joints: int, original_joint_ids: Optional[Sequence[int]] = None) -> Dict[int, int]:
    ids = list(range(num_joints)) if original_joint_ids is None else [int(x) for x in original_joint_ids]
    return {orig: idx for idx, orig in enumerate(ids[:num_joints])}


def _build_body_adj(num_joints: int, original_joint_ids: Optional[Sequence[int]] = None) -> torch.Tensor:
    adj = torch.eye(num_joints, dtype=torch.float32)
    local = _joint_id_map(num_joints, original_joint_ids)
    body_edges = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (1, 5), (5, 6), (6, 7),
        (1, 8), (8, 9), (9, 10),
        (1, 11), (11, 12), (12, 13),
        (0, 14), (14, 16), (0, 15), (15, 17),
    ]
    for a, b in body_edges:
        if a in local and b in local:
            ia, ib = local[a], local[b]
            adj[ia, ib] = 1.0
            adj[ib, ia] = 1.0
    return adj


def _normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(adj.shape[0], dtype=adj.dtype, device=adj.device)
    a = adj + eye
    deg = a.sum(dim=1).clamp(min=1e-6)
    d_inv_sqrt = torch.pow(deg, -0.5)
    d_mat = torch.diag(d_inv_sqrt)
    return d_mat @ a @ d_mat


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
    def __init__(
        self,
        num_joints: int,
        in_channels: int,
        num_classes: int,
        hidden: int = 128,
        dropout: float = 0.2,
        original_joint_ids: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.register_buffer("adj", self._build_adj(num_joints, original_joint_ids), persistent=False)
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
    def _build_adj(num_joints: int, original_joint_ids: Optional[Sequence[int]] = None) -> torch.Tensor:
        adj = _build_body_adj(num_joints, original_joint_ids)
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


class AdaptiveGCNLayer(nn.Module):
    def __init__(
        self,
        num_joints: int,
        in_c: int,
        out_c: int,
        dropout: float = 0.2,
        original_joint_ids: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.theta = nn.Linear(in_c, out_c)
        self.register_buffer("adj_fixed", _normalize_adj(_build_body_adj(num_joints, original_joint_ids)), persistent=False)
        self.adj_learn = nn.Parameter(torch.zeros(num_joints, num_joints))
        self.bn = nn.BatchNorm2d(out_c)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C]
        x = self.theta(x)
        adj = self.adj_fixed.to(device=x.device)
        adj_learn = F.relu(self.adj_learn)
        adj_learn = _normalize_adj(adj_learn)
        adj_sum = adj + adj_learn
        x = torch.einsum("ij,btjc->btic", adj_sum, x)
        x = x.permute(0, 3, 1, 2)  # [B, C, T, J]
        x = self.bn(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = x.permute(0, 2, 3, 1)  # [B, T, J, C]
        return x


class MultiScaleTCN(nn.Module):
    def __init__(self, channels: int, stride: int = 1, dropout: float = 0.2) -> None:
        super().__init__()
        self.stride = stride
        split = torch.chunk(torch.arange(channels), 3)
        self.split_sizes = [len(s) for s in split]

        c1, c3, c7 = self.split_sizes
        self.conv1 = nn.Conv2d(c1, c1, kernel_size=(1, 1), stride=(stride, 1), padding=(0, 0))
        self.conv3 = nn.Conv2d(c3, c3, kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0))
        self.conv7 = nn.Conv2d(c7, c7, kernel_size=(7, 1), stride=(stride, 1), padding=(3, 0))

        self.bn = nn.BatchNorm2d(channels)
        self.dropout = nn.Dropout(dropout)
        self.residual = None
        if stride != 1:
            self.residual = nn.Conv2d(channels, channels, kernel_size=(1, 1), stride=(stride, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C]
        x = x.permute(0, 3, 1, 2)  # [B, C, T, J]
        residual = x
        c1, c3, c7 = self.split_sizes
        x1, x3, x7 = torch.split(x, [c1, c3, c7], dim=1)

        y1 = self.conv1(x1)
        y3 = self.conv3(x3)
        y7 = self.conv7(x7)
        y = torch.cat([y1, y3, y7], dim=1)

        y = self.bn(y)
        y = F.gelu(y)
        y = self.dropout(y)

        if self.residual is not None:
            residual = self.residual(residual)
        y = F.gelu(y + residual)
        y = y.permute(0, 2, 3, 1)  # [B, T, J, C]
        return y


class MSTGCNBlock(nn.Module):
    def __init__(
        self,
        num_joints: int,
        in_c: int,
        out_c: int,
        stride: int = 1,
        dropout: float = 0.2,
        original_joint_ids: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.gcn = AdaptiveGCNLayer(
            num_joints=num_joints,
            in_c=in_c,
            out_c=out_c,
            dropout=dropout,
            original_joint_ids=original_joint_ids,
        )
        self.tcn = MultiScaleTCN(channels=out_c, stride=stride, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gcn(x)
        x = self.tcn(x)
        return x


class MSTGCNClassifier(nn.Module):
    def __init__(
        self,
        num_joints: int,
        in_channels: int,
        num_classes: int,
        base_channels: int = 96,
        num_blocks: int = 4,
        dropout: float = 0.2,
        original_joint_ids: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_channels, base_channels)
        self.num_blocks = num_blocks

        blocks = []
        in_c = base_channels
        for i in range(num_blocks):
            out_c = in_c * 2
            blocks.append(
                MSTGCNBlock(
                    num_joints=num_joints,
                    in_c=in_c,
                    out_c=out_c,
                    stride=2,
                    dropout=dropout,
                    original_joint_ids=original_joint_ids,
                )
            )
            in_c = out_c
        self.blocks = nn.ModuleList(blocks)

        self.head = nn.Sequential(
            nn.Linear(in_c, in_c),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_c, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, T, J, C]
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)

        if mask is not None:
            # Downsample mask to match temporal stride (2^num_blocks).
            stride = 2 ** self.num_blocks
            mask_ds = mask[:, ::stride]
            if mask_ds.shape[1] != x.shape[1]:
                mask_ds = mask_ds[:, : x.shape[1]]
            pooled = _masked_mean(x, mask_ds, dim=1)
            pooled = pooled.mean(dim=1)
        else:
            pooled = x.mean(dim=1).mean(dim=1)
        return self.head(pooled)


class MambaTemporalBlock(nn.Module):
    """A lightweight Mamba-style temporal mixing block.

    This is a practical approximation for skeleton sequence modeling that keeps
    the same [B, T, D] interface as Transformer blocks.
    """

    def __init__(self, d_model: int, expand: int = 2, kernel_size: int = 5, dropout: float = 0.2) -> None:
        super().__init__()
        inner = int(d_model * expand)
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, inner * 2)
        self.dw_conv = nn.Conv1d(
            inner,
            inner,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=inner,
        )
        self.out_proj = nn.Linear(inner, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x_main, x_gate = self.in_proj(x).chunk(2, dim=-1)

        # Depth-wise temporal mixing over sequence axis.
        x_main = x_main.transpose(1, 2)  # [B, D, T]
        x_main = self.dw_conv(x_main)
        x_main = x_main.transpose(1, 2)  # [B, T, D]

        x = F.silu(x_main) * torch.sigmoid(x_gate)
        x = self.out_proj(x)
        x = self.dropout(x)
        return x + residual


class TSkelMambaClassifier(nn.Module):
    def __init__(
        self,
        num_joints: int,
        in_channels: int,
        num_classes: int,
        d_model: int = 256,
        num_layers: int = 6,
        expand: int = 2,
        kernel_size: int = 5,
        dropout: float = 0.2,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.frame_proj = nn.Linear(num_joints * in_channels, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                MambaTemporalBlock(
                    d_model=d_model,
                    expand=expand,
                    kernel_size=kernel_size,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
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
        x = self.frame_proj(x)

        if t > self.pos_embed.shape[1]:
            raise ValueError(f"Sequence length {t} exceeds max_len {self.pos_embed.shape[1]}")
        x = x + self.pos_embed[:, :t, :]

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        if mask is None:
            pooled = x.mean(dim=1)
        else:
            pooled = _masked_mean(x, mask, dim=1)
        return self.head(pooled)


def _temporal_delta(x: torch.Tensor) -> torch.Tensor:
    delta = torch.zeros_like(x)
    if x.shape[1] > 1:
        delta[:, 1:] = x[:, 1:] - x[:, :-1]
    return delta


def _temporal_smooth(x: torch.Tensor, kernel: str = "none") -> torch.Tensor:
    if kernel == "none" or x.shape[1] <= 2:
        return x
    if kernel != "tri3":
        raise ValueError(f"Unknown temporal smoothing kernel: {kernel}")
    left = torch.cat([x[:, :1], x[:, :-1]], dim=1)
    right = torch.cat([x[:, 1:], x[:, -1:]], dim=1)
    return 0.25 * left + 0.5 * x + 0.25 * right


def _joint_angle(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    ba = a - b
    bc = c - b
    denom = ba.norm(dim=-1).clamp(min=1e-6) * bc.norm(dim=-1).clamp(min=1e-6)
    cos = (ba * bc).sum(dim=-1) / denom
    return torch.acos(cos.clamp(-1.0 + 1e-5, 1.0 - 1e-5))


def _joint_or_zeros(x: torch.Tensor, idx: Optional[int]) -> torch.Tensor:
    if idx is None or idx >= x.shape[2]:
        return x.new_zeros(x.shape[0], x.shape[1], x.shape[-1])
    return x[:, :, idx]


def _dominant_arm_from_motion(
    coords: torch.Tensor,
    mask: Optional[torch.Tensor],
    right_wrist_idx: Optional[int] = 4,
    left_wrist_idx: Optional[int] = 7,
) -> torch.Tensor:
    velocity = _temporal_delta(coords)
    right_speed = _joint_or_zeros(velocity, right_wrist_idx).norm(dim=-1)
    left_speed = _joint_or_zeros(velocity, left_wrist_idx).norm(dim=-1)
    if mask is not None:
        right_speed = right_speed * mask
        left_speed = left_speed * mask
    return right_speed.sum(dim=1) >= left_speed.sum(dim=1)


class KinematicFeatureLifting(nn.Module):
    def __init__(
        self,
        num_joints: int,
        d_model: int,
        smooth_kernel: str = "none",
        original_joint_ids: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        parents = [-1, 0, 1, 2, 3, 1, 5, 6, 1, 8, 9, 1, 11, 12, 0, 0, 14, 15]
        local = _joint_id_map(num_joints, original_joint_ids)
        original_ids = list(range(num_joints)) if original_joint_ids is None else [int(x) for x in original_joint_ids[:num_joints]]
        self.parent_ids = []
        for orig in original_ids:
            parent_orig = parents[orig] if 0 <= orig < len(parents) else -1
            self.parent_ids.append(local.get(parent_orig, -1))
        self.smooth_kernel = smooth_kernel
        self.proj = nn.Linear(11, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coords = _temporal_smooth(x[..., :2], kernel=self.smooth_kernel)
        conf = x[..., 2:3]
        velocity = _temporal_delta(coords)
        acceleration = _temporal_delta(velocity)

        bone = torch.zeros_like(coords)
        for joint, parent in enumerate(self.parent_ids):
            if parent >= 0:
                bone[:, :, joint] = coords[:, :, joint] - coords[:, :, parent]

        speed = velocity.norm(dim=-1, keepdim=True)
        bone_len = bone.norm(dim=-1, keepdim=True)
        features = torch.cat([coords, conf, velocity, speed, acceleration, bone, bone_len], dim=-1)
        return self.proj(features)


class DominantArmGraphBlock(nn.Module):
    def __init__(
        self,
        num_joints: int,
        channels: int,
        dropout: float = 0.2,
        original_joint_ids: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.num_joints = num_joints
        self.theta = nn.Linear(channels, channels)
        self.joint_map = _joint_id_map(num_joints, original_joint_ids)
        self.register_buffer("adj_body", _normalize_adj(_build_body_adj(num_joints, original_joint_ids)), persistent=False)
        self.adj_learn = nn.Parameter(torch.zeros(num_joints, num_joints))
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.1))
        self.bn = nn.BatchNorm2d(channels)
        self.dropout = nn.Dropout(dropout)

    def _dominant_adj(self, dominant_right: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        batch = dominant_right.shape[0]
        adj = torch.zeros(batch, self.num_joints, self.num_joints, device=device, dtype=dtype)
        right_chain = [(4, 3), (3, 2), (2, 1), (2, 8), (2, 11)]
        left_chain = [(7, 6), (6, 5), (5, 1), (5, 8), (5, 11)]
        for batch_idx in range(batch):
            chain = right_chain if bool(dominant_right[batch_idx]) else left_chain
            for a, b in chain:
                if a in self.joint_map and b in self.joint_map:
                    ia, ib = self.joint_map[a], self.joint_map[b]
                    adj[batch_idx, ia, ib] = 1.0
                    adj[batch_idx, ib, ia] = 1.0
        eye = torch.eye(self.num_joints, device=device, dtype=dtype).unsqueeze(0)
        adj = adj + eye
        deg = adj.sum(dim=-1).clamp(min=1e-6)
        inv = torch.pow(deg, -0.5)
        return inv.unsqueeze(-1) * adj * inv.unsqueeze(-2)

    def forward(self, x: torch.Tensor, dominant_right: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.theta(x)

        body = self.adj_body.to(device=x.device, dtype=x.dtype).unsqueeze(0)
        learn = _normalize_adj(F.relu(self.adj_learn)).to(device=x.device, dtype=x.dtype).unsqueeze(0)
        dominant = self._dominant_adj(dominant_right, device=x.device, dtype=x.dtype)
        adj = body + self.alpha.clamp(min=0.0) * dominant + self.beta.clamp(min=0.0) * learn

        x = torch.einsum("bij,btjc->btic", adj, x)
        x = x.permute(0, 3, 1, 2)
        x = self.bn(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = x.permute(0, 2, 3, 1)
        return F.gelu(x + residual)


class PhaseAwareMTI(nn.Module):
    def __init__(
        self,
        channels: int,
        dropout: float = 0.2,
        center_prior_strength: float = 0.0,
        original_joint_ids: Optional[Sequence[int]] = None,
        num_joints: int = 18,
    ) -> None:
        super().__init__()
        self.center_prior_strength = float(center_prior_strength)
        self.joint_map = _joint_id_map(num_joints, original_joint_ids)
        self.phase_detector = nn.Sequential(
            nn.Linear(3, channels // 2),
            nn.GELU(),
            nn.Linear(channels // 2, 1),
        )
        self.phase_proj = nn.Linear(3, channels)
        self.temporal = MultiScaleTCN(channels=channels, stride=1, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        dominant_right: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, _, _ = coords.shape
        velocity = _temporal_delta(coords)

        right_wrist_speed = _joint_or_zeros(velocity, self.joint_map.get(4)).norm(dim=-1)
        left_wrist_speed = _joint_or_zeros(velocity, self.joint_map.get(7)).norm(dim=-1)
        right_elbow_speed = _joint_or_zeros(velocity, self.joint_map.get(3)).norm(dim=-1)
        left_elbow_speed = _joint_or_zeros(velocity, self.joint_map.get(6)).norm(dim=-1)
        right_angle = _joint_angle(
            _joint_or_zeros(coords, self.joint_map.get(2)),
            _joint_or_zeros(coords, self.joint_map.get(3)),
            _joint_or_zeros(coords, self.joint_map.get(4)),
        )
        left_angle = _joint_angle(
            _joint_or_zeros(coords, self.joint_map.get(5)),
            _joint_or_zeros(coords, self.joint_map.get(6)),
            _joint_or_zeros(coords, self.joint_map.get(7)),
        )

        selector = dominant_right[:, None]
        wrist_speed = torch.where(selector, right_wrist_speed, left_wrist_speed)
        elbow_speed = torch.where(selector, right_elbow_speed, left_elbow_speed)
        arm_angle = torch.where(selector, right_angle, left_angle)
        phase_input = torch.stack([wrist_speed, elbow_speed, arm_angle], dim=-1)

        logits = self.phase_detector(phase_input).squeeze(-1)
        if self.center_prior_strength > 0:
            time_pos = torch.linspace(0.0, 1.0, t, device=x.device, dtype=x.dtype).unsqueeze(0).expand(b, t)
            center_penalty = (time_pos - 0.5).pow(2)
            logits = logits - self.center_prior_strength * center_penalty
        if mask is not None:
            logits = logits.masked_fill(mask <= 0, -1e4)
        phase_prob = torch.softmax(logits, dim=1)

        time_pos = torch.linspace(0.0, 1.0, t, device=x.device, dtype=x.dtype).unsqueeze(0).expand(b, t)
        hit_time = (phase_prob * time_pos).sum(dim=1, keepdim=True)
        phase_feat = torch.stack([time_pos, time_pos - hit_time, (time_pos - hit_time).abs()], dim=-1)

        x = x + self.phase_proj(phase_feat).unsqueeze(2)
        x = self.temporal(x)
        return x, phase_prob


class FrequencyVelocityBranch(nn.Module):
    def __init__(
        self,
        d_model: int,
        dropout: float = 0.2,
        keep_bins: int = 12,
        original_joint_ids: Optional[Sequence[int]] = None,
        num_joints: int = 18,
    ) -> None:
        super().__init__()
        self.keep_bins = keep_bins
        joint_map = _joint_id_map(num_joints, original_joint_ids)
        self.key_ids = [joint_map[idx] for idx in [2, 3, 4, 5, 6, 7] if idx in joint_map]
        self.num_signals = max(1, len(self.key_ids))
        self.proj = nn.Sequential(
            nn.Linear(keep_bins * self.num_signals, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, coords: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        velocity = _temporal_delta(coords)
        if self.key_ids:
            signal = velocity[:, :, self.key_ids].norm(dim=-1)
        else:
            signal = velocity.new_zeros(velocity.shape[0], velocity.shape[1], self.num_signals)
        if mask is not None:
            signal = signal * mask.unsqueeze(-1)
        freq = torch.fft.rfft(signal, dim=1).abs()
        bins = min(self.keep_bins, freq.shape[1])
        freq = freq[:, :bins]
        if bins < self.keep_bins:
            pad = freq.new_zeros(freq.shape[0], self.keep_bins - bins, freq.shape[2])
            freq = torch.cat([freq, pad], dim=1)
        return self.proj(freq.reshape(freq.shape[0], -1))


def _time_shift(x: torch.Tensor, offset: int) -> torch.Tensor:
    if offset == 0 or x.shape[1] == 0:
        return x
    y = torch.empty_like(x)
    if offset > 0:
        y[:, :offset] = x[:, :1]
        y[:, offset:] = x[:, :-offset]
    else:
        step = -offset
        y[:, -step:] = x[:, -1:]
        y[:, :-step] = x[:, step:]
    return y


class WeakBidirectionalMambaScan(nn.Module):
    def __init__(
        self,
        d_model: int,
        expand: int = 2,
        kernel_size: int = 5,
        dropout: float = 0.2,
        gate_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fwd = MambaTemporalBlock(d_model=d_model, expand=expand, kernel_size=kernel_size, dropout=dropout)
        self.bwd = MambaTemporalBlock(d_model=d_model, expand=expand, kernel_size=kernel_size, dropout=dropout)
        self.scan_gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.norm(x)
        fwd = self.fwd(base)
        bwd = torch.flip(self.bwd(torch.flip(base, dims=[1])), dims=[1])
        mixed = 0.5 * (fwd + bwd)
        return x + self.scan_gate * (mixed - base)


class StrokeletEncoder(nn.Module):
    def __init__(self, in_features: int, d_model: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TTPAMambaV3StrokeletClassifier(nn.Module):
    """Strokelet kinematic Mamba for upper-body table-tennis actions."""

    def __init__(
        self,
        num_joints: int,
        in_channels: int,
        num_classes: int,
        d_model: int = 160,
        temporal_layers: int = 3,
        expand: int = 2,
        kernel_size: int = 5,
        dropout: float = 0.2,
        max_len: int = 512,
        scan_gate_init: float = 0.12,
        part_gate_init: float = 0.08,
        attention_gate_init: float = 0.05,
        tokenizer: str = "strokelet",
        use_dominant_arm: bool = True,
        use_velocity_features: bool = True,
        use_geometry_features: bool = True,
        use_micro_motion_features: bool = True,
        use_temporal_scan: bool = True,
        use_part_branch: bool = True,
        use_motion_attention: bool = False,
        original_joint_ids: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        if in_channels < 2:
            raise ValueError("TT-PAMamba-v3 requires at least x/y coordinates")
        if tokenizer not in {"strokelet", "raw_joint"}:
            raise ValueError("TT-PAMamba-v3 tokenizer must be 'strokelet' or 'raw_joint'")
        self.num_joints = num_joints
        self.in_channels = in_channels
        self.original_joint_ids = list(range(num_joints)) if original_joint_ids is None else [int(x) for x in original_joint_ids[:num_joints]]
        self.joint_map = _joint_id_map(num_joints, self.original_joint_ids)
        self.d_model = d_model
        self.tokenizer = tokenizer
        self.use_dominant_arm = bool(use_dominant_arm)
        self.use_velocity_features = bool(use_velocity_features)
        self.use_geometry_features = bool(use_geometry_features)
        self.use_micro_motion_features = bool(use_micro_motion_features)
        self.use_temporal_scan = bool(use_temporal_scan)
        self.use_part_branch = bool(use_part_branch)
        self.use_motion_attention = bool(use_motion_attention)

        if self.tokenizer == "raw_joint":
            self.token_dim = num_joints * in_channels
        else:
            self.token_dim = 9
            if self.use_velocity_features:
                self.token_dim += 5
            if self.use_geometry_features:
                self.token_dim += 2
            if self.use_micro_motion_features:
                self.token_dim += 8
        self.part_dim = 6

        self.strokelet_encoder = StrokeletEncoder(self.token_dim, d_model=d_model, dropout=dropout)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.strokelet_scans = nn.ModuleList(
            [
                WeakBidirectionalMambaScan(
                    d_model=d_model,
                    expand=expand,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    gate_init=scan_gate_init,
                )
                for _ in range(temporal_layers)
            ]
        )

        self.part_proj = nn.Sequential(
            nn.LayerNorm(self.part_dim),
            nn.Linear(self.part_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.part_scan = MambaTemporalBlock(d_model=d_model, expand=1, kernel_size=kernel_size, dropout=dropout)
        self.part_gate = nn.Parameter(torch.tensor(float(part_gate_init)))

        self.frame_gate = nn.Linear(d_model, 1)
        self.motion_attn = nn.Linear(d_model, 1)
        nn.init.zeros_(self.motion_attn.weight)
        nn.init.zeros_(self.motion_attn.bias)
        self.attention_gate = nn.Parameter(torch.tensor(float(attention_gate_init)))

        self.norm = nn.LayerNorm(d_model)
        self.part_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def _select_joint_pair(
        self,
        right: torch.Tensor,
        left: torch.Tensor,
        dominant_right: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_dominant_arm:
            return 0.5 * (right + left)
        selector = dominant_right[:, None, None]
        return torch.where(selector, right, left)

    def _select_scalar_pair(
        self,
        right: torch.Tensor,
        left: torch.Tensor,
        dominant_right: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_dominant_arm:
            return 0.5 * (right + left)
        return torch.where(dominant_right[:, None], right, left)

    def _mean_original_joints(self, x: torch.Tensor, ids: List[int]) -> torch.Tensor:
        valid_ids = [self.joint_map[idx] for idx in ids if idx in self.joint_map and self.joint_map[idx] < x.shape[2]]
        if not valid_ids:
            return x.new_zeros(x.shape[0], x.shape[1], x.shape[-1])
        return x[:, :, valid_ids].mean(dim=2)

    def _token_features(self, x: torch.Tensor, dominant_right: torch.Tensor) -> torch.Tensor:
        if self.tokenizer == "raw_joint":
            return x.reshape(x.shape[0], x.shape[1], self.num_joints * self.in_channels)
        return self._strokelet_features(x, dominant_right)

    def _strokelet_features(self, x: torch.Tensor, dominant_right: torch.Tensor) -> torch.Tensor:
        coords = x[..., :2]
        conf = x[..., 2:3] if x.shape[-1] > 2 else x.new_ones(x.shape[0], x.shape[1], x.shape[2], 1)
        velocity = _temporal_delta(coords)

        right_shoulder = _joint_or_zeros(coords, self.joint_map.get(2))
        right_elbow = _joint_or_zeros(coords, self.joint_map.get(3))
        right_wrist = _joint_or_zeros(coords, self.joint_map.get(4))
        left_shoulder = _joint_or_zeros(coords, self.joint_map.get(5))
        left_elbow = _joint_or_zeros(coords, self.joint_map.get(6))
        left_wrist = _joint_or_zeros(coords, self.joint_map.get(7))

        shoulder = self._select_joint_pair(right_shoulder, left_shoulder, dominant_right)
        elbow = self._select_joint_pair(right_elbow, left_elbow, dominant_right)
        wrist = self._select_joint_pair(right_wrist, left_wrist, dominant_right)
        wrist_vel = self._select_joint_pair(
            _joint_or_zeros(velocity, self.joint_map.get(4)),
            _joint_or_zeros(velocity, self.joint_map.get(7)),
            dominant_right,
        )
        elbow_vel = self._select_joint_pair(
            _joint_or_zeros(velocity, self.joint_map.get(3)),
            _joint_or_zeros(velocity, self.joint_map.get(6)),
            dominant_right,
        )

        torso = self._mean_original_joints(coords, [1, 2, 5, 8, 11])
        features = [
            wrist - shoulder,
            elbow - shoulder,
            shoulder - torso,
        ]

        if self.use_velocity_features:
            wrist_speed = wrist_vel.norm(dim=-1, keepdim=True)
            features += [
                wrist_vel,
                elbow_vel,
                _temporal_delta(wrist_speed),
            ]

        if self.use_geometry_features:
            wrist_prev = _time_shift(wrist, 1)
            wrist_next = _time_shift(wrist, -1)
            prev_vec = wrist - wrist_prev
            next_vec = wrist_next - wrist
            cross = prev_vec[..., :1] * next_vec[..., 1:2] - prev_vec[..., 1:2] * next_vec[..., :1]
            denom = prev_vec.norm(dim=-1, keepdim=True).clamp(min=1e-6) * next_vec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            curvature = cross / denom
            arm_angle = _joint_angle(shoulder, elbow, wrist).unsqueeze(-1)
            features += [
                _temporal_delta(arm_angle),
                curvature,
            ]

        if self.use_micro_motion_features:
            features += [
                _time_shift(wrist, -1) - _time_shift(wrist, 1),
                _time_shift(elbow, -1) - _time_shift(elbow, 1),
                _time_shift(wrist, -2) - _time_shift(wrist, 2),
                _time_shift(elbow, -2) - _time_shift(elbow, 2),
            ]

        right_conf = _joint_or_zeros(conf, self.joint_map.get(4)).squeeze(-1)
        left_conf = _joint_or_zeros(conf, self.joint_map.get(7)).squeeze(-1)
        wrist_conf = self._select_scalar_pair(right_conf, left_conf, dominant_right).unsqueeze(-1)
        right_elbow_conf = _joint_or_zeros(conf, self.joint_map.get(3)).squeeze(-1)
        left_elbow_conf = _joint_or_zeros(conf, self.joint_map.get(6)).squeeze(-1)
        elbow_conf = self._select_scalar_pair(right_elbow_conf, left_elbow_conf, dominant_right).unsqueeze(-1)
        right_shoulder_conf = _joint_or_zeros(conf, self.joint_map.get(2)).squeeze(-1)
        left_shoulder_conf = _joint_or_zeros(conf, self.joint_map.get(5)).squeeze(-1)
        shoulder_conf = self._select_scalar_pair(right_shoulder_conf, left_shoulder_conf, dominant_right).unsqueeze(-1)
        features += [wrist_conf, elbow_conf, shoulder_conf]

        return torch.cat(features, dim=-1)

    def _part_motion_tokens(self, x: torch.Tensor, dominant_right: torch.Tensor) -> torch.Tensor:
        coords = x[..., :2]
        conf = x[..., 2:3] if x.shape[-1] > 2 else x.new_ones(x.shape[0], x.shape[1], x.shape[2], 1)
        velocity = _temporal_delta(coords)

        def part(ids: List[int]) -> torch.Tensor:
            pos = self._mean_original_joints(coords, ids)
            vel = self._mean_original_joints(velocity, ids)
            c = self._mean_original_joints(conf, ids)
            speed = vel.norm(dim=-1, keepdim=True)
            return torch.cat([pos, vel, speed, c], dim=-1)

        right_arm = part([2, 3, 4])
        left_arm = part([5, 6, 7])
        torso = part([1, 2, 5, 8, 11])
        shoulders = part([2, 5])
        dominant = self._select_joint_pair(right_arm, left_arm, dominant_right)
        return torch.stack([dominant, right_arm, left_arm, torso, shoulders], dim=2)

    def _gated_mean_pool(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        gate = torch.sigmoid(self.frame_gate(x))
        if mask is not None:
            gate = gate * mask.unsqueeze(-1).to(dtype=x.dtype)
        den = gate.sum(dim=1).clamp(min=1e-6)
        return (x * gate).sum(dim=1) / den

    def _motion_attention_pool(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        scores = self.motion_attn(x).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask <= 0, -1e4)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (x * weights).sum(dim=1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        coords = x[..., :2]
        dominant_right = _dominant_arm_from_motion(
            coords,
            mask,
            right_wrist_idx=self.joint_map.get(4),
            left_wrist_idx=self.joint_map.get(7),
        )

        token_features = self._token_features(x, dominant_right)
        token = self.strokelet_encoder(token_features)
        if token.shape[1] > self.pos_embed.shape[1]:
            raise ValueError(f"Sequence length {token.shape[1]} exceeds max_len {self.pos_embed.shape[1]}")
        token = token + self.pos_embed[:, : token.shape[1], :]
        if self.use_temporal_scan:
            for block in self.strokelet_scans:
                token = block(token)
        token = self.norm(token)

        main_pool = self._gated_mean_pool(token, mask)
        if self.use_motion_attention:
            attn_pool = self._motion_attention_pool(token, mask)
            pooled = main_pool + self.attention_gate * (attn_pool - main_pool)
        else:
            pooled = main_pool

        if self.use_part_branch:
            part_tokens = self._part_motion_tokens(x, dominant_right)
            b, t, p, _ = part_tokens.shape
            part_seq = self.part_proj(part_tokens).permute(0, 2, 1, 3).reshape(b * p, t, self.d_model)
            part_seq = self.part_scan(part_seq)
            part_seq = part_seq.reshape(b, p, t, self.d_model).permute(0, 2, 1, 3)
            part_frame = part_seq.mean(dim=2)
            part_pool = self.part_norm(self._gated_mean_pool(part_frame, mask))
            pooled = pooled + self.part_gate * part_pool

        return self.head(pooled)


class TTPAMambaClassifier(nn.Module):
    def __init__(
        self,
        num_joints: int,
        in_channels: int,
        num_classes: int,
        d_model: int = 192,
        spatial_layers: int = 2,
        temporal_layers: int = 3,
        expand: int = 2,
        kernel_size: int = 5,
        dropout: float = 0.2,
        use_kinematic: bool = True,
        use_dominant_graph: bool = True,
        use_phase_mti: bool = True,
        use_part_mamba: bool = True,
        use_frequency: bool = True,
        fusion: str = "concat",
        kinematic_smooth: str = "none",
        kinematic_residual: bool = False,
        kinematic_gate_init: float = 1.0,
        graph_residual_gate: bool = False,
        graph_gate_init: float = 1.0,
        phase_center_prior: float = 0.0,
        original_joint_ids: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        if in_channels < 2:
            raise ValueError("TT-PAMamba requires at least x/y coordinates")
        if fusion not in {"concat", "gated"}:
            raise ValueError("TT-PAMamba fusion must be 'concat' or 'gated'")
        self.num_joints = num_joints
        self.original_joint_ids = list(range(num_joints)) if original_joint_ids is None else [int(x) for x in original_joint_ids[:num_joints]]
        self.joint_map = _joint_id_map(num_joints, self.original_joint_ids)
        self.use_kinematic = bool(use_kinematic)
        self.use_dominant_graph = bool(use_dominant_graph)
        self.use_phase_mti = bool(use_phase_mti)
        self.use_part_mamba = bool(use_part_mamba)
        self.use_frequency = bool(use_frequency)
        self.fusion = fusion
        self.kinematic_residual = bool(kinematic_residual)
        self.graph_residual_gate = bool(graph_residual_gate)
        self.last_phase_attention: Optional[torch.Tensor] = None

        if self.use_kinematic and self.kinematic_residual:
            self.base_lifter = nn.Linear(in_channels, d_model)
            self.lifter = KinematicFeatureLifting(
                num_joints=num_joints,
                d_model=d_model,
                smooth_kernel=kinematic_smooth,
                original_joint_ids=self.original_joint_ids,
            )
            self.kinematic_gate = nn.Parameter(torch.tensor(float(kinematic_gate_init)))
        else:
            self.base_lifter = None
            self.kinematic_gate = None
            self.lifter = (
                KinematicFeatureLifting(
                    num_joints=num_joints,
                    d_model=d_model,
                    smooth_kernel=kinematic_smooth,
                    original_joint_ids=self.original_joint_ids,
                )
                if self.use_kinematic
                else nn.Linear(in_channels, d_model)
            )
        self.spatial_blocks = nn.ModuleList(
            [
                DominantArmGraphBlock(
                    num_joints=num_joints,
                    channels=d_model,
                    dropout=dropout,
                    original_joint_ids=self.original_joint_ids,
                )
                for _ in range(spatial_layers)
            ]
        )
        if self.graph_residual_gate:
            self.graph_gate = nn.Parameter(torch.tensor(float(graph_gate_init)))
        else:
            self.graph_gate = None
        self.phase_mti = PhaseAwareMTI(
            channels=d_model,
            dropout=dropout,
            center_prior_strength=phase_center_prior,
            original_joint_ids=self.original_joint_ids,
            num_joints=num_joints,
        )
        self.joint_blocks = nn.ModuleList(
            [
                MambaTemporalBlock(d_model=d_model, expand=expand, kernel_size=kernel_size, dropout=dropout)
                for _ in range(temporal_layers)
            ]
        )
        self.part_blocks = nn.ModuleList(
            [
                MambaTemporalBlock(d_model=d_model, expand=expand, kernel_size=kernel_size, dropout=dropout)
                for _ in range(max(1, temporal_layers // 2))
            ]
        )
        self.freq_branch = FrequencyVelocityBranch(
            d_model=d_model,
            dropout=dropout,
            original_joint_ids=self.original_joint_ids,
            num_joints=num_joints,
        )
        self.norm = nn.LayerNorm(d_model)
        self.freq_norm = nn.LayerNorm(d_model)
        if self.fusion == "gated":
            self.fusion_gate = nn.Linear(d_model * 3, 3)
            head_in = d_model
        else:
            self.fusion_gate = None
            head_in = d_model * 3
        self.head = nn.Sequential(nn.Linear(head_in, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def _mean_original_joints(self, x: torch.Tensor, ids: List[int]) -> torch.Tensor:
        valid_ids = [self.joint_map[idx] for idx in ids if idx in self.joint_map and self.joint_map[idx] < x.shape[2]]
        if not valid_ids:
            return x.new_zeros(x.shape[0], x.shape[1], x.shape[-1])
        return x[:, :, valid_ids].mean(dim=2)

    def _part_tokens(self, x: torch.Tensor, dominant_right: torch.Tensor) -> torch.Tensor:
        right_arm = self._mean_original_joints(x, [2, 3, 4])
        left_arm = self._mean_original_joints(x, [5, 6, 7])
        torso = self._mean_original_joints(x, [1, 2, 5, 8, 11])
        whole = x.mean(dim=2)
        dominant = torch.where(dominant_right[:, None, None], right_arm, left_arm)
        return torch.stack([dominant, torso, right_arm, left_arm, whole], dim=2)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        coords = x[..., :2]
        dominant_right = _dominant_arm_from_motion(
            coords,
            mask,
            right_wrist_idx=self.joint_map.get(4),
            left_wrist_idx=self.joint_map.get(7),
        )

        if self.use_kinematic and self.kinematic_residual:
            x = self.base_lifter(x) + self.kinematic_gate * self.lifter(x)
        else:
            x = self.lifter(x)
        if self.use_dominant_graph:
            for block in self.spatial_blocks:
                graph_out = block(x, dominant_right)
                if self.graph_residual_gate:
                    x = x + self.graph_gate * (graph_out - x)
                else:
                    x = graph_out
        if self.use_phase_mti:
            x, phase_attention = self.phase_mti(x, coords=coords, dominant_right=dominant_right, mask=mask)
            self.last_phase_attention = phase_attention.detach()
        else:
            self.last_phase_attention = None

        b, t, j, d = x.shape
        joint_seq = x.permute(0, 2, 1, 3).reshape(b * j, t, d)
        for block in self.joint_blocks:
            joint_seq = block(joint_seq)
        joint_seq = joint_seq.reshape(b, j, t, d).permute(0, 2, 1, 3)

        joint_frame = joint_seq.mean(dim=2)
        if mask is None:
            joint_pooled = joint_frame.mean(dim=1)
        else:
            joint_pooled = _masked_mean(joint_frame, mask, dim=1)

        if self.use_part_mamba:
            part_tokens = self._part_tokens(joint_seq, dominant_right)
            _, _, p, _ = part_tokens.shape
            part_seq = part_tokens.permute(0, 2, 1, 3).reshape(b * p, t, d)
            for block in self.part_blocks:
                part_seq = block(part_seq)
            part_seq = part_seq.reshape(b, p, t, d).permute(0, 2, 1, 3)
            part_frame = part_seq.mean(dim=2)
            if mask is None:
                part_pooled = part_frame.mean(dim=1)
            else:
                part_pooled = _masked_mean(part_frame, mask, dim=1)
        else:
            part_pooled = torch.zeros_like(joint_pooled)

        if self.use_frequency:
            freq_pooled = self.freq_branch(coords, mask)
        else:
            freq_pooled = torch.zeros_like(joint_pooled)

        joint_feat = self.norm(joint_pooled)
        part_feat = self.norm(part_pooled)
        freq_feat = self.freq_norm(freq_pooled)
        fused_concat = torch.cat([joint_feat, part_feat, freq_feat], dim=-1)
        if self.fusion == "gated":
            gate = torch.softmax(self.fusion_gate(fused_concat), dim=-1).unsqueeze(-1)
            stacked = torch.stack([joint_feat, part_feat, freq_feat], dim=1)
            fused = (gate * stacked).sum(dim=1)
        else:
            fused = fused_concat
        return self.head(fused)


def build_model(name: str, num_joints: int, in_channels: int, num_classes: int, kwargs: Optional[Dict] = None) -> nn.Module:
    kwargs = kwargs or {}
    original_joint_ids = kwargs.pop("original_joint_ids", None)
    key = name.lower()
    if key == "tcn":
        return DilatedTCNClassifier(num_joints=num_joints, in_channels=in_channels, num_classes=num_classes, **kwargs)
    if key == "stgcn":
        return STGCNClassifier(
            num_joints=num_joints,
            in_channels=in_channels,
            num_classes=num_classes,
            original_joint_ids=original_joint_ids,
            **kwargs,
        )
    if key in {"mstgcn", "mst-gcn"}:
        return MSTGCNClassifier(
            num_joints=num_joints,
            in_channels=in_channels,
            num_classes=num_classes,
            original_joint_ids=original_joint_ids,
            **kwargs,
        )
    if key in {"transformer", "skeleton-transformer", "stformer"}:
        return SkeletonTransformerClassifier(
            num_joints=num_joints,
            in_channels=in_channels,
            num_classes=num_classes,
            **kwargs,
        )
    if key in {"tskel_mamba", "tskel-mamba", "mamba", "skeleton-mamba"}:
        return TSkelMambaClassifier(
            num_joints=num_joints,
            in_channels=in_channels,
            num_classes=num_classes,
            **kwargs,
        )
    if key in {"tt_pamamba", "tt-pamamba", "ttpamamba"}:
        return TTPAMambaClassifier(
            num_joints=num_joints,
            in_channels=in_channels,
            num_classes=num_classes,
            original_joint_ids=original_joint_ids,
            **kwargs,
        )
    if key in {"tt_pamamba_v3", "tt-pamamba-v3", "ttpamamba-v3", "strokelet"}:
        return TTPAMambaV3StrokeletClassifier(
            num_joints=num_joints,
            in_channels=in_channels,
            num_classes=num_classes,
            original_joint_ids=original_joint_ids,
            **kwargs,
        )
    raise ValueError(f"Unknown model name: {name}")


def list_models() -> Dict[str, str]:
    return {
        "tcn": "Dilated residual temporal convolution baseline",
        "stgcn": "Spatial-temporal graph convolution network",
        "mstgcn": "Multi-scale spatiotemporal graph convolution network",
        "transformer": "Skeleton Transformer encoder",
        "tskel_mamba": "TSkel-Mamba style temporal state-space sequence model",
        "tt_pamamba": "Table Tennis Phase-Aware Skeleton Mamba",
        "tt_pamamba_v3": "TT-PAMamba-v3 Strokelet Kinematic Mamba",
    }
