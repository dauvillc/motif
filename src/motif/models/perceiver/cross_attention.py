"""Cross-attention between two sequences, with attention weights shared across streams."""

from typing import Sequence

import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor

from motif.datatypes import SourceEmbedding
from motif.models.flash_attention import SpatiotemporalFlashAttention
from motif.models.motif.small_layers import RMSNorm


def pack_value_streams(streams: Sequence[Tensor], num_heads: int) -> Tensor:
    """Concatenate value streams along the per-head channel dimension.

    SpatiotemporalFlashAttention splits channels head-major ("(H d)"), so a naive
    concatenation along the last dim would mix streams across heads. Instead, each
    stream is split into heads first, concatenated within each head, and merged back,
    so that the per-head attention weights apply to every stream identically.

    Args:
        streams: Tensors of shape (B, S, dim_i), each dim_i divisible by num_heads.
        num_heads: Number of attention heads.
    Returns:
        Tensor of shape (B, S, sum(dim_i)) laid out head-major over the concatenated
            per-head channels.
    """
    per_head = [rearrange(s, "B S (H d) -> B H S d", H=num_heads) for s in streams]
    return rearrange(torch.cat(per_head, dim=-1), "B H S d -> B S (H d)")


def unpack_value_streams(
    packed: Tensor, num_heads: int, stream_dims: Sequence[int]
) -> list[Tensor]:
    """Inverse of pack_value_streams, applied to the attention output.

    Args:
        packed: Tensor of shape (B, L, sum(stream_dims)) as produced by attending
            over packed value streams.
        num_heads: Number of attention heads.
        stream_dims: Full (all-heads) dimension of each stream.
    Returns:
        List of tensors of shape (B, L, dim_i).
    """
    per_head = rearrange(packed, "B L (H d) -> B H L d", H=num_heads)
    chunks = torch.split(per_head, [d // num_heads for d in stream_dims], dim=-1)
    return [rearrange(c, "B H L d -> B L (H d)") for c in chunks]


class MultiStreamCrossAttention(nn.Module):
    """Cross-attention from a query sequence to a key/value sequence.

    Attention weights are computed once from the features and coordinates of both
    sequences (feature score + alpha * coordinate score, as in the rest of motif),
    then optionally reused to aggregate the key/value sequence's coordinates and
    conditioning in addition to its features.
    """

    def __init__(
        self,
        dim: int,
        inner_dim: int,
        coords_dim: int,
        coords_inner_dim: int,
        num_heads: int,
        cond_dim: int | None = None,
        update_coords: bool = False,
        update_conditioning: bool = False,
        dropout: float = 0.0,
    ):
        """
        Args:
            dim: Feature dimension of both sequences.
            inner_dim: Inner dimension for feature queries/keys/values.
            coords_dim: Coordinate embedding dimension.
            coords_inner_dim: Projected coordinate dimension.
            num_heads: Number of attention heads.
            cond_dim: Conditioning dimension (required if update_conditioning).
            update_coords: Also aggregate the key/value coordinates with the
                shared attention weights.
            update_conditioning: Also aggregate the key/value conditioning with the
                shared attention weights.
            dropout: Dropout rate applied in attention and after output projections.
        """
        super().__init__()
        self.num_heads = num_heads
        self.inner_dim = inner_dim
        self.coords_inner_dim = coords_inner_dim
        self.cond_dim = cond_dim
        self.update_coords = update_coords
        self.update_conditioning = update_conditioning
        self.dropout_rate = dropout

        self.f_q_proj = nn.Sequential(nn.Linear(dim, inner_dim), RMSNorm(inner_dim))
        self.f_k_proj = nn.Sequential(nn.Linear(dim, inner_dim), RMSNorm(inner_dim))
        self.c_q_proj = nn.Sequential(
            nn.Linear(coords_dim, coords_inner_dim), RMSNorm(coords_inner_dim)
        )
        self.c_k_proj = nn.Sequential(
            nn.Linear(coords_dim, coords_inner_dim), RMSNorm(coords_inner_dim)
        )

        self.f_v_proj = nn.Linear(dim, inner_dim)
        self.f_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

        if update_coords:
            self.c_v_proj = nn.Linear(coords_dim, coords_inner_dim)
            self.c_out = nn.Sequential(nn.Linear(coords_inner_dim, coords_dim), nn.Dropout(dropout))
        if update_conditioning:
            if cond_dim is None:
                raise ValueError("cond_dim must be specified when update_conditioning is True")
            if cond_dim % num_heads != 0:
                raise ValueError(
                    f"cond_dim must be divisible by num_heads, got {cond_dim} and {num_heads}"
                )
            self.cond_v_proj = nn.Linear(cond_dim, cond_dim)
            self.cond_out = nn.Sequential(nn.Linear(cond_dim, cond_dim), nn.Dropout(dropout))

        self.attention = SpatiotemporalFlashAttention(inner_dim, coords_inner_dim, num_heads)

    def forward(
        self, query: SourceEmbedding, kv: SourceEmbedding
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """
        Args:
            query: SourceEmbedding with embedding (B, L, dim) and coords (B, L, coords_dim).
            kv: SourceEmbedding with embedding (B, S, dim), coords (B, S, coords_dim)
                and optionally conditioning (B, S, cond_dim).
        Returns:
            Tuple (features, coords, conditioning) of aggregated updates for the query
                sequence: (B, L, dim), (B, L, coords_dim) or None, (B, L, cond_dim) or None.
        """
        qf = self.f_q_proj(query.embedding)
        kf = self.f_k_proj(kv.embedding)
        qc = self.c_q_proj(query.coords)
        kc = self.c_k_proj(kv.coords)
        dropout = self.dropout_rate if self.training else 0.0

        streams, stream_dims = [self.f_v_proj(kv.embedding)], [self.inner_dim]
        if self.update_coords:
            streams.append(self.c_v_proj(kv.coords))
            stream_dims.append(self.coords_inner_dim)
        aggregate_cond = self.update_conditioning and kv.conditioning is not None
        if aggregate_cond:
            streams.append(self.cond_v_proj(kv.conditioning))
            stream_dims.append(self.cond_dim)

        if len(streams) == 1:
            out = self.attention(qf, kf, qc, kc, streams[0], dropout=dropout)
            return self.f_out(out), None, None

        packed = pack_value_streams(streams, self.num_heads)
        att = self.attention(qf, kf, qc, kc, packed, dropout=dropout)
        parts = unpack_value_streams(att, self.num_heads, stream_dims)

        features = self.f_out(parts[0])
        coords = self.c_out(parts[1]) if self.update_coords else None
        conditioning = self.cond_out(parts[-1]) if aggregate_cond else None
        return features, coords, conditioning
