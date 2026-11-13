"""Perceiver encoder and decoder cross-attention blocks (adaLN + MLP)."""

from typing import cast

import torch.nn as nn
from torch import Tensor

from motif.datatypes import SourceEmbedding
from motif.models.acn import SequenceAdaptiveConditionalNormalization
from motif.models.perceiver.cross_attention import MultiStreamCrossAttention
from motif.models.transformer.backbone import SequenceFeedForward


class PerceiverEncoderBlock(nn.Module):
    """Updates the latent arrays by cross-attending to the merged input sequence.

    The latent features are the queries; attention weights are computed once and
    reused to aggregate the input features, coordinates and conditioning, updating
    the three latent streams. The feature update follows the DiT adaLN convention
    (modulated by the latent conditioning, gated residual); the coordinate and
    conditioning updates are plain residuals so that sample-dependent information
    (e.g. the flow-matching timestep) reaches the latents from initialization.
    A feed-forward layer on the latent features follows.
    """

    def __init__(
        self,
        dim: int,
        att_inner_dim: int,
        coords_dim: int,
        coords_inner_dim: int,
        cond_dim: int,
        num_heads: int,
        mlp_inner_ratio: float = 2.0,
        dropout: float = 0.0,
    ):
        """
        Args:
            dim: Feature dimension.
            att_inner_dim: Inner dimension for feature queries/keys/values.
            coords_dim: Coordinate embedding dimension.
            coords_inner_dim: Projected coordinate dimension.
            cond_dim: Conditioning dimension.
            num_heads: Number of attention heads.
            mlp_inner_ratio: Expansion ratio for the feed-forward hidden layer.
            dropout: Dropout rate.
        """
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.cond_proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim * 3))
        nn.init.zeros_(cast(Tensor, self.cond_proj[1].weight))
        nn.init.zeros_(cast(Tensor, self.cond_proj[1].bias))

        self.cross_att = MultiStreamCrossAttention(
            dim,
            att_inner_dim,
            coords_dim,
            coords_inner_dim,
            num_heads,
            cond_dim=cond_dim,
            update_coords=True,
            update_conditioning=True,
            dropout=dropout,
        )
        self.cond_norm = nn.LayerNorm(cond_dim)
        self.mlp = SequenceAdaptiveConditionalNormalization(
            SequenceFeedForward(dim, inner_ratio=mlp_inner_ratio, dropout=dropout), dim, cond_dim
        )

    def forward(self, latents: SourceEmbedding, inputs: SourceEmbedding) -> SourceEmbedding:
        """
        Args:
            latents: SourceEmbedding of the latent arrays, shapes (B, N, *).
            inputs: Merged input sequence, shapes (B, L_total, *).
        Returns:
            SourceEmbedding with the three latent streams updated, shapes (B, N, *).
        """
        skip = latents.embedding
        x = self.norm(skip)
        gate: Tensor | None = None
        if latents.conditioning is not None:
            shift, scale, gate = self.cond_proj(latents.conditioning).chunk(3, dim=-1)
            x = x * (scale + 1) + shift

        f_upd, c_upd, cond_upd = self.cross_att(
            SourceEmbedding(embedding=x, coords=latents.coords, conditioning=latents.conditioning),
            inputs,
        )

        features = f_upd * gate + skip if gate is not None else f_upd + skip
        coords = latents.coords + c_upd
        if latents.conditioning is not None and cond_upd is not None:
            # Re-normalize so downstream adaLN layers receive conditioning at the same
            # scale as the embedding stage's LayerNorm output.
            conditioning = self.cond_norm(latents.conditioning + cond_upd)
        else:
            conditioning = latents.conditioning

        return self.mlp(
            SourceEmbedding(embedding=features, coords=coords, conditioning=conditioning)
        )


class PerceiverDecoderBlock(nn.Module):
    """Updates the merged input sequence by cross-attending to the latent arrays.

    The input features are the queries (and carry the residual skip); keys combine
    the latent features and coordinates, values are the latent features. The update
    follows the DiT adaLN convention, modulated by the input conditioning, and is
    followed by a feed-forward layer.
    """

    def __init__(
        self,
        dim: int,
        att_inner_dim: int,
        coords_dim: int,
        coords_inner_dim: int,
        cond_dim: int,
        num_heads: int,
        mlp_inner_ratio: float = 2.0,
        dropout: float = 0.0,
    ):
        """
        Args:
            dim: Feature dimension.
            att_inner_dim: Inner dimension for feature queries/keys/values.
            coords_dim: Coordinate embedding dimension.
            coords_inner_dim: Projected coordinate dimension.
            cond_dim: Conditioning dimension.
            num_heads: Number of attention heads.
            mlp_inner_ratio: Expansion ratio for the feed-forward hidden layer.
            dropout: Dropout rate.
        """
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.cond_proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim * 3))
        nn.init.zeros_(cast(Tensor, self.cond_proj[1].weight))
        nn.init.zeros_(cast(Tensor, self.cond_proj[1].bias))

        self.cross_att = MultiStreamCrossAttention(
            dim,
            att_inner_dim,
            coords_dim,
            coords_inner_dim,
            num_heads,
            update_coords=False,
            update_conditioning=False,
            dropout=dropout,
        )
        self.mlp = SequenceAdaptiveConditionalNormalization(
            SequenceFeedForward(dim, inner_ratio=mlp_inner_ratio, dropout=dropout), dim, cond_dim
        )

    def forward(self, queries: SourceEmbedding, latents: SourceEmbedding) -> SourceEmbedding:
        """
        Args:
            queries: Merged input sequence, shapes (B, L_total, *).
            latents: SourceEmbedding of the latent arrays, shapes (B, N, *).
        Returns:
            SourceEmbedding with updated features, shapes (B, L_total, *).
        """
        skip = queries.embedding
        x = self.norm(skip)
        gate: Tensor | None = None
        if queries.conditioning is not None:
            shift, scale, gate = self.cond_proj(queries.conditioning).chunk(3, dim=-1)
            x = x * (scale + 1) + shift

        f_upd, _, _ = self.cross_att(
            SourceEmbedding(embedding=x, coords=queries.coords, conditioning=queries.conditioning),
            latents,
        )

        features = f_upd * gate + skip if gate is not None else f_upd + skip
        return self.mlp(
            SourceEmbedding(
                embedding=features, coords=queries.coords, conditioning=queries.conditioning
            )
        )
