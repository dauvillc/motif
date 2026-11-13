"""Implements a Perceiver-style backbone for multi-source geospatial data."""

from functools import partial
from typing import Callable, cast

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from motif.datatypes import MultisourceTensor, SourceEmbedding, SourceEmbeddingDict
from motif.models.acn import SequenceAdaptiveConditionalNormalization
from motif.models.perceiver.blocks import PerceiverDecoderBlock, PerceiverEncoderBlock
from motif.models.sequence_ops import merge_sources, split_sources
from motif.models.transformer.backbone import SequenceFeedForward
from motif.models.transformer.full_sequence_att import FullSequenceAttention


class PerceiverBackbone(nn.Module):
    """Perceiver-style backbone for multi-source geospatial data.

    All source tokens are flattened and concatenated into a single input sequence
    (B, L_total, dim). Three learned latent arrays mirror the three embedding
    streams: features (n_latents, dim), coordinates (n_latents, coords_dim) and
    conditioning (n_latents, cond_dim). The forward pass is:
      1. Encoder cross-attention: latents query the input sequence; the attention
         weights are computed once and reused to update the three latent streams;
      2. n_blocks DiT blocks (self-attention + feed-forward within adaptive
         normalization layers) applied to the latent sequence;
      3. Decoder cross-attention: the input sequence queries the latents.
    The output sequence is split back to the original per-source spatial shapes.

    Input/output contract is identical to MultisourceGeneralBackbone.
    """

    def __init__(
        self,
        n_blocks: int,
        dim: int,
        att_inner_dim: int,
        n_latents: int = 512,
        positional_encoding: str = "rpb",
        coords_dim: int | None = None,
        coords_inner_dim: int | None = None,
        cond_dim: int | None = None,
        num_heads: int = 8,
        mlp_inner_ratio: float = 2.0,
        dropout: float = 0.0,
        use_checkpointing: bool = False,
    ):
        """
        Args:
            n_blocks: Number of DiT blocks applied to the latent sequence.
            dim: Embedding dimension.
            att_inner_dim: Inner dimension for attention queries/keys/values.
            n_latents: Number of latent tokens in each latent array.
            positional_encoding: Only "rpb" (relative positional bias) is supported.
            coords_dim: Coordinate embedding dimension.
            coords_inner_dim: Projected coordinate dimension.
            cond_dim: Conditioning vector dimension. Defaults to dim.
            num_heads: Number of attention heads.
            mlp_inner_ratio: Expansion ratio for the feed-forward hidden layers.
            dropout: Dropout rate applied in attention and feed-forward layers.
            use_checkpointing: Use gradient checkpointing to save memory.
        """
        super().__init__()
        if positional_encoding != "rpb":
            raise ValueError(
                f"PerceiverBackbone only supports positional_encoding='rpb', "
                f"got {positional_encoding!r}"
            )
        assert coords_dim is not None and coords_inner_dim is not None, (
            "coords_dim and coords_inner_dim must be specified for relative positional bias"
        )
        cond_dim = cond_dim if cond_dim is not None else dim
        self.dim, self.cond_dim = dim, cond_dim

        self.latent_features = nn.Parameter(torch.empty(n_latents, dim))
        self.latent_coords = nn.Parameter(torch.empty(n_latents, coords_dim))
        self.latent_conditioning = nn.Parameter(torch.empty(n_latents, cond_dim))
        for latent in (self.latent_features, self.latent_coords, self.latent_conditioning):
            nn.init.trunc_normal_(latent, std=0.02)

        if use_checkpointing:
            self.ckpt = cast(
                Callable[..., SourceEmbedding],
                partial(checkpoint, use_reentrant=False),
            )
        else:
            self.ckpt = cast(Callable[..., SourceEmbedding], lambda fn, *args: fn(*args))

        self.encoder = PerceiverEncoderBlock(
            dim,
            att_inner_dim,
            coords_dim,
            coords_inner_dim,
            cond_dim,
            num_heads,
            mlp_inner_ratio=mlp_inner_ratio,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            block = nn.ModuleList(
                [
                    SequenceAdaptiveConditionalNormalization(
                        FullSequenceAttention(
                            dim,
                            att_inner_dim,
                            num_heads=num_heads,
                            positional_encoding=positional_encoding,
                            coords_dim=coords_dim,
                            coords_inner_dim=coords_inner_dim,
                            dropout=dropout,
                        ),
                        dim,
                        cond_dim,
                    ),
                    SequenceAdaptiveConditionalNormalization(
                        SequenceFeedForward(dim, inner_ratio=mlp_inner_ratio, dropout=dropout),
                        dim,
                        cond_dim,
                    ),
                ]
            )
            self.blocks.append(block)
        self.decoder = PerceiverDecoderBlock(
            dim,
            att_inner_dim,
            coords_dim,
            coords_inner_dim,
            cond_dim,
            num_heads,
            mlp_inner_ratio=mlp_inner_ratio,
            dropout=dropout,
        )

    def forward(self, x: SourceEmbeddingDict) -> MultisourceTensor:
        """
        Args:
            x: Dict {(source_name, index): SourceEmbedding} with embeddings of
                shape (B, h, w, dim).
        Returns:
            Dict {(source_name, index): Tensor} of shape (B, h, w, dim).
        """
        merged, split_sizes, meta = merge_sources(x)
        B = merged.embedding.shape[0]
        latents = SourceEmbedding(
            embedding=self.latent_features.unsqueeze(0).expand(B, -1, -1),
            coords=self.latent_coords.unsqueeze(0).expand(B, -1, -1),
            conditioning=(
                self.latent_conditioning.unsqueeze(0).expand(B, -1, -1)
                if merged.conditioning is not None
                else None
            ),
        )

        latents = self.ckpt(self.encoder, latents, merged)
        for block in self.blocks:
            for layer in cast(nn.ModuleList, block):
                latents = self.ckpt(layer, latents)
        out = self.ckpt(self.decoder, merged, latents)

        return split_sources(out.embedding, split_sizes, meta)
