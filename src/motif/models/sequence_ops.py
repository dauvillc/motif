"""Helpers to flatten a SourceEmbeddingDict into a single merged sequence and back."""

from math import prod

import torch
from einops import rearrange
from torch import Tensor

from motif.datatypes import MultisourceTensor, SourceEmbedding, SourceEmbeddingDict, SourceIndex


def merge_sources(
    x: SourceEmbeddingDict,
) -> tuple[SourceEmbedding, list[int], list[tuple[SourceIndex, list[int]]]]:
    """Flatten and concatenate all source SourceEmbeddings into one sequence.

    Returns:
        merged: SourceEmbedding with tensors of shape (B, L_total, *).
        split_sizes: Number of tokens per source, used to split at exit.
        meta: List of (SourceIndex, spatial_shape) for reconstruction.
    """
    embeddings, coords_list, conds = [], [], []
    split_sizes: list[int] = []
    meta: list[tuple[SourceIndex, list[int]]] = []
    has_cond = any(v.conditioning is not None for v in x.values())

    for src, data in x.items():
        spatial_shape = list(data.embedding.shape[1:-1])
        L = prod(spatial_shape)
        embeddings.append(rearrange(data.embedding, "B ... D -> B (...) D"))
        coords_list.append(rearrange(data.coords, "B ... D -> B (...) D"))
        if has_cond:
            assert data.conditioning is not None, (
                f"Source {src} is missing conditioning while others have it"
            )
            conds.append(rearrange(data.conditioning, "B ... D -> B (...) D"))
        split_sizes.append(L)
        meta.append((src, spatial_shape))

    merged_emb = torch.cat(embeddings, dim=1)
    merged_coords = torch.cat(coords_list, dim=1)
    merged_cond = torch.cat(conds, dim=1) if has_cond else None

    return (
        SourceEmbedding(embedding=merged_emb, coords=merged_coords, conditioning=merged_cond),
        split_sizes,
        meta,
    )


def split_sources(
    merged_embedding: Tensor,
    split_sizes: list[int],
    meta: list[tuple[SourceIndex, list[int]]],
) -> MultisourceTensor:
    """Split a merged (B, L_total, dim) sequence back into per-source spatial tensors."""
    chunks: tuple[Tensor, ...] = torch.split(merged_embedding, split_sizes, dim=1)
    outputs: MultisourceTensor = {}
    for (src, spatial_shape), chunk in zip(meta, chunks):
        # chunk: (B, L_s, dim) → (B, *spatial_shape, dim)
        outputs[src] = chunk.view(chunk.shape[0], *spatial_shape, chunk.shape[-1])
    return outputs
