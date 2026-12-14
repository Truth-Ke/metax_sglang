"""Candidate blocks of the two-level indexer: a source keeps whole blocks of
``block_size`` compressed positions, its newest block always, and a consumer
selects among them. Block counts, block keys, the block top-k (JIT / torch), and
the torch top-k among chosen blocks."""

from typing import Optional, Union

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.srt.environ import envs

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

from .candidate_table import CANDIDATE_BLOCK_SIZE
from .topk import plan_topk_v2, topk_transform_paged_v2
from .utils import make_name


@triton.jit
def _candidate_row_lens_kernel(
    LENS,
    NBLOCKS,
    VALID,
    ROWS,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    mask = rows < ROWS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # LENS is the previous kernel's output
    length = tl.load(LENS + rows, mask, 0).to(tl.int32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    nblocks = (length + (BLOCK - 1)) // BLOCK
    kept = tl.minimum(nblocks, TOPK)
    # the kept blocks laid out back to back, the newest one possibly partial
    valid = BLOCK * (kept - 1) + (length - 1) % BLOCK + 1
    valid = tl.where(length > 0, valid, 0)
    tl.store(NBLOCKS + rows, nblocks, mask)
    tl.store(VALID + rows, valid, mask)


def candidate_row_lens(
    seq_lens: torch.Tensor, topk_blocks: int, block_size: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: its number of blocks ``ceil(seq_len / block_size)`` and the
    length of its sparse logits row once the ``min(topk_blocks, blocks)`` kept
    blocks are laid out back to back (the newest block possibly partial):
    ``block_size * (kept - 1) + (seq_len - 1) % block_size + 1``. Both int32
    ``[rows]``; a zero-length row gets 0 for both."""
    assert seq_lens.dim() == 1 and seq_lens.is_contiguous()
    rows = seq_lens.numel()
    nblocks = torch.empty(rows, dtype=torch.int32, device=seq_lens.device)
    valid = torch.empty_like(nblocks)
    tile = 256
    use_pdl = is_arch_support_pdl()
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _candidate_row_lens_kernel[(triton.cdiv(rows, tile),)](
        seq_lens,
        nblocks,
        valid,
        rows,
        topk_blocks,
        block_size,
        tile,
        use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return nblocks, valid


@cache_once
def _jit_block_amax_module(in_dtype: torch.dtype, out_dtype: torch.dtype):
    args = make_cpp_args(is_arch_support_pdl(), in_dtype, out_dtype)
    return load_jit(
        make_name("block_amax"),
        *args,
        cuda_files=["deepseek_v4/block_amax.cuh"],
        cuda_wrappers=[("amax8_varlen", f"BlockAmaxKernel<{args}>::amax8_varlen")],
    )


def amax8_varlen(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    topk: int = 0,
    *,
    max_seqlen: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Level-one keys of the two-level indexer: ``out[b, i]`` is the max of
    ``scores[b, 8 i : 8 i + 8]`` for ``i < ceil(seq_lens[b] / 8)``, the last of
    them ``+inf`` (the newest block is always selected), nothing written past
    that count. Rows with at most ``topk`` blocks are skipped (every block is
    selected anyway); ``topk=0`` never skips. ``out`` is allocated as
    ``[rows, ceil(max_seqlen / 8)]`` when not given, ``max_seqlen`` defaulting to
    the width of ``scores``; every ``seq_lens[b]`` must fit in ``8 * out.shape[1]``.
    ``scores`` and ``out`` are each fp32 or bf16 (``out`` defaults to fp32), the
    rows of ``scores`` aligned to a block of 8 (stride a multiple of 8). Returns
    ``out``.
    """
    if out is None:
        num_tokens, max_len = scores.shape
        if max_seqlen == 0:
            max_seqlen = max_len
        out = scores.new_empty(num_tokens, (max_seqlen + 7) // 8, dtype=torch.float32)
    module = _jit_block_amax_module(scores.dtype, out.dtype)
    module.amax8_varlen(scores, seq_lens, out, topk)
    return out


def amax_topk_blocks(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    nblocks: torch.Tensor,
    topk_blocks: int,
    max_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Per row the ``topk_blocks`` blocks of 8 positions with the largest block
    maximum among its first ``seq_lens[b]`` positions, the newest block always
    included: block ids in no particular order, ``-1`` past the row's count.
    ``nblocks`` is ``ceil(seq_lens / 8)`` as int32."""
    rows = logits.shape[0]
    block = CANDIDATE_BLOCK_SIZE
    if max_seq_len is None:
        max_seq_len = logits.shape[1]
    # NOTE: plan cannot be the previous kernel of topk_transform_paged_v2
    plan = plan_topk_v2(nblocks)
    # block maxima, the newest block +inf; the top-k reads each row up to nblocks
    # only, so nothing past a row's keys is initialised (v2 needs stride % 4 == 0)
    keys = logits.new_empty(
        rows, -(-max_seq_len // (4 * block)) * 4, dtype=torch.float32
    )
    amax8_varlen(logits, seq_lens, out=keys)
    blocks = torch.empty(rows, topk_blocks, dtype=torch.int32, device=logits.device)
    topk_transform_paged_v2(keys, nblocks, None, blocks, 1, plan)
    return blocks


def candidate_block_mask(
    blocks: torch.Tensor, width: int, block_size: int
) -> torch.Tensor:
    """Materialize a source's block IDs once for Hopper paged-score consumers."""
    num_blocks = (width + block_size - 1) // block_size
    keep = torch.zeros(
        (*blocks.shape[:-1], num_blocks + 1), dtype=torch.bool, device=blocks.device
    )
    keep.scatter_(-1, blocks.to(torch.int64).masked_fill(blocks < 0, num_blocks), True)
    return keep[..., :num_blocks].repeat_interleave(block_size, dim=-1)[..., :width]


@triton.jit
def _candidate_maxima_kernel(
    SCORES,
    LENS,
    OUT,
    WIDTH: tl.constexpr,
    NBLOCKS: tl.constexpr,
    SCORE_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    blocks = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offsets = tl.arange(0, BLOCK_SIZE)
    columns = blocks[:, None] * BLOCK_SIZE + offsets[None, :]
    length = tl.load(LENS + row * LENS_STRIDE)
    values = tl.load(
        SCORES + row.to(tl.int64) * SCORE_ROW + columns,
        mask=(columns < WIDTH) & (columns < length),
        other=-float("inf"),
    )
    maxima = tl.max(values, axis=1)
    maxima = tl.where(blocks == (length - 1) // BLOCK_SIZE, float("inf"), maxima)
    # Empty rows have no newest block (Triton // truncates negative integers).
    maxima = tl.where(length > 0, maxima, -float("inf"))
    tl.store(OUT + row.to(tl.int64) * NBLOCKS + blocks, maxima, blocks < NBLOCKS)


@triton.jit
def _publish_candidate_keep_kernel(
    INDICES,
    VALUES,
    IDS,
    KEEP,
    K: tl.constexpr,
    NBLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    idx = tl.load(INDICES + row * K + col, col < K, other=0)
    value = tl.load(VALUES + row * K + col, col < K, other=-float("inf"))
    valid = (col < K) & (value > -float("inf"))
    tl.store(IDS + row * K + col, tl.where(valid, idx, -1).to(tl.int32), col < K)
    tl.store(KEEP + row * NBLOCKS + idx, True, valid)


@triton.jit
def _keep_from_ids_kernel(
    IDS,
    KEEP,
    K: tl.constexpr,
    NBLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    idx = tl.load(IDS + row * K + col, col < K, other=-1)
    tl.store(KEEP + row * NBLOCKS + idx, True, (col < K) & (idx >= 0))


def _select_candidate_block_mask_torch(
    scores: torch.Tensor, lens: torch.Tensor, topk_blocks: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The deployed torch block top-k (reference / flag-off path)."""
    assert scores.ndim == 2 and scores.stride(1) == 1
    assert block_size > 0 and (block_size & (block_size - 1)) == 0
    rows, width = scores.shape
    nblocks = triton.cdiv(width, block_size)
    maxima = scores.new_empty((rows, nblocks))
    if rows and nblocks:
        _candidate_maxima_kernel[(rows, triton.cdiv(nblocks, 128))](
            scores,
            lens,
            maxima,
            width,
            nblocks,
            scores.stride(0),
            lens.stride(0),
            block_size,
            128,
            num_warps=4,
        )
    top = maxima.topk(min(topk_blocks, nblocks), dim=-1)
    ids = torch.empty_like(top.indices, dtype=torch.int32)
    keep = torch.zeros((rows, nblocks), dtype=torch.bool, device=scores.device)
    k = ids.shape[1]
    if rows and k:
        _publish_candidate_keep_kernel[(rows,)](
            top.indices,
            top.values,
            ids,
            keep,
            k,
            nblocks,
            triton.next_power_of_2(k),
            num_warps=4,
        )
    return ids, keep


def _select_candidate_block_mask_jit(
    scores: torch.Tensor, lens: torch.Tensor, topk_blocks: int, block_size: int
):
    """JIT block-amax + top-k path; None when its layout assumptions fail."""
    assert scores.ndim == 2 and scores.stride(1) == 1
    assert block_size > 0 and (block_size & (block_size - 1)) == 0
    rows, width = scores.shape
    nblocks = triton.cdiv(width, block_size)
    if not (
        rows
        and block_size == 8
        and nblocks >= topk_blocks
        and scores.stride(0) % 8 == 0
    ):
        return None
    lens32 = lens.reshape(-1).to(torch.int32)
    nblk = torch.div(lens32 + (block_size - 1), block_size, rounding_mode="floor")
    ids = amax_topk_blocks(scores, lens32, nblk, topk_blocks, max_seq_len=width)
    keep = torch.zeros((rows, nblocks), dtype=torch.bool, device=scores.device)
    _keep_from_ids_kernel[(rows,)](
        ids,
        keep,
        topk_blocks,
        nblocks,
        triton.next_power_of_2(topk_blocks),
        num_warps=4,
    )
    return ids, keep


def select_candidate_block_mask(
    scores: torch.Tensor, lens: torch.Tensor, topk_blocks: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select blocks and publish one bool per block, without a position mask."""
    if envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.get():
        out = _select_candidate_block_mask_jit(
            scores, lens, topk_blocks, block_size
        )
        if out is not None:
            _CAND_TOPK_STATS["mask_jit"] += 1
            return out
    _CAND_TOPK_STATS["mask_torch"] += 1
    return _select_candidate_block_mask_torch(
        scores, lens, topk_blocks, block_size
    )

@triton.jit
def _mask_candidate_scores_kernel(
    SCORES,
    KEEP,
    LENS,
    WIDTH: tl.constexpr,
    SCORE_ROW: tl.constexpr,
    KEEP_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(LENS + row * LENS_STRIDE)
    active = (col < WIDTH) & (col < length)
    keep = tl.load(KEEP + row * KEEP_ROW + col // BLOCK_SIZE, active, other=True)
    # Retained logits are never read or rewritten. The native top-k ignores
    # positions beyond length, so those also need no writes.
    tl.store(SCORES + row * SCORE_ROW + col, -float("inf"), active & ~keep)


def mask_candidate_scores_(
    scores: torch.Tensor, keep: torch.Tensor, lens: torch.Tensor, block_size: int
) -> None:
    """Mask excluded blocks in place, with no score reads or full-sized copy."""
    rows, width = scores.shape
    assert scores.stride(1) == keep.stride(1) == 1
    assert keep.shape[0] == rows and keep.shape[1] >= triton.cdiv(width, block_size)
    if rows and width:
        _mask_candidate_scores_kernel[(rows, triton.cdiv(width, 1024))](
            scores,
            keep,
            lens,
            width,
            scores.stride(0),
            keep.stride(0),
            lens.stride(0),
            block_size,
            1024,
            num_warps=4,
        )



def _select_candidate_block_ids_torch(
    logits: torch.Tensor,
    compress_lens: Union[torch.Tensor, int],
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """The deployed torch block top-k (reference / flag-off path)."""
    width = logits.size(-1)
    padding = -width % block_size
    scores = F.pad(logits, (0, padding), value=-torch.inf) if padding else logits
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(
        torch.arange(num_blocks, device=logits.device) == last, torch.inf
    )
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    return top.indices.to(torch.int32).masked_fill_(~(top.values > -torch.inf), -1)


def _select_candidate_block_ids_jit(
    logits: torch.Tensor,
    compress_lens: Union[torch.Tensor, int],
    topk_blocks: int,
    block_size: int,
):
    """JIT block-amax + top-k path; None when block_size != 8."""
    if block_size != 8:
        return None
    width = logits.size(-1)
    padding = -width % block_size
    scores = F.pad(logits, (0, padding), value=-torch.inf) if padding else logits
    if scores.stride(0) % block_size:
        scores = scores.contiguous()
    rows = scores.size(0)
    num_blocks = scores.size(1) // block_size
    k = min(topk_blocks, num_blocks)
    if not rows or not k:
        return None
    if isinstance(compress_lens, int):
        lens32 = torch.full(
            (rows,), compress_lens, dtype=torch.int32, device=scores.device
        )
    else:
        lens32 = compress_lens.reshape(-1).to(torch.int32).expand(rows)
    nblk = torch.div(lens32 + (block_size - 1), block_size, rounding_mode="floor")
    # v2 requires a 4-float key stride; amax alone may write fewer keys.
    keys = scores.new_empty(rows, -(-num_blocks // 4) * 4)
    amax8_varlen(scores, lens32, out=keys)
    ids = torch.empty((rows, k), dtype=torch.int32, device=scores.device)
    topk_transform_paged_v2(keys, nblk, None, ids, 1, plan_topk_v2(nblk))
    return ids


def select_candidate_block_ids(
    logits: torch.Tensor,
    compress_lens: Union[torch.Tensor, int],
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Per row the ids of the ``topk_blocks`` blocks with the largest score, the
    block of position ``compress_lens - 1`` always kept: int32
    ``[rows, min(topk_blocks, blocks)]``, unordered, ``-1`` past the finite blocks.
    ``logits`` must be ``-inf`` past each row's causal length.

    With ``SGLANG_OPT_DSV4_CAND_TOPK_JIT=1`` the block maxima and the top-k run
    in the in-tree JIT kernels (``amax8_varlen`` + ``topk_transform_paged_v2``),
    which read only each row's real block count; the torch path ran
    ``scores.topk`` over the full block-max tensor.  Default off."""
    if envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.get():
        out = _select_candidate_block_ids_jit(
            logits, compress_lens, topk_blocks, block_size
        )
        if out is not None:
            _CAND_TOPK_STATS["ids_jit"] += 1
            return out
    _CAND_TOPK_STATS["ids_torch"] += 1
    return _select_candidate_block_ids_torch(
        logits, compress_lens, topk_blocks, block_size
    )

# Per-process call counters for the CAND_TOPK_JIT attribution (measurement
# instrumentation; three dict increments per call at most).
_CAND_TOPK_STATS = {
    "mask_torch": 0, "mask_jit": 0,
    "ids_torch": 0, "ids_jit": 0,
    "among_torch": 0, "among_jit": 0,
}

_AMONG_PLAN_CACHE: dict = {}
_AMONG_BUF: dict = {}


@triton.jit
def _gather_among_flat_kernel(
    FLAT,
    SCORES,
    BLOCKS,
    LENS,
    SCORE_ROW: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    FLAT_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    N_SLOTS: tl.constexpr,
):
    """Gather the candidate blocks' tokens into a dense flat row.  Invalid or
    beyond-lens positions hold -inf; NaN is mapped to +inf so the JIT top-k
    ranks it first exactly as torch does (the deployed path keeps NaN picks:
    its mask is ``values == -inf``)."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    length = tl.load(LENS + row * LENS_STRIDE)
    slot = tile * SLOTS + tl.arange(0, SLOTS)
    bid = tl.load(BLOCKS + row * BLOCK_ROW + slot, slot < N_SLOTS, other=-1)
    valid = bid >= 0
    offs = tl.arange(0, BLOCK_SIZE)
    col = bid.to(tl.int64)[:, None] * BLOCK_SIZE + offs[None, :]
    keep = valid[:, None] & (col < length)
    vals = tl.load(SCORES + row * SCORE_ROW + col, keep, other=-float("inf"))
    vals = tl.where(vals != vals, float("inf"), vals)
    tl.store(FLAT + row * FLAT_ROW + slot[:, None] * BLOCK_SIZE + offs[None, :],
             vals)


@triton.jit
def _remap_among_flat_kernel(
    OUT,
    IDS,
    FLAT,
    BLOCKS,
    BLOCK_ROW: tl.constexpr,
    FLAT_ROW: tl.constexpr,
    OUT_ROW: tl.constexpr,
    K,
    WIDTH,
    BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Flat candidate index -> token position, -1 for invalid/-inf picks."""
    row = tl.program_id(0).to(tl.int64)
    off = tl.arange(0, BLOCK)
    m = off < K
    c = tl.load(IDS + row * K + off, m, other=-1).to(tl.int64)
    valid = m & (c >= 0) & (c < WIDTH)
    slot = c // BLOCK_SIZE
    block = tl.load(BLOCKS + row * BLOCK_ROW + slot, valid, other=-1)
    val = tl.load(FLAT + row * FLAT_ROW + c, valid, other=-float("inf"))
    pos = block.to(tl.int64) * BLOCK_SIZE + (c - slot * BLOCK_SIZE)
    keep = valid & (block >= 0) & (val != -float("inf"))
    tl.store(OUT + row * OUT_ROW + off, tl.where(keep, pos, -1), m)


def _topk_among_blocks_jit(
    scores: torch.Tensor,
    lens: torch.Tensor,
    blocks: torch.Tensor,
    k: int,
    block_size: int,
):
    """Kernelized :func:`topk_among_blocks`: one dense gather of the candidate
    tokens (NaN ranked first, invalid slots -inf), one JIT top-k over the flat
    row (topk_v1 v2 single-pass tier), one position remap.  Returns None when
    the JIT limits or layout assumptions do not hold (torch fallback)."""
    rows, width = scores.shape
    n = blocks.shape[1]
    flat_width = n * block_size
    if (
        not rows
        or not k
        or not n
        or width % block_size
        or scores.stride(1) != 1
        or blocks.stride(1) != 1
        or lens.numel() != rows
        or flat_width > 16384
        or k > 2048
    ):
        return None
    slots = 256
    tiles = triton.cdiv(n, slots)
    padded = tiles * slots * block_size
    key = (rows, padded, str(scores.device))
    buf = _AMONG_BUF.get(key)
    if buf is None:
        buf = (torch.empty((rows, padded), dtype=scores.dtype,
                           device=scores.device),)
        _AMONG_BUF[key] = buf
    flat = buf[0]
    _gather_among_flat_kernel[(rows, tiles)](
        flat,
        scores,
        blocks,
        lens,
        scores.stride(0),
        blocks.stride(0),
        flat.stride(0),
        lens.stride(0),
        slots,
        block_size,
        n,
        num_warps=8,
    )
    plan_key = (flat_width, rows, str(scores.device))
    cached = _AMONG_PLAN_CACHE.get(plan_key)
    if cached is None:
        seq = torch.full((rows,), flat_width, dtype=torch.int32,
                         device=scores.device)
        cached = (seq, plan_topk_v2(seq))
        _AMONG_PLAN_CACHE[plan_key] = cached
    seq, plan = cached
    ids = torch.empty((rows, k), dtype=torch.int32, device=scores.device)
    topk_transform_paged_v2(flat, seq, None, ids, 1, plan)
    out = torch.empty((rows, k), dtype=torch.int64, device=scores.device)
    _remap_among_flat_kernel[(rows,)](
        out,
        ids,
        flat,
        blocks,
        blocks.stride(0),
        flat.stride(0),
        out.stride(0),
        k,
        flat_width,
        block_size,
        triton.next_power_of_2(k),
        num_warps=4,
    )
    return out

def topk_among_blocks(
    scores: torch.Tensor,
    lens: torch.Tensor,
    blocks: torch.Tensor,
    k: int,
    block_size: int,
) -> torch.Tensor:
    """Top-``k`` of each row of ``scores`` ``[rows, width]`` within its ``blocks``
    ``[rows, n]`` (``-1`` padded) and its causal ``lens``: int64 ``[rows, k]``
    positions, unordered, ``-1`` where fewer than ``k`` candidates are finite."""
    rows, width = scores.shape
    n = blocks.shape[1]
    if width == 0 or n == 0:
        return torch.full((rows, k), -1, dtype=torch.int64, device=scores.device)
    if envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.get():
        jit = _topk_among_blocks_jit(scores, lens, blocks, k, block_size)
        if jit is not None:
            _CAND_TOPK_STATS["among_jit"] += 1
            return jit
    _CAND_TOPK_STATS["among_torch"] += 1
    if width % block_size:
        # the DeepGEMM callers slice their tile block-aligned, so this is a no-op there
        scores = F.pad(scores, (0, -width % block_size), value=-torch.inf)
    num_blocks = scores.shape[1] // block_size
    by_block = scores.unflatten(1, (num_blocks, block_size))
    blocks64 = blocks.to(torch.int64)
    ids = blocks64.clamp(0, num_blocks - 1)
    # [rows, n, block_size], the only scratch of the row count's size
    candidates = by_block.gather(1, ids[:, :, None].expand(rows, n, block_size))
    # column j of block b is position b * block_size + j, kept if j < lens - b * block_size
    offsets = torch.arange(block_size, device=scores.device, dtype=lens.dtype)
    room = lens[:, None] - blocks64 * block_size
    drop = (offsets[None, None, :] >= room[:, :, None]) | (blocks64 < 0)[:, :, None]
    candidates.masked_fill_(drop, -torch.inf)
    return candidate_topk(candidates.flatten(1), blocks64, k, block_size)


def candidate_topk(
    scores: torch.Tensor,
    blocks: torch.Tensor,
    k: int,
    block_size: int = CANDIDATE_BLOCK_SIZE,
) -> torch.Tensor:
    """Top-k masked candidate-column scores as request-local positions, -1 padded."""
    if scores.shape[1] == 0:
        return torch.full(
            (scores.shape[0], k), -1, dtype=torch.int64, device=scores.device
        )
    top = scores.topk(min(k, scores.shape[1]), dim=-1, sorted=False)
    block_of_pick = top.indices // block_size
    picked = blocks.to(torch.int64).gather(1, block_of_pick) * block_size + (
        top.indices - block_of_pick * block_size
    )
    picked = picked.masked_fill(top.values == -torch.inf, -1)
    if picked.shape[1] < k:
        picked = F.pad(picked, (0, k - picked.shape[1]), value=-1)
    return picked
