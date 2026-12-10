# Adapted from SGLang python/sglang/kernels/ops/speculative/dspark/blockwise_rejection.py (commit 297e54fd10), modified for evolving-infra.
"""Block-wise rejection sampling of a DSpark verify chain (SGLANG_OPT_DSV41_BLOCKWISE_REJECTION).

Classic chain verification only. It replaces the draft / target softmax writes and the
single-CTA ``speculative_sampling_classic_kernel``:

1. per-vocab-block target / draft max and sum-exp (rows x 8,192-token blocks), no
   probability tensors;
2. a one-warp accept per request that reads only those stats plus the draft token's
   logits: accept iff ``log p(x) > log u + log q(x)``, i.e. ``u * q < p`` as before;
3. a block-parallel Gumbel-max resample of the rejected row's residual
   ``max(p - q, 0)`` (or of ``p`` at the bonus row), reduced by a one-program insert.

A request's top-k truncates its target rows to the logits at or above the row's k-th
largest logit (``top_k_thresholds``; ties with it stay, as in the sampler's top-k): the
stats, the accept and the resample read target logits below the threshold as -inf, so p
is the top-k distribution and q stays the draft's whole-vocabulary distribution.

The draws are counter-based: a request row's accept coins and its resample noise are
functions of (server key, a device step counter, row, token). Every TP rank holds the
same key, counter and logits, so ranks agree without a broadcast, and a CUDA graph
replay advances the counter like an eager call. Distributions are those of the classic
kernel; only the random stream differs.
"""

from __future__ import annotations

from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from decoupled_engine.kernels.ops.speculative.dspark.dispatch import inputs_on_cuda
from decoupled_engine.srt.environ import envs
from decoupled_engine.utils import LazyImport

# FlashInfer's radix top-k: graph-safe with dsa_graph_safe=True, ~3x torch.topk on 129K-token rows.
_flashinfer_top_k = LazyImport("flashinfer.topk", "top_k")

# XORed into the server seed so the rejection draws differ from other samplers'.
_REJECTION_NOISE_DOMAIN = 0x5B1E3C7A9D2F4E61
# Odd multiplier mixing the step counter into the per-step seed.
_STEP_SEED_MULT = tl.constexpr(0x632BE59BD9B4E019)
# Smallest positive fp32 value of tl.rand; coins stay in (0, 1).
_TL_RAND_MIN = tl.constexpr(4.6566127342e-10)
_STATS_BLOCK = 8192
_RESAMPLE_BLOCK = 1024
_TOPK_RADIX_BLOCK = 4096


@triton.jit
def _bf16_radix_hist_hi_kernel(
    logits_u16_ptr,
    logits_stride,
    hist_hi_ptr,
    V,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    bits = tl.load(logits_u16_ptr + row * logits_stride + offs, mask=m, other=0)
    # Canonicalize -0.0 -> +0.0 so order matches IEEE float >=.
    bits = tl.where(bits == 0x8000, 0x0000, bits)
    u = bits.to(tl.int32)
    key = tl.where((u & 0x8000) != 0, (~u) & 0xFFFF, u | 0x8000)
    hi = (key >> 8) & 0xFF
    h = tl.histogram(tl.where(m, hi, 0), 256)
    unmasked = BLOCK - tl.sum(m.to(tl.int32), axis=0)
    bins = tl.arange(0, 256)
    h = h - tl.where(bins == 0, unmasked, 0)
    tl.atomic_add(hist_hi_ptr + row * 256 + bins, h)


@triton.jit
def _bf16_radix_select_hi_kernel(
    hist_hi_ptr,
    top_ks_ptr,
    row_to_req_ptr,
    target_hi_ptr,
    rem_k_ptr,
    V,
    STRIDE: tl.constexpr,
    HAS_ROW_TO_REQ: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_ROW_TO_REQ:
        req = tl.load(row_to_req_ptr + row).to(tl.int64)
        if req < 0:
            tl.store(target_hi_ptr + row, 0)
            tl.store(rem_k_ptr + row, 0)
            return
    else:
        req = row // STRIDE
    k64 = tl.load(top_ks_ptr + req).to(tl.int64)
    if k64 >= V:
        tl.store(target_hi_ptr + row, 0)
        tl.store(rem_k_ptr + row, 0)
        return
    k = tl.maximum(k64.to(tl.int32), 1)
    bins = tl.arange(0, 256)
    rev = 255 - bins
    c = tl.load(hist_hi_ptr + row * 256 + rev)
    csum = tl.cumsum(c, axis=0)
    idx = tl.min(tl.where(csum >= k, bins, 256), axis=0)
    hi_bucket = 255 - idx
    before = tl.sum(tl.where(bins < idx, c, 0), axis=0)
    tl.store(target_hi_ptr + row, hi_bucket)
    tl.store(rem_k_ptr + row, k - before)


@triton.jit
def _bf16_radix_hist_lo_kernel(
    logits_u16_ptr,
    logits_stride,
    target_hi_ptr,
    rem_k_ptr,
    hist_lo_ptr,
    V,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rem_k = tl.load(rem_k_ptr + row)
    if rem_k <= 0:
        return
    t_hi = tl.load(target_hi_ptr + row)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    bits = tl.load(logits_u16_ptr + row * logits_stride + offs, mask=m, other=0)
    bits = tl.where(bits == 0x8000, 0x0000, bits)
    u = bits.to(tl.int32)
    key = tl.where((u & 0x8000) != 0, (~u) & 0xFFFF, u | 0x8000)
    hi = (key >> 8) & 0xFF
    lo = key & 0xFF
    match = m & (hi == t_hi)
    h = tl.histogram(tl.where(match, lo, 0), 256)
    unmatched = BLOCK - tl.sum(match.to(tl.int32), axis=0)
    bins = tl.arange(0, 256)
    h = h - tl.where(bins == 0, unmatched, 0)
    tl.atomic_add(hist_lo_ptr + row * 256 + bins, h)


@triton.jit
def _bf16_radix_select_lo_kernel(
    hist_lo_ptr,
    target_hi_ptr,
    rem_k_ptr,
    out_ptr,
):
    row = tl.program_id(0).to(tl.int64)
    rem_k = tl.load(rem_k_ptr + row)
    if rem_k <= 0:
        tl.store(out_ptr + row, float("-inf"))
        return
    t_hi = tl.load(target_hi_ptr + row)
    bins = tl.arange(0, 256)
    rev = 255 - bins
    c = tl.load(hist_lo_ptr + row * 256 + rev)
    csum = tl.cumsum(c, axis=0)
    idx = tl.min(tl.where(csum >= rem_k, bins, 256), axis=0)
    lo_bucket = 255 - idx
    key = (t_hi << 8) | lo_bucket
    raw = tl.where((key & 0x8000) != 0, key & 0x7FFF, (~key) & 0xFFFF)
    val = ((raw << 16).to(tl.uint32)).to(tl.float32, bitcast=True)
    tl.store(out_ptr + row, val)


def fast_bf16_top_k_thresholds(
    target_logits: torch.Tensor,
    top_ks: torch.Tensor,
    *,
    stride: int,
    row_to_req: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact per-row k-th largest BF16 logit (fp32, or -inf when k >= vocab)
    via a 2-pass 8-bit radix histogram. Graph-safe and zero host sync."""
    rows, vocab = target_logits.shape
    assert target_logits.is_cuda
    assert target_logits.dtype == torch.bfloat16
    assert target_logits.stride(-1) == 1
    device = target_logits.device
    num_blocks = triton.cdiv(vocab, _TOPK_RADIX_BLOCK)
    logits_u16 = target_logits.view(torch.uint16)
    ks_req = top_ks.reshape(-1).contiguous()
    has_row_to_req = row_to_req is not None
    r2r_ptr = row_to_req.contiguous() if has_row_to_req else ks_req
    hist = torch.zeros((2, rows, 256), dtype=torch.int32, device=device)
    target_hi = torch.empty((rows,), dtype=torch.int32, device=device)
    rem_k = torch.empty((rows,), dtype=torch.int32, device=device)
    out = torch.empty((rows,), dtype=torch.float32, device=device)
    _bf16_radix_hist_hi_kernel[(rows, num_blocks)](
        logits_u16,
        logits_u16.stride(0),
        hist[0],
        vocab,
        BLOCK=_TOPK_RADIX_BLOCK,
        num_warps=8,
    )
    _bf16_radix_select_hi_kernel[(rows,)](
        hist[0],
        ks_req,
        r2r_ptr,
        target_hi,
        rem_k,
        vocab,
        STRIDE=stride,
        HAS_ROW_TO_REQ=has_row_to_req,
        num_warps=1,
    )
    _bf16_radix_hist_lo_kernel[(rows, num_blocks)](
        logits_u16,
        logits_u16.stride(0),
        target_hi,
        rem_k,
        hist[1],
        vocab,
        BLOCK=_TOPK_RADIX_BLOCK,
        num_warps=8,
    )
    _bf16_radix_select_lo_kernel[(rows,)](
        hist[1],
        target_hi,
        rem_k,
        out,
        num_warps=1,
    )
    return out


class RejectionNoise(msgspec.Struct, frozen=True):
    """Key of the rejection draws, and a device step counter each call advances."""

    key: int
    counter: torch.Tensor


def rejection_noise_key(random_seed: int) -> int:
    return (int(random_seed) ^ _REJECTION_NOISE_DOMAIN) & 0x7FFFFFFFFFFFFFFF


def make_rejection_noise(random_seed: int, device) -> RejectionNoise:
    return RejectionNoise(
        key=rejection_noise_key(random_seed),
        counter=torch.zeros(1, dtype=torch.int64, device=device),
    )


def top_k_thresholds(
    target_logits: torch.Tensor,
    top_ks: torch.Tensor,
    *,
    stride: int,
    width: int,
    uniform_top_k: Optional[int] = None,
    row_to_req: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per target row, the logit ``blockwise_rejection_triton`` keeps the row at: its
    request's k-th largest logit (fp32), or -inf where the request keeps the whole
    vocabulary (k >= vocab).

    ``target_logits`` [bs * stride, vocab] (or [M, vocab] when ``row_to_req`` is
    provided for compact ragged verify) holds target logits before temperature
    (a positive temperature keeps the order). ``width`` bounds every k below
    the vocabulary and is the selection's static width, so a CUDA graph can capture the
    call. Every token tied with the k-th largest logit stays, as in the sampler's top-k."""
    rows, vocab = target_logits.shape
    if (
        envs.SGLANG_OPT_DSV41_FAST_TOPK_THRESHOLDS.get()
        and target_logits.is_cuda
        and target_logits.dtype == torch.bfloat16
        and target_logits.stride(-1) == 1
    ):
        return fast_bf16_top_k_thresholds(
            target_logits, top_ks, stride=stride, row_to_req=row_to_req
        )
    width = min(int(width), vocab)
    if row_to_req is not None:
        req = row_to_req.to(device=target_logits.device, dtype=torch.int64)
        ks_req = top_ks.reshape(-1).to(device=target_logits.device, dtype=torch.int64)
        ks = ks_req[req.clamp_min(0)]
        truncated = (req >= 0) & (ks < vocab)
    else:
        ks = top_ks.reshape(-1)[: rows // stride].to(torch.int64).repeat_interleave(stride)
        truncated = ks < vocab
    torch._assert_async(
        torch.all(~truncated | (ks <= width)), "top-k beyond the threshold width"
    )
    if target_logits.is_cuda:
        values = _flashinfer_top_k(target_logits, width, dsa_graph_safe=True)[0]
    else:
        values = torch.topk(target_logits, width, dim=-1, sorted=False).values
    values = values.float()
    if uniform_top_k is not None and int(uniform_top_k) == width:
        kth = values.amin(dim=-1)
    else:
        ordered = torch.sort(values, dim=-1, descending=True).values
        kth = ordered.gather(1, (ks.clamp(1, width) - 1).unsqueeze(1)).squeeze(1)
    return torch.where(truncated, kth, torch.full_like(kth, float("-inf")))


@triton.jit
def _step_seed(key, counter_ptr):
    return key + tl.load(counter_ptr) * _STEP_SEED_MULT


@triton.jit
def _rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _murmur3_mix(h, key):
    key *= 0xCC9E2D51
    key = _rotl32(key, 15)
    key *= 0x1B873593
    h ^= key
    h = _rotl32(h, 13)
    return h * 5 + 0xE6546B64


@triton.jit
def _murmur3_uniform32(seed, pos, offset):
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    offset = offset.to(tl.uint32)
    h = (seed ^ seed).to(tl.uint32)
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, offset)
    h ^= 16
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    h ^= h >> 16
    # Both 16-bit halves convert exactly: (h + 0.5) * 2**-32 keeps the u -> 0 tail.
    hi16 = (h >> 16).to(tl.int32)
    lo16 = (h & 0xFFFF).to(tl.int32)
    return (
        hi16.to(tl.float32) * 1.52587890625e-05
        + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    )


@triton.jit
def _log1p_neg_stable(value):
    # log(1 - value): series below 0.25 (abs error < 6e-7), direct above.
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + value * polynomial
    polynomial = 1.0 / 6.0 + value * polynomial
    polynomial = 1.0 / 5.0 + value * polynomial
    polynomial = 1.0 / 4.0 + value * polynomial
    polynomial = 1.0 / 3.0 + value * polynomial
    polynomial = 1.0 / 2.0 + value * polynomial
    polynomial = 1.0 + value * polynomial
    series = -value * polynomial
    direct = tl.log(tl.maximum(1.0 - value, 5.960464477539063e-08))
    return tl.where(value < 0.25, series, direct)


@triton.jit
def _global_lse(
    max_ptr, sumexp_ptr, row, NUM_BLOCKS: tl.constexpr, PADDED: tl.constexpr
):
    blocks = tl.arange(0, PADDED)
    mask = blocks < NUM_BLOCKS
    maxes = tl.load(max_ptr + row * NUM_BLOCKS + blocks, mask=mask, other=float("-inf"))
    sumexps = tl.load(sumexp_ptr + row * NUM_BLOCKS + blocks, mask=mask, other=0.0)
    global_max = tl.max(maxes, axis=0)
    return global_max + tl.log(tl.sum(sumexps * tl.exp(maxes - global_max)))


@triton.jit
def _kept_target_logits(logits, thresholds_ptr, row, HAS_THRESHOLDS: tl.constexpr):
    # Top-k: logits below the row's threshold leave the target distribution.
    if HAS_THRESHOLDS:
        logits = tl.where(logits >= tl.load(thresholds_ptr + row), logits, float("-inf"))
    return logits


@triton.jit
def _stats_kernel(
    t_max_ptr,
    t_sumexp_ptr,
    d_max_ptr,
    d_sumexp_ptr,
    target_logits_ptr,
    target_stride,
    thresholds_ptr,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    row_to_req_ptr,
    row_within_ptr,
    target_vocab,
    draft_vocab,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_THRESHOLDS: tl.constexpr,
    IS_COMPACT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if IS_COMPACT:
        req = tl.load(row_to_req_ptr + row).to(tl.int64)
        step = tl.load(row_within_ptr + row).to(tl.int64)
        if (req < 0) | (step >= STRIDE - 1):
            # Padded compact row or bonus row: no stats needed.
            return
    else:
        req = row // STRIDE
        step = row % STRIDE
        if step == STRIDE - 1:
            # Bonus row: its resample reads raw logits, no stats.
            return
    block_idx = tl.program_id(1)
    offs = block_idx * BLOCK + tl.arange(0, BLOCK)
    t_temp = tl.load(target_temp_ptr + req).to(tl.float32)
    t = (
        _kept_target_logits(
            tl.load(
                target_logits_ptr + row * target_stride + offs,
                mask=offs < target_vocab,
                other=float("-inf"),
            ).to(tl.float32),
            thresholds_ptr,
            row,
            HAS_THRESHOLDS,
        )
        / t_temp
    )
    t_max = tl.max(t, axis=0)
    tl.store(t_max_ptr + row * NUM_BLOCKS + block_idx, t_max)
    tl.store(
        t_sumexp_ptr + row * NUM_BLOCKS + block_idx,
        tl.where(t_max > float("-inf"), tl.sum(tl.exp(t - t_max)), 0.0),
    )
    if HAS_DRAFT_LOGITS:
        d_temp = tl.load(draft_temp_ptr + req).to(tl.float32)
        d = (
            tl.load(
                draft_logits_ptr + req * draft_stride_0 + step * draft_stride_1 + offs,
                mask=offs < draft_vocab,
                other=float("-inf"),
            ).to(tl.float32)
            / d_temp
        )
        d_max = tl.max(d, axis=0)
        tl.store(d_max_ptr + row * NUM_BLOCKS + block_idx, d_max)
        tl.store(
            d_sumexp_ptr + row * NUM_BLOCKS + block_idx,
            tl.where(d_max > float("-inf"), tl.sum(tl.exp(d - d_max)), 0.0),
        )


@triton.jit
def _rejection_kernel(
    correct_len_ptr,
    raw_len_ptr,
    trim_ptr,
    rej_lse_ptr,
    candidates_ptr,
    candidates_stride,
    verify_lens_ptr,
    extend_start_loc_ptr,
    t_max_ptr,
    t_sumexp_ptr,
    d_max_ptr,
    d_sumexp_ptr,
    draft_lse_ptr,
    draft_lse_stride_0,
    draft_lse_stride_1,
    target_logits_ptr,
    target_stride,
    thresholds_ptr,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    orig_to_sub_ptr,
    target_temp_ptr,
    draft_temp_ptr,
    target_vocab,
    draft_vocab,
    bs,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_DRAFT_LSE: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    HAS_THRESHOLDS: tl.constexpr,
    HAS_DRAFT_VOCAB_MAP: tl.constexpr,
    IS_COMPACT: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    vlen = tl.load(verify_lens_ptr + req).to(tl.int32) if HAS_CUTOFF else STRIDE
    if IS_COMPACT:
        if vlen <= 0:
            tl.store(raw_len_ptr + req, 0)
            tl.store(correct_len_ptr + req, 0)
            tl.store(trim_ptr + req, 0)
            tl.store(rej_lse_ptr + req, 0.0)
            tl.store(rej_lse_ptr + bs + req, 0.0)
            return
        req_start = tl.load(extend_start_loc_ptr + req).to(tl.int64)
    else:
        req_start = req * STRIDE
    seed = _step_seed(key, counter_ptr)
    t_temp = tl.load(target_temp_ptr + req).to(tl.float32)
    d_temp = 1.0
    if HAS_DRAFT_LOGITS:
        d_temp = tl.load(draft_temp_ptr + req).to(tl.float32)
    accepted = tl.zeros((), tl.int32)
    verifying = True
    for i in range(STRIDE - 1):
        step_active = verifying & (i < vlen) if IS_COMPACT else verifying
        if step_active:
            row = req_start + i
            token = tl.load(candidates_ptr + req * candidates_stride + i + 1).to(
                tl.int64
            )
            valid = (token >= 0) & (token < target_vocab)
            token = tl.minimum(tl.maximum(token, 0), target_vocab - 1)
            t_lse = _global_lse(t_max_ptr, t_sumexp_ptr, row, NUM_BLOCKS, PADDED_BLOCKS)
            log_p = (
                _kept_target_logits(
                    tl.load(target_logits_ptr + row * target_stride + token).to(tl.float32),
                    thresholds_ptr,
                    row,
                    HAS_THRESHOLDS,
                )
                / t_temp
                - t_lse
            )
            log_q = 0.0
            if HAS_DRAFT_LOGITS:
                if HAS_DRAFT_LSE:
                    d_lse = tl.load(
                        draft_lse_ptr + req * draft_lse_stride_0 + i * draft_lse_stride_1
                    ).to(tl.float32)
                else:
                    d_lse = _global_lse(
                        d_max_ptr, d_sumexp_ptr, row, NUM_BLOCKS, PADDED_BLOCKS
                    )
                if HAS_DRAFT_VOCAB_MAP:
                    d_tok = tl.load(
                        orig_to_sub_ptr + token, mask=valid, other=-1
                    ).to(tl.int64)
                    d_in = valid & (d_tok >= 0) & (d_tok < draft_vocab)
                    d_tok_safe = tl.where(d_in, d_tok, 0)
                else:
                    d_in = token < draft_vocab
                    d_tok_safe = token
                log_q = (
                    tl.load(
                        draft_logits_ptr
                        + req * draft_stride_0
                        + i * draft_stride_1
                        + d_tok_safe,
                        mask=d_in,
                        other=float("-inf"),
                    ).to(tl.float32)
                    / d_temp
                    - d_lse
                )
            u = tl.maximum(tl.rand(seed, (req * STRIDE + i).to(tl.int32)), _TL_RAND_MIN)
            # A proposal must have positive draft probability (classic kernel's guard).
            ok = valid & (log_q > float("-inf")) & (log_p > tl.log(u) + log_q)
            verifying = ok
            accepted += ok.to(tl.int32)
    tl.store(raw_len_ptr + req, accepted)
    capped = accepted
    if HAS_CUTOFF:
        cap = tl.maximum(vlen - 1, 0)
        capped = tl.minimum(accepted, cap)
    tl.store(correct_len_ptr + req, capped)
    tl.store(trim_ptr + req, accepted - capped)
    t_lse_rej = 0.0
    d_lse_rej = 0.0
    need_rej_lse = (
        (accepted < STRIDE - 1) & (accepted < vlen)
        if IS_COMPACT
        else (accepted < STRIDE - 1)
    )
    if need_rej_lse:
        rej_row = req_start + accepted
        t_lse_rej = _global_lse(
            t_max_ptr, t_sumexp_ptr, rej_row, NUM_BLOCKS, PADDED_BLOCKS
        )
        if HAS_DRAFT_LOGITS:
            if HAS_DRAFT_LSE:
                d_lse_rej = tl.load(
                    draft_lse_ptr
                    + req * draft_lse_stride_0
                    + accepted.to(tl.int64) * draft_lse_stride_1
                ).to(tl.float32)
            else:
                d_lse_rej = _global_lse(
                    d_max_ptr, d_sumexp_ptr, rej_row, NUM_BLOCKS, PADDED_BLOCKS
                )
    tl.store(rej_lse_ptr + req, t_lse_rej)
    tl.store(rej_lse_ptr + bs + req, d_lse_rej)


@triton.jit
def _resample_kernel(
    res_max_ptr,
    res_arg_ptr,
    raw_len_ptr,
    rej_lse_ptr,
    candidates_ptr,
    candidates_stride,
    verify_lens_ptr,
    extend_start_loc_ptr,
    target_logits_ptr,
    target_stride,
    thresholds_ptr,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    orig_to_sub_ptr,
    target_temp_ptr,
    draft_temp_ptr,
    target_vocab,
    draft_vocab,
    bs,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_THRESHOLDS: tl.constexpr,
    HAS_DRAFT_VOCAB_MAP: tl.constexpr,
    IS_COMPACT: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    r = tl.load(raw_len_ptr + req).to(tl.int64)
    if IS_COMPACT:
        vlen = tl.load(verify_lens_ptr + req).to(tl.int64)
        if (vlen <= 0) | (r >= vlen):
            # Padded slot or capped request (bonus is candidates[req, capped + 1]).
            return
        row = tl.load(extend_start_loc_ptr + req).to(tl.int64) + r
    else:
        row = req * STRIDE + r
    seed = _step_seed(key, counter_ptr)
    is_bonus = r == STRIDE - 1
    offs = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = offs < target_vocab
    t_temp = tl.load(target_temp_ptr + req).to(tl.float32)
    t = (
        _kept_target_logits(
            tl.load(
                target_logits_ptr + row * target_stride + offs,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32),
            thresholds_ptr,
            row,
            HAS_THRESHOLDS,
        )
        / t_temp
    )
    if is_bonus:
        residual = t
    else:
        rejected = tl.load(candidates_ptr + req * candidates_stride + r + 1)
        if HAS_DRAFT_LOGITS:
            d_temp = tl.load(draft_temp_ptr + req).to(tl.float32)
            log_p = t - tl.load(rej_lse_ptr + req)
            if HAS_DRAFT_VOCAB_MAP:
                d_offs = tl.load(
                    orig_to_sub_ptr + offs, mask=mask, other=-1
                ).to(tl.int64)
                d_in = mask & (d_offs >= 0) & (d_offs < draft_vocab)
                d_offs_safe = tl.where(d_in, d_offs, 0)
            else:
                d_in = offs < draft_vocab
                d_offs_safe = offs
            log_q = tl.load(
                draft_logits_ptr
                + req * draft_stride_0
                + r * draft_stride_1
                + d_offs_safe,
                mask=d_in,
                other=float("-inf"),
            ).to(tl.float32) / d_temp - tl.load(rej_lse_ptr + bs + req)
            # log max(p - q, 0) = log p + log1p(-q / p), -inf where q >= p.
            ratio = tl.exp(log_q - log_p)
            residual = tl.where(
                ratio < 1.0, log_p + libdevice.log1p(-ratio), float("-inf")
            ).to(tl.float32)
        else:
            # One-hot draft: the residual is p without the rejected token.
            residual = tl.where(offs != rejected, t, float("-inf"))
    u = _murmur3_uniform32(seed, req, offs)
    noised = tl.where(mask, residual - tl.log(-_log1p_neg_stable(u)), float("-inf"))
    value, idx = tl.max(noised, axis=0, return_indices=True)
    tl.store(res_max_ptr + req * NUM_BLOCKS + block_idx, value)
    tl.store(res_arg_ptr + req * NUM_BLOCKS + block_idx, block_idx * BLOCK + idx)


@triton.jit
def _insert_kernel(
    bonus_ptr,
    correct_len_ptr,
    raw_len_ptr,
    verify_lens_ptr,
    res_max_ptr,
    res_arg_ptr,
    candidates_ptr,
    candidates_stride,
    counter_ptr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    IS_COMPACT: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    if IS_COMPACT and tl.load(verify_lens_ptr + req) <= 0:
        tl.store(bonus_ptr + req, 0)
        if req == 0:
            tl.store(counter_ptr, tl.load(counter_ptr) + 1)
        return
    capped = tl.load(correct_len_ptr + req)
    raw = tl.load(raw_len_ptr + req)
    if capped < raw:
        # Capped by the verify budget: the bonus is the accepted draft after the cap.
        bonus = tl.load(candidates_ptr + req * candidates_stride + capped + 1).to(
            tl.int64
        )
    else:
        blocks = tl.arange(0, PADDED_BLOCKS)
        local_max = tl.load(
            res_max_ptr + req * NUM_BLOCKS + blocks,
            mask=blocks < NUM_BLOCKS,
            other=float("-inf"),
        )
        # NaN would make argmax land in the padded tail.
        local_max = tl.where(local_max != local_max, float("-inf"), local_max)
        best = tl.argmax(local_max, axis=0)
        bonus = tl.load(res_arg_ptr + req * NUM_BLOCKS + best)
    tl.store(bonus_ptr + req, bonus)
    if req == 0:
        # The other kernels of this call have read the counter (stream order).
        tl.store(counter_ptr, tl.load(counter_ptr) + 1)


class BlockwiseRejection:
    @classmethod
    def execute(
        cls, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if inputs_on_cuda(*args, **kwargs):
            return blockwise_rejection_triton(*args, **kwargs)
        return blockwise_rejection_torch(*args, **kwargs)


def blockwise_rejection_triton(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: Optional[torch.Tensor],
    target_temperatures: torch.Tensor,
    draft_temperatures: torch.Tensor,
    noise: RejectionNoise,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    target_thresholds: Optional[torch.Tensor] = None,
    draft_lse: Optional[torch.Tensor] = None,
    draft_vocab_orig_to_sub: Optional[torch.Tensor] = None,
    extend_start_loc: Optional[torch.Tensor] = None,
    row_to_req: Optional[torch.Tensor] = None,
    row_within: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``draft_logits`` is pre-temperature, or None for a one-hot draft.
    ``draft_lse`` (optional fp32 [bs, >= stride - 1]) supplies precomputed
    ``logsumexp(draft_logits / draft_temperatures, dim=-1)`` so ``_stats_kernel``
    skips reading ``draft_logits``.
    ``target_thresholds`` (fp32, one per target row, ``top_k_thresholds``) keeps each
    target row's logits at or above it; None keeps the whole vocabulary.
    When ``extend_start_loc``, ``row_to_req``, and ``row_within`` are provided,
    ``target_logits`` is compact ``[M, vocab]`` instead of strided ``[bs * stride, vocab]``.
    Returns (correct_len int32, bonus int64, cap_trim_lens int32), each [bs]."""
    bs, stride = candidates.shape
    num_rows, target_vocab = target_logits.shape
    is_compact = extend_start_loc is not None
    if is_compact:
        assert cutoff_verify_lens is not None
        assert row_to_req is not None and row_within is not None
        assert target_logits.stride(-1) == 1
        assert row_to_req.shape == (num_rows,) and row_within.shape == (num_rows,)
        assert extend_start_loc.shape[0] >= bs
    else:
        assert target_logits.stride(-1) == 1 and num_rows == bs * stride
    has_draft = draft_logits is not None
    draft_vocab = draft_logits.shape[-1] if has_draft else target_vocab
    if has_draft:
        assert draft_logits.stride(-1) == 1 and draft_logits.shape[1] >= stride - 1
    has_draft_lse = has_draft and draft_lse is not None
    if has_draft_lse:
        assert draft_lse.shape[0] >= bs and draft_lse.shape[1] >= stride - 1
        assert draft_lse.dtype == torch.float32
    has_thresholds = target_thresholds is not None
    if has_thresholds:
        assert target_thresholds.shape == (num_rows,)
        assert target_thresholds.dtype == torch.float32
    device = candidates.device
    target_temperatures = target_temperatures.reshape(-1).contiguous()
    draft_temperatures = draft_temperatures.reshape(-1).contiguous()
    stats_has_draft = has_draft and not has_draft_lse
    num_blocks = triton.cdiv(
        max(target_vocab, draft_vocab) if stats_has_draft else target_vocab,
        _STATS_BLOCK,
    )
    padded_blocks = triton.next_power_of_2(num_blocks)
    stats = torch.empty(
        (4 if stats_has_draft else 2, num_rows, num_blocks),
        dtype=torch.float32,
        device=device,
    )
    lens = torch.empty((3, bs), dtype=torch.int32, device=device)
    rej_lse = torch.empty((2, bs), dtype=torch.float32, device=device)
    res_blocks = triton.cdiv(target_vocab, _RESAMPLE_BLOCK)
    res_max = torch.empty((bs, res_blocks), dtype=torch.float32, device=device)
    res_arg = torch.empty((bs, res_blocks), dtype=torch.int64, device=device)
    bonus = torch.empty((bs,), dtype=torch.int64, device=device)
    correct_len, raw_len, trim = lens[0], lens[1], lens[2]
    t_max, t_sumexp = stats[0], stats[1]
    d_max = stats[2] if stats_has_draft else t_max
    d_sumexp = stats[3] if stats_has_draft else t_sumexp
    d_ptr = draft_logits if has_draft else target_logits
    d_s0 = draft_logits.stride(0) if has_draft else 0
    d_s1 = draft_logits.stride(1) if has_draft else 0
    dlse_ptr = draft_lse if has_draft_lse else target_temperatures
    dlse_s0 = draft_lse.stride(0) if has_draft_lse else 0
    dlse_s1 = draft_lse.stride(1) if has_draft_lse else 0
    th_ptr = target_thresholds if has_thresholds else target_temperatures
    r2r_ptr = row_to_req.contiguous() if is_compact else correct_len
    rwin_ptr = row_within.contiguous() if is_compact else correct_len
    estart_ptr = extend_start_loc.contiguous() if is_compact else correct_len
    _stats_kernel[(num_rows, num_blocks)](
        t_max, t_sumexp, d_max, d_sumexp,
        target_logits, target_logits.stride(0), th_ptr,
        d_ptr, d_s0, d_s1,
        target_temperatures, draft_temperatures,
        r2r_ptr, rwin_ptr,
        target_vocab, draft_vocab,
        STRIDE=stride, NUM_BLOCKS=num_blocks, BLOCK=_STATS_BLOCK,
        HAS_DRAFT_LOGITS=stats_has_draft, HAS_THRESHOLDS=has_thresholds,
        IS_COMPACT=is_compact,
    )  # fmt: skip
    has_cutoff = cutoff_verify_lens is not None
    verify_lens = (
        cutoff_verify_lens.to(device=device).contiguous() if has_cutoff else correct_len
    )
    has_draft_vocab_map = has_draft and draft_vocab_orig_to_sub is not None
    if has_draft_vocab_map:
        assert draft_vocab_orig_to_sub.shape == (target_vocab,)
        assert draft_vocab_orig_to_sub.dtype == torch.int32
    orig_to_sub_ptr = (
        draft_vocab_orig_to_sub if has_draft_vocab_map else verify_lens
    )
    _rejection_kernel[(bs,)](
        correct_len, raw_len, trim, rej_lse,
        candidates, candidates.stride(0), verify_lens, estart_ptr,
        t_max, t_sumexp, d_max, d_sumexp,
        dlse_ptr, dlse_s0, dlse_s1,
        target_logits, target_logits.stride(0), th_ptr,
        d_ptr, d_s0, d_s1, orig_to_sub_ptr,
        target_temperatures, draft_temperatures,
        target_vocab, draft_vocab, bs,
        noise.key, noise.counter,
        STRIDE=stride, NUM_BLOCKS=num_blocks, PADDED_BLOCKS=padded_blocks,
        HAS_DRAFT_LOGITS=has_draft, HAS_DRAFT_LSE=has_draft_lse,
        HAS_CUTOFF=has_cutoff, HAS_THRESHOLDS=has_thresholds,
        HAS_DRAFT_VOCAB_MAP=has_draft_vocab_map,
        IS_COMPACT=is_compact,
        num_warps=1,
    )  # fmt: skip
    _resample_kernel[(bs, res_blocks)](
        res_max, res_arg, raw_len, rej_lse,
        candidates, candidates.stride(0), verify_lens, estart_ptr,
        target_logits, target_logits.stride(0), th_ptr,
        d_ptr, d_s0, d_s1, orig_to_sub_ptr,
        target_temperatures, draft_temperatures,
        target_vocab, draft_vocab, bs,
        noise.key, noise.counter,
        STRIDE=stride, NUM_BLOCKS=res_blocks, BLOCK=_RESAMPLE_BLOCK,
        HAS_DRAFT_LOGITS=has_draft, HAS_THRESHOLDS=has_thresholds,
        HAS_DRAFT_VOCAB_MAP=has_draft_vocab_map,
        IS_COMPACT=is_compact,
    )  # fmt: skip
    _insert_kernel[(bs,)](
        bonus, correct_len, raw_len, verify_lens, res_max, res_arg,
        candidates, candidates.stride(0), noise.counter,
        NUM_BLOCKS=res_blocks, PADDED_BLOCKS=triton.next_power_of_2(res_blocks),
        IS_COMPACT=is_compact,
        num_warps=1,
    )  # fmt: skip
    return correct_len, bonus, trim


def blockwise_rejection_torch(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: Optional[torch.Tensor],
    target_temperatures: torch.Tensor,
    draft_temperatures: torch.Tensor,
    noise: RejectionNoise,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    target_thresholds: Optional[torch.Tensor] = None,
    draft_lse: Optional[torch.Tensor] = None,
    draft_vocab_orig_to_sub: Optional[torch.Tensor] = None,
    extend_start_loc: Optional[torch.Tensor] = None,
    row_to_req: Optional[torch.Tensor] = None,
    row_within: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference with the same math; draws from a generator seeded by (key, counter)."""
    del row_to_req, row_within
    bs, stride = candidates.shape
    gamma = stride - 1
    vocab = target_logits.shape[-1]
    is_compact = extend_start_loc is not None
    gen = torch.Generator(device=candidates.device)
    gen.manual_seed((noise.key + int(noise.counter.item()) * 1_000_003) % (2**63))
    t_temp = target_temperatures.reshape(bs, 1, 1).float()
    if is_compact:
        assert cutoff_verify_lens is not None
        vlens = cutoff_verify_lens.to(device=candidates.device, dtype=torch.int64)
        starts = extend_start_loc[:bs].to(device=candidates.device, dtype=torch.int64)
        target = torch.zeros((bs, stride, vocab), dtype=torch.float32, device=candidates.device)
        thresh_2d = (
            torch.full((bs, stride, 1), float("-inf"), dtype=torch.float32, device=candidates.device)
            if target_thresholds is not None
            else None
        )
        for r in range(bs):
            v = int(vlens[r].item())
            if v > 0:
                s = int(starts[r].item())
                target[r, :v] = target_logits[s : s + v].float()
                if thresh_2d is not None:
                    thresh_2d[r, :v, 0] = target_thresholds[s : s + v].float()
        if thresh_2d is not None:
            target = torch.where(target >= thresh_2d, target, float("-inf"))
    else:
        target = target_logits.float().view(bs, stride, vocab)
        if target_thresholds is not None:
            kept = target >= target_thresholds.view(bs, stride, 1)
            target = torch.where(kept, target, float("-inf"))
    log_p = torch.log_softmax(target / t_temp, -1)
    if draft_logits is not None:
        d_temp = draft_temperatures.reshape(bs, 1, 1).float()
        d = draft_logits[:bs, :gamma].float() / d_temp
        if draft_lse is not None:
            d_log_q = d - draft_lse[:bs, :gamma].float().unsqueeze(-1)
        else:
            d_log_q = torch.log_softmax(d, -1)
        log_q = torch.full((bs, gamma, vocab), float("-inf"), device=d.device)
        if draft_vocab_orig_to_sub is not None:
            o2s = draft_vocab_orig_to_sub.to(device=d.device, dtype=torch.int64)
            valid_v = (o2s >= 0) & (o2s < d.shape[-1])
            log_q[..., valid_v] = d_log_q[..., o2s[valid_v]]
        else:
            log_q[..., : d.shape[-1]] = d_log_q[..., :vocab]
    else:
        log_q = torch.full((bs, gamma, vocab), float("-inf"), device=log_p.device)
        log_q.scatter_(-1, candidates[:, 1:].unsqueeze(-1), 0.0)
    coins = torch.rand((bs, gamma), generator=gen, device=candidates.device)
    gumbel = -torch.log(
        -torch.log(torch.rand((bs, vocab), generator=gen, device=candidates.device))
    )
    tokens = candidates[:, 1:].long()
    lp = log_p[:, :gamma].gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    lq = log_q.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    ok = (lq > float("-inf")) & (lp > torch.log(coins.clamp_min(4.6566127342e-10)) + lq)
    if is_compact:
        step_idx = torch.arange(gamma, device=candidates.device).unsqueeze(0)
        ok = ok & (step_idx < vlens.unsqueeze(1))
    raw = torch.cumprod(ok.int(), dim=-1).sum(-1).int()
    rows = torch.arange(bs, device=candidates.device)
    lp_rej = log_p[rows, raw.long().clamp_max(gamma)]
    lq_rej = torch.cat([log_q, log_q[:, :1]], 1)[rows, raw.long().clamp_max(gamma)]
    residual = torch.where(
        raw.unsqueeze(-1) == gamma,
        lp_rej,
        torch.where(
            lq_rej < lp_rej,
            lp_rej + torch.log1p(-torch.exp(lq_rej - lp_rej)),
            float("-inf"),
        ),
    )
    bonus = (residual + gumbel).argmax(-1)
    if cutoff_verify_lens is not None:
        cap = (cutoff_verify_lens.to(raw.device).int() - 1).clamp_min(0)
        capped = torch.minimum(raw, cap)
    else:
        capped = raw
    capped_bonus = candidates.gather(
        1, (capped.long() + 1).clamp_max(gamma).unsqueeze(-1)
    ).squeeze(-1)
    bonus = torch.where(capped < raw, capped_bonus, bonus)
    if is_compact:
        zero_mask = vlens <= 0
        capped = torch.where(zero_mask, torch.zeros_like(capped), capped)
        bonus = torch.where(zero_mask, torch.zeros_like(bonus), bonus)
        raw = torch.where(zero_mask, torch.zeros_like(raw), raw)
    noise.counter.add_(1)
    return capped, bonus.long(), raw - capped
