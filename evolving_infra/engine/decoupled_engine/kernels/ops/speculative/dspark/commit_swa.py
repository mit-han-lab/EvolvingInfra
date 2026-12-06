"""Translate committed cache locations to the draft SWA pool."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compact_row_map_kernel(
    VERIFY_LENS,
    EXTEND_START_OUT,
    ROW_TO_REQ_OUT,
    ROW_WITHIN_OUT,
    BS,
    NUM_ROWS,
    BLOCK_ROW: tl.constexpr,
    BLOCK_BS: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.arange(0, BLOCK_BS)
    bmask = b < BS
    vl = tl.load(VERIFY_LENS + b, mask=bmask, other=0).to(tl.int32)
    incl = tl.cumsum(vl, axis=0)
    excl = incl - vl
    real_total = tl.sum(vl, axis=0)
    if pid == 0:
        tl.store(EXTEND_START_OUT + b, excl, mask=bmask)

    offs = pid * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    rmask = offs < NUM_ROWS
    valid = rmask & (offs < real_total)
    has_tok = bmask & (vl > 0)
    started = (excl[None, :] <= offs[:, None]) & has_tok[None, :]
    req = tl.max(tl.where(started, b[None, :], -1), axis=1)
    start = tl.max(tl.where(started, excl[None, :], 0), axis=1)
    row_req = tl.where(valid, req, -1).to(tl.int32)
    row_within = tl.where(valid, offs - start, 0).to(tl.int32)
    tl.store(ROW_TO_REQ_OUT + offs, row_req, mask=rmask)
    tl.store(ROW_WITHIN_OUT + offs, row_within, mask=rmask)


def build_compact_row_map(
    verify_lens: torch.Tensor,
    num_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """From per-slot ``verify_lens`` [bs] (>=0, 0 on padded slots), build
    ``(extend_start_loc [bs], row_to_req [num_rows], row_within [num_rows])``
    in int32. Padded compact rows beyond ``sum(verify_lens)`` get ``row_to_req=-1``."""
    bs = int(verify_lens.numel())
    device = verify_lens.device
    vl = verify_lens.to(torch.int32).contiguous()
    if verify_lens.is_cuda and bs <= 1024 and num_rows > 0:
        extend_start_loc = torch.empty((bs,), dtype=torch.int32, device=device)
        row_to_req = torch.empty((num_rows,), dtype=torch.int32, device=device)
        row_within = torch.empty((num_rows,), dtype=torch.int32, device=device)
        block_bs = triton.next_power_of_2(max(bs, 1))
        block_row = 64 if block_bs <= 256 else 32
        grid = (triton.cdiv(num_rows, block_row),)
        _compact_row_map_kernel[grid](
            vl,
            extend_start_loc,
            row_to_req,
            row_within,
            bs,
            num_rows,
            BLOCK_ROW=block_row,
            BLOCK_BS=block_bs,
        )
        return extend_start_loc, row_to_req, row_within

    vl64 = vl.to(torch.int64)
    incl = torch.cumsum(vl64, dim=0)
    excl = incl - vl64
    real_total = incl[-1] if bs > 0 else torch.zeros((), dtype=torch.int64, device=device)
    rows = torch.arange(num_rows, dtype=torch.int64, device=device)
    valid = rows < real_total
    if bs > 0:
        req = torch.searchsorted(incl, rows, right=True).clamp(max=bs - 1)
        within = rows - excl[req]
        row_to_req = torch.where(valid, req, torch.full_like(req, -1)).to(torch.int32)
        row_within = torch.where(valid, within, torch.zeros_like(within)).to(torch.int32)
    else:
        row_to_req = torch.full((num_rows,), -1, dtype=torch.int32, device=device)
        row_within = torch.zeros((num_rows,), dtype=torch.int32, device=device)
    return excl.to(torch.int32), row_to_req, row_within


@triton.jit
def _committed_swa_locations(
    LOC,
    MAP,
    LENS,
    OUT,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    MAP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(LENS + i // WIDTH, i < N, other=0)
    committed = (i < N) & (i % WIDTH < length)
    loc = tl.load(LOC + i, committed, other=0).to(tl.int64)
    # Preserve torch indexing for an unused negative location.
    loc = tl.where(loc < 0, loc + MAP_SIZE, loc)
    swa = tl.load(MAP + loc, committed, other=-1).to(tl.int32)
    tl.store(OUT + i, swa, i < N)


def committed_swa_locations(cache_loc, full_to_swa_mapping, commit_lens, width):
    assert cache_loc.numel() == commit_lens.numel() * width
    out = torch.empty_like(cache_loc, dtype=torch.int32)
    if cache_loc.numel():
        _committed_swa_locations[(triton.cdiv(cache_loc.numel(), 256),)](
            cache_loc,
            full_to_swa_mapping,
            commit_lens,
            out,
            cache_loc.numel(),
            width,
            full_to_swa_mapping.numel(),
            256,
        )
    return out


@triton.jit
def _committed_swa_locations_compact(
    LOC,
    MAP,
    LENS,
    ROW_TO_REQ,
    ROW_WITHIN,
    OUT,
    N: tl.constexpr,
    MAP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    req = tl.load(ROW_TO_REQ + i, mask=mask, other=-1).to(tl.int64)
    within = tl.load(ROW_WITHIN + i, mask=mask, other=0).to(tl.int32)
    in_req = mask & (req >= 0)
    length = tl.load(LENS + req, mask=in_req, other=0).to(tl.int32)
    committed = in_req & (within < length)
    loc = tl.load(LOC + i, mask=committed, other=0).to(tl.int64)
    loc = tl.where(loc < 0, loc + MAP_SIZE, loc)
    swa = tl.load(MAP + loc, mask=committed, other=-1).to(tl.int32)
    tl.store(OUT + i, swa, mask=mask)


def committed_swa_locations_compact(
    cache_loc: torch.Tensor,
    full_to_swa_mapping: torch.Tensor,
    commit_lens: torch.Tensor,
    row_to_req: torch.Tensor,
    row_within: torch.Tensor,
) -> torch.Tensor:
    """Compact ragged variant of ``committed_swa_locations`` over ``M`` packed rows."""
    n = int(cache_loc.numel())
    assert row_to_req.numel() == n and row_within.numel() == n
    if cache_loc.is_cuda and n > 0:
        out = torch.empty_like(cache_loc, dtype=torch.int32)
        _committed_swa_locations_compact[(triton.cdiv(n, 256),)](
            cache_loc.contiguous(),
            full_to_swa_mapping,
            commit_lens.contiguous(),
            row_to_req.contiguous(),
            row_within.contiguous(),
            out,
            n,
            full_to_swa_mapping.numel(),
            256,
        )
        return out
    if n == 0:
        return torch.empty_like(cache_loc, dtype=torch.int32)
    req = row_to_req.to(torch.int64)
    in_req = req >= 0
    clen = commit_lens.to(torch.int32)[req.clamp_min(0)]
    committed = in_req & (row_within.to(torch.int32) < clen)
    loc = cache_loc.to(torch.int64)
    map_size = int(full_to_swa_mapping.numel())
    loc = torch.where(loc < 0, loc + map_size, loc)
    mapped = full_to_swa_mapping[loc.clamp(0, max(map_size - 1, 0))].to(torch.int32)
    return torch.where(committed, mapped, torch.full_like(mapped, -1))


@triton.jit
def _committed_ring_swa_locations_compact(
    REQ_POOL_INDICES,
    POSITIONS,
    LENS,
    ROW_TO_REQ,
    ROW_WITHIN,
    OUT,
    N: tl.constexpr,
    RING_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    req = tl.load(ROW_TO_REQ + i, mask=mask, other=-1).to(tl.int64)
    within = tl.load(ROW_WITHIN + i, mask=mask, other=0).to(tl.int32)
    in_req = mask & (req >= 0)
    length = tl.load(LENS + req, mask=in_req, other=0).to(tl.int32)
    committed = in_req & (within < length)
    slot = tl.load(REQ_POOL_INDICES + req, mask=committed, other=0).to(tl.int64)
    pos = tl.load(POSITIONS + i, mask=committed, other=0).to(tl.int64)
    swa = tl.where(committed, (slot * RING_SIZE + pos % RING_SIZE).to(tl.int32), -1)
    tl.store(OUT + i, swa, mask=mask)


def committed_ring_swa_locations_compact(
    req_pool_indices: torch.Tensor,
    positions: torch.Tensor,
    commit_lens: torch.Tensor,
    row_to_req: torch.Tensor,
    row_within: torch.Tensor,
    ring_size: int,
) -> torch.Tensor:
    """Compact ragged SWA-ring rows (``req_slot * ring_size + pos % ring_size``), -1 if uncommitted."""
    n = int(positions.numel())
    assert row_to_req.numel() == n and row_within.numel() == n
    if positions.is_cuda and n > 0:
        out = torch.empty((n,), dtype=torch.int32, device=positions.device)
        _committed_ring_swa_locations_compact[(triton.cdiv(n, 256),)](
            req_pool_indices.contiguous(),
            positions.contiguous(),
            commit_lens.contiguous(),
            row_to_req.contiguous(),
            row_within.contiguous(),
            out,
            n,
            int(ring_size),
            256,
        )
        return out
    if n == 0:
        return torch.empty((0,), dtype=torch.int32, device=positions.device)
    req = row_to_req.to(torch.int64)
    in_req = req >= 0
    clen = commit_lens.to(torch.int32)[req.clamp_min(0)]
    committed = in_req & (row_within.to(torch.int32) < clen)
    slots = req_pool_indices.to(torch.int64)[req.clamp_min(0)]
    pos = positions.to(torch.int64)
    loc = (slots * int(ring_size) + pos % int(ring_size)).to(torch.int32)
    return torch.where(committed, loc, torch.full_like(loc, -1))
