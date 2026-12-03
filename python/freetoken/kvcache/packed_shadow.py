"""Packed-shadow bookkeeping: dense full-KV pages whose packed (rot-Q4) copy lives in a
CsaStore-style shadow can be released back to the allocator once every full-layer slab has
packed them.

This is the freetoken-side half of the packed-pool design
(inkling-longctx/docs/packed-pool-design.md): the pool owns the per-page lifecycle state
and the byte accounting; the CacheManager owns the actual free-list policy (quarantine vs
ring) through a release sink registered at construction. Nothing here reads or writes the
dense rows themselves -- releasing a page changes bookkeeping (and, via the sink, allocator
state), never the bytes, so the stock-kernel fallback and parity paths stay correct in the
default quarantine mode.

Vocabulary:
* *slot*   - one full-pool token id (pool-wide, shared by every full layer);
* *pack page* - the release granularity: ``pack_size`` consecutive slots, which the pool
  sets to the ENGINE page size (the CacheManager's free-list unit). Coverage/refcount
  granularity is the token: an engine page is releasable only when EVERY slab has packed
  EVERY one of its tokens, so CSA pack boundaries (the arm's P) need not align with it;
* engine pages (``CacheManager.page_size``) are the manager's concern: the sink receives
  the raw token ids of a released pack page and applies its own page arithmetic.

Slab refcount: the full pool is one slot space shared by all full layers and the arm packs
one layer at a time (one CsaStore per layer slab), so a page's dense rows may only be
released after the LAST full layer packs it.
"""
from __future__ import annotations

import os

import torch

# Pack-page states. DENSE pages are ordinary allocated pages; PACKED pages have every
# token packed in every full slab but are still logically owned (dense rows intact);
# RELEASED pages have been handed to the release sink.
PAGE_DENSE, PAGE_PACKED, PAGE_RELEASED = 0, 1, 2


def packed_shadow_enabled() -> bool:
    """Opt-in switch: FREETOKEN_PACKED_SHADOW=1 builds the shadow on pool construction."""
    raw = os.environ.get("FREETOKEN_PACKED_SHADOW", "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


class PackedShadow:
    """Per-pack-page packed coverage over a full-KV pool's slot space.

    ``n_slabs`` is the number of full-layer slabs sharing the pool (all of them must pack
    a page before it is releasable). Token ids are pool-wide slot ids; pack pages are
    ``slot // pack_size``.
    """

    def __init__(self, num_tokens: int, pack_size: int, n_slabs: int,
                 device: torch.device) -> None:
        assert pack_size >= 1 and n_slabs >= 1
        assert num_tokens % pack_size == 0, "the full pool is pack-page granular by construction"
        self.num_tokens = num_tokens
        self.pack_size = pack_size
        self.n_slabs = n_slabs
        self.num_pages = num_tokens // pack_size
        self.device = device
        # packed[slab, token]: has THIS slab packed this token (per-tenure; reset on realloc).
        self.packed = torch.zeros((n_slabs, num_tokens), dtype=torch.bool, device=device)
        # page_state: DENSE -> PACKED (all slabs, all tokens) -> RELEASED.
        self.page_state = torch.full((self.num_pages,), PAGE_DENSE, dtype=torch.uint8, device=device)
        # Byte accounting for the pool's full group (set by the owning pool).
        self.bytes_per_token = 0
        # Release sink: callable(tokens tensor) registered by the CacheManager. The tokens
        # span whole pack pages; the sink applies its own engine-page arithmetic.
        self.release_sink = None
        # Stats (monotonic over the pool's lifetime, across re-tenures).
        self.stats = {"pages_packed": 0, "pages_released": 0, "tokens_packed": 0,
                      "tokens_released": 0, "bytes_released": 0, "re_tenured_tokens": 0}

    # ---- seal path (called from the pool's seal_packed) --------------------

    def mark_packed(self, slab: int, slots: torch.Tensor) -> torch.Tensor:
        """Record ``slots`` as packed in ``slab``; return the pack-page bases that just
        became fully covered (every slab x every token) and were still unreleased.

        Idempotent per (slab, token) tenure: re-sealing an already-packed slot is a no-op,
        so the arm can hand over overlapping ranges without double counting.
        """
        assert 0 <= slab < self.n_slabs, f"slab {slab} outside [0, {self.n_slabs})"
        if slots.numel() == 0:
            return slots[:0]
        s = slots.to(torch.int64).reshape(-1).to(self.device)
        if s.numel() and (int(s.min()) < 0 or int(s.max()) >= self.num_tokens):
            raise ValueError(f"seal slots outside the full pool: [{int(s.min())}, {int(s.max())}]")
        row = self.packed[slab]
        new = ~row[s]
        new_slots = s[new]
        if new_slots.numel():
            row[new_slots] = True
            self.stats["tokens_packed"] += int(new_slots.numel())
        # Fully-covered pack pages: every token packed in every slab, still not RELEASED.
        coverage = self.packed.all(dim=0)                    # [num_tokens] bool
        page_cov = coverage.view(self.num_pages, self.pack_size).all(dim=1)
        candidates = page_cov & (self.page_state != PAGE_RELEASED)
        page_ids = candidates.nonzero(as_tuple=False).flatten()
        if page_ids.numel():
            self.page_state[page_ids] = PAGE_PACKED
            self.stats["pages_packed"] += int(page_ids.numel())
        return (page_ids * self.pack_size).to(torch.int64)

    def release_pages(self, page_bases: torch.Tensor) -> torch.Tensor:
        """Transition PACKED pack pages to RELEASED and hand their tokens to the sink (if
        registered). Returns the released token ids (empty when nothing was releasable --
        including the no-sink case, where pages stay PACKED_HELD and only stats advance)."""
        if page_bases.numel() == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        ids = page_bases.to(torch.int64).reshape(-1).to(self.device) // self.pack_size
        eligible = self.page_state[ids] == PAGE_PACKED
        ids = ids[eligible]
        n = int(ids.numel())
        if n == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        self.page_state[ids] = PAGE_RELEASED
        self.stats["pages_released"] += n
        self.stats["tokens_released"] += n * self.pack_size
        self.stats["bytes_released"] += n * self.pack_size * self.bytes_per_token
        tokens = (ids[:, None] * self.pack_size
                  + torch.arange(self.pack_size, dtype=torch.int64, device=self.device)[None, :]).flatten()
        if self.release_sink is not None:
            self.release_sink(tokens)
        return tokens

    # ---- allocator handshake -----------------------------------------------

    def reset_tokens(self, tokens: torch.Tensor) -> None:
        """Allocator re-alloc: re-tenured tokens start DENSE again (per-tenure state). The
        affected pack pages fall back to DENSE unless every token is still covered."""
        if tokens.numel() == 0:
            return
        t = tokens.to(torch.int64).reshape(-1).to(self.device)
        t = t[(t >= 0) & (t < self.num_tokens)]
        if t.numel() == 0:
            return
        self.stats["re_tenured_tokens"] += int(t.numel())
        self.packed[:, t] = False
        pages = torch.unique(t // self.pack_size)
        coverage = self.packed.all(dim=0)
        page_cov = coverage.view(self.num_pages, self.pack_size).all(dim=1)
        # A released page that got a token back is re-tenured: it is DENSE again unless the
        # remaining slabs' coverage somehow still covers it (cannot happen for a genuinely
        # re-allocated token, but keep the state machine total).
        self.page_state[pages] = torch.where(
            page_cov[pages],
            self.page_state[pages],
            torch.tensor(PAGE_DENSE, dtype=torch.uint8, device=self.device),
        )

    def dense_page_count(self) -> int:
        return int((self.page_state == PAGE_DENSE).sum())

    def packed_held_pages(self) -> int:
        return int((self.page_state == PAGE_PACKED).sum())

    def released_pages(self) -> int:
        return int((self.page_state == PAGE_RELEASED).sum())
