"""Packed-shadow: dense-page release for the CSA packed far region.

CPU-only. Covers the allocator-visible contract of the shadow pool: a page's pool memory
is returned after seal (ring: immediately at seal; quarantine: via the normal finish
free), coverage is per full-layer slab (release only after the LAST full layer packs),
idempotent re-seal, reset on re-tenure, and the ring-mode double-free guard in _free.
"""
from __future__ import annotations

import pytest
import torch


def _patch_tp(monkeypatch) -> None:
    from freetoken.distributed.info import DistributedInfo

    monkeypatch.setattr(
        "freetoken.kvcache.hybrid_swa_pool.get_tp_info",
        lambda: DistributedInfo(rank=0, size=1),
    )
    # The shadow is opt-in at pool construction (the production switch).
    monkeypatch.setenv("FREETOKEN_PACKED_SHADOW", "1")


def _specs():
    from freetoken.models.config import KVCacheGroupSpec

    # TWO full layers -> two slabs sharing one slot space (the refcount case).
    return (
        KVCacheGroupSpec(name="full", layer_ids=(1, 3), num_kv_heads=1, head_dim=8, sliding_window=None),
        KVCacheGroupSpec(name="swa", layer_ids=(0, 2), num_kv_heads=1, head_dim=8, sliding_window=4),
    )


def _pool(num_full_pages=2, page_size=4, num_swa=4):
    from freetoken.kvcache.hybrid_swa_pool import HybridSWAKVCache

    return HybridSWAKVCache(
        groups=_specs(),
        num_layers=4,
        num_full_pages=num_full_pages,  # x page_size = the full pool's token capacity
        page_size=page_size,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        num_swa_tokens=num_swa,
    )


def _manager(pool, num_pages=2, page_size=4, monkeypatch=None, mode=None):
    from freetoken.scheduler.cache import CacheManager

    if mode is not None:
        monkeypatch.setenv("FREETOKEN_PACKED_FREE_MODE", mode)
    page_table = torch.zeros(2, num_pages * page_size, dtype=torch.int32)
    return CacheManager(num_pages, page_size, page_table, "naive", swa_pool=pool)


def _t(*xs):
    return torch.tensor(xs, dtype=torch.int32)


def test_sink_registered_and_bytes_per_token(monkeypatch):
    _patch_tp(monkeypatch)
    pool = _pool(num_full_pages=2, page_size=4)
    manager = _manager(pool)
    shadow = pool.packed_shadow
    assert shadow is not None
    assert shadow.num_tokens == 8 and shadow.n_slabs == 2 and shadow.pack_size == 4
    # sink wired by the manager at construction
    assert shadow.release_sink == manager.free_packed_pages
    # full group: 2 layers x 1 head x 8 dim x 2 (K,V) x 2 B = 64 B/token
    assert shadow.bytes_per_token == pool._full_bytes_per_token()
    assert shadow.bytes_per_token == 64


def test_ring_seal_returns_page_after_last_slab(monkeypatch):
    _patch_tp(monkeypatch)
    pool = _pool(num_full_pages=2, page_size=4)
    manager = _manager(pool, monkeypatch=monkeypatch, mode="ring")
    manager._allocate(1)                       # page 0 (tokens 0..3) in use
    assert len(manager.free_slots) == 1
    shadow = pool.packed_shadow

    # first slab only: nothing releasable, nothing freed
    assert pool.seal_packed(0, _t(0, 1, 2, 3)) == 0
    assert len(manager.free_slots) == 1
    # second slab, partial page: still nothing (page 0 needs ALL its tokens in BOTH slabs)
    assert pool.seal_packed(1, _t(0, 1, 2)) == 0
    assert len(manager.free_slots) == 1
    # last token of page 0 in the last slab -> released to the free list immediately
    assert pool.seal_packed(1, _t(3)) == 1
    assert len(manager.free_slots) == 2
    assert 0 in manager._packed_ring_freed
    assert manager.packed_stats["ring_freed_pages"] == 1
    assert shadow.stats["bytes_released"] == 4 * 64
    assert shadow.released_pages() == 1


def test_ring_finish_free_does_not_double_free(monkeypatch):
    _patch_tp(monkeypatch)
    pool = _pool(num_full_pages=2, page_size=4)
    manager = _manager(pool, monkeypatch=monkeypatch, mode="ring")
    manager._allocate(1)
    pool.seal_packed(0, _t(0, 1, 2, 3))
    pool.seal_packed(1, _t(0, 1, 2, 3))
    assert len(manager.free_slots) == 2        # page 0 back at seal time
    # the finish free still names page 0's tokens in the request's row: must be skipped
    manager._free(_t(0, 1, 2, 3))
    assert len(manager.free_slots) == 2
    assert 0 not in manager._packed_ring_freed  # tenure over, set pruned
    # integrity: free list accounts every page exactly once
    manager.check_integrity()


def test_quarantine_defers_to_finish_free(monkeypatch):
    _patch_tp(monkeypatch)
    pool = _pool(num_full_pages=2, page_size=4)
    manager = _manager(pool, monkeypatch=monkeypatch, mode="quarantine")
    manager._allocate(1)
    assert pool.seal_packed(0, _t(0, 1, 2, 3)) == 0
    assert pool.seal_packed(1, _t(0, 1, 2, 3)) == 1
    # bookkeeping only: dense rows intact, free list untouched, no ring set
    assert len(manager.free_slots) == 1
    assert manager._packed_ring_freed == set()
    assert manager.packed_stats["seal_released_pages"] == 1
    # the normal finish free returns the page exactly once
    manager._free(_t(0, 1, 2, 3))
    assert len(manager.free_slots) == 2
    manager.check_integrity()


def test_reseal_is_idempotent(monkeypatch):
    _patch_tp(monkeypatch)
    pool = _pool(num_full_pages=2, page_size=4)
    _manager(pool, monkeypatch=monkeypatch, mode="quarantine")
    pool.seal_packed(0, _t(0, 1, 2, 3))
    assert pool.seal_packed(0, _t(0, 1, 2, 3)) == 0
    assert pool.seal_packed(1, _t(0, 1, 2, 3)) == 1
    assert pool.seal_packed(1, _t(0, 1, 2, 3)) == 0
    shadow = pool.packed_shadow
    assert shadow.stats["tokens_packed"] == 8  # 4 tokens x 2 slabs, counted once each
    assert shadow.stats["pages_released"] == 1


def test_reset_on_retenure(monkeypatch):
    _patch_tp(monkeypatch)
    pool = _pool(num_full_pages=2, page_size=4)
    _manager(pool, monkeypatch=monkeypatch, mode="ring")
    pool.seal_packed(0, _t(0, 1, 2, 3))
    pool.seal_packed(1, _t(0, 1, 2, 3))
    shadow = pool.packed_shadow
    assert shadow.released_pages() == 1
    # allocator hands the page out again -> per-tenure state restarts DENSE
    shadow.reset_tokens(_t(0, 1, 2, 3))
    assert shadow.dense_page_count() == 2
    assert shadow.stats["re_tenured_tokens"] == 4
    # and the page can be sealed (and freed) again on the new tenure
    pool.seal_packed(0, _t(0, 1, 2, 3))
    assert pool.seal_packed(1, _t(0, 1, 2, 3)) == 1
    assert shadow.stats["pages_released"] == 2


def test_seal_rejects_out_of_range_slots(monkeypatch):
    _patch_tp(monkeypatch)
    pool = _pool(num_full_pages=2, page_size=4)
    _manager(pool)
    with pytest.raises(ValueError):
        pool.seal_packed(0, _t(8))


def test_manager_allocate_resets_shadow_state(monkeypatch):
    _patch_tp(monkeypatch)
    pool = _pool(num_full_pages=2, page_size=4)
    manager = _manager(pool, monkeypatch=monkeypatch, mode="ring")
    manager._allocate(1)
    pool.seal_packed(0, _t(0, 1, 2, 3))
    pool.seal_packed(1, _t(0, 1, 2, 3))
    shadow = pool.packed_shadow
    assert shadow.released_pages() == 1
    # re-allocate the released page 0 (free list is [page1, page0] after the seal free)
    assert int(manager._allocate(1)[0]) == 4
    assert int(manager._allocate(1)[0]) == 0
    assert shadow.dense_page_count() == 2      # reset by _allocate's shadow handshake
    assert manager._packed_ring_freed == set()  # re-tenured page left the released set
