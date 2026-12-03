"""Native CSA serving path for inkling2 global layers (decode only).

This is the config-driven wiring of the CSA serving profile into the engine:
``EngineConfig.csa_page_tokens`` / ``csa_page_budget`` (plus the rescore knobs)
enable it, and :func:`install_csa` installs the decode hook into
``freetoken.models.inkling2.attention`` -- the attention module consults the
hook directly, so nothing is monkeypatched from outside the engine.

Contract of the hook (see attention.py): called with exactly the stock
``decode_attention`` argument list; returns True when it wrote ``out`` (the CSA
branch, or its own stock fallback), False to run the stock kernel (SWA layers,
whose whole history lives inside the exact recent window).

Byte safety: with the ``csa_*`` keys at their defaults the hook is never
installed and the attention module's code path is unchanged; when installed,
every non-CSA route (SWA layers, multi-row decode batches, any internal error)
calls the stock kernel with the same arguments.

The CSA math (rot-Q4 page codec, page extrema, sparse far kernel, softmax
merge) stays in the inkling-longctx repo's frozen codec stack
(``inkling_longctx`` kernels + the ``tools.model_bench.csa`` glue, the same
module the bench patch layer and the smoke script drive); the inkling-longctx
root must be importable (PYTHONPATH) when CSA is enabled. All of that is
imported lazily INSIDE ``install_csa`` -- engine-build time, CUDA already
initialized -- so importing freetoken or this module never touches CUDA.
"""
from __future__ import annotations

import os
from typing import Any

import torch


_RING = os.environ.get("FREETOKEN_PACKED_FREE_MODE", "") == "ring"


def _rows_view(cache: torch.Tensor, idx: torch.Tensor, lo: int, hi: int):
    """Rows ``idx[lo:hi]`` of the KV cache without a gather copy.

    ``_csa_decode`` asserts ``idx`` is a contiguous ascending run
    (``idx[i] == idx[0] + i``), so ``index_select(0, idx[lo:hi])`` reads exactly
    the contiguous physical rows ``idx[lo] .. idx[hi-1]`` -- a plain ``narrow``
    view of the same memory, byte-identical, with no copy kernel. Falls back to
    index_select for non-contiguous caches.
    """
    if lo >= hi:
        return cache.narrow(0, 0, 0)
    if not cache.is_contiguous():
        return cache.index_select(0, idx[lo:hi])
    return cache.narrow(0, int(idx[lo]), hi - lo)


def _rows_gather(cache: torch.Tensor, idx: torch.Tensor, lo: int, hi: int):
    """Rows ``idx[lo:hi]`` via an explicit gather -- the ring-mode path.

    With ``FREETOKEN_PACKED_FREE_MODE=ring`` the pool recycles released pages
    immediately, so ``kv_indices`` stops being an ascending run and the narrow
    fast path would read the wrong rows. ``index_select`` is correct for any
    slot list whose live rows are intact.
    """
    return cache.index_select(0, idx[lo:hi])


class _NoTimer:
    """No-op stand-in for the bench Timer the glue functions require.

    The glue's branch functions take a timer and call start/stop around every
    kernel; a no-op keeps the serving hot path free of CUDA events (a real
    timer would either sync per step or accumulate events forever).
    """

    def start(self, name: str) -> None:  # noqa: D102
        pass

    def stop(self) -> None:  # noqa: D102
        pass


class CsaDecoder:
    """Per-engine CSA decode state: stores, seal bookkeeping, counters."""

    def __init__(self, page_tokens: int, page_budget: int,
                 rescore_top: int = 0, rescore_samples: int = 8) -> None:
        # Lazily imported by install_csa (CUDA already initialized there).
        from tools.model_bench import csa as glue

        self.glue = glue
        self.page_tokens = int(page_tokens)
        self.page_budget = int(page_budget)
        self.rescore_top = int(rescore_top)
        self.rescore_samples = int(rescore_samples)
        self.counts = {"decode": 0, "decode_swa": 0, "fallback": 0}
        self.notes: list[str] = []
        self.seal_released_pages = 0
        self.stores: dict[tuple[int, int], Any] = {}
        self._last_n: dict[tuple[int, int], int] = {}
        self._seal_cut: dict[tuple[int, int], int] = {}
        self._slab: dict[tuple[int, int], int] = {}
        self._rows = _rows_gather if _RING else _rows_view
        self.timer = _NoTimer()
        self._r_k, self._r_v = glue.rotations(torch.device("cuda"))

    # -- engine telemetry ----------------------------------------------------
    def stats_line(self) -> str:
        c = self.counts
        return (f"CSA decode: steps {c['decode']}, swa-pass {c['decode_swa']}, "
                f"fallbacks {c['fallback']}, seal_released_pages {self.seal_released_pages}")

    def _note(self, msg: str) -> None:
        if len(self.notes) < 12:
            self.notes.append(msg)

    # -- packed-pool seal ----------------------------------------------------
    def _seal_release(self, key, k_cache, idx, lo: int, cut: int) -> None:
        """Tell the engine's packed shadow that slots [lo, cut) of this layer's
        slab carry a packed copy, so engine pages fully covered in EVERY full
        layer get released to the allocator. No-op unless the engine pool was
        built with FREETOKEN_PACKED_SHADOW=1; ``seal_packed`` is idempotent per
        (slab, token)."""
        try:
            from freetoken.core import get_global_ctx

            pool = get_global_ctx().kv_cache
            seal = getattr(pool, "seal_packed", None)
            if seal is None:
                return
            slab = self._slab.get(key)
            if slab is None:
                slab = pool.full_slab_index(k_cache)
                if slab is None:
                    return                      # not a full-group slab: nothing to seal
                self._slab[key] = slab
            self.seal_released_pages += seal(slab, idx[lo:cut])
        except Exception as exc:                                   # noqa: BLE001
            self._note(f"packed-seal skipped: {type(exc).__name__}: {exc}")

    # -- hook ----------------------------------------------------------------
    def __call__(self, q, k_cache, v_cache, gate, bias, sinks, kv_indptr,
                 kv_indices, sm_scale, sliding_window, rel_extent, out,
                 **quant) -> bool:
        if sliding_window is not None:            # SWA layer: whole history is local
            self.counts["decode_swa"] += 1
            return False
        if int(q.shape[0]) != 1:
            self.counts["fallback"] += 1
            self._stock(q, k_cache, v_cache, gate, bias, sinks, kv_indptr,
                        kv_indices, sm_scale, sliding_window, rel_extent, out, **quant)
            return True
        try:
            self._csa_decode(q, k_cache, v_cache, gate, bias, sinks,
                             kv_indptr, kv_indices, sm_scale, out, quant)
            self.counts["decode"] += 1
        except Exception as exc:                                   # noqa: BLE001
            self.counts["fallback"] += 1
            self._note(f"CSA fallback at T=1: {type(exc).__name__}: {exc}")
            self._stock(q, k_cache, v_cache, gate, bias, sinks, kv_indptr,
                        kv_indices, sm_scale, sliding_window, rel_extent, out, **quant)
        return True

    def _stock(self, q, k_cache, v_cache, gate, bias, sinks, kv_indptr,
               kv_indices, sm_scale, sliding_window, rel_extent, out,
               **quant) -> None:
        from freetoken.kernel.triton.inkling2 import decode_attention

        decode_attention(q, k_cache, v_cache, gate, bias, sinks, kv_indptr,
                         kv_indices, sm_scale, sliding_window, rel_extent, out,
                         **quant)

    # -- CSA decode (lifted from the bench arm's _csa_decode, minus the
    #    bench-only parity scratch and CUDA-event timers) ---------------------
    def _csa_decode(self, q, k_cache, v_cache, gate, bias, sinks, kv_indptr,
                    kv_indices, sm_scale, out, quant) -> None:
        from freetoken.core import get_global_ctx

        glue = self.glue
        P = self.page_tokens
        idx = kv_indices.reshape(-1).to(torch.int64)
        n = int(idx.numel())
        if n < 2:
            raise RuntimeError("history shorter than 2 rows")
        steps = idx[1:] - idx[:-1]
        if not _RING and (not bool((steps == 1).all())
                          or int(idx[0]) != int(idx[-1]) - (n - 1)):
            raise RuntimeError("kv_indices is not a contiguous ascending run; "
                               "the CSA store assumes one packed request per cache")
        # ring mode: released pages recycle, so kv_indices is an arbitrary slot
        # list; the gather row path above is correct for any slot list whose
        # live rows are intact.

        key = (k_cache.data_ptr(), v_cache.data_ptr())
        store = self.stores.get(key)
        # Rebuild only when n SHRANK (new request on a recycled slab / rewind)
        # or the packed data would overrun the cache. ``n == _last_n`` is the
        # same visit's next bias window (extend) -- it must KEEP the store.
        if store is None or n < self._last_n.get(key, 0) or n < store.n_packed * P:
            store = glue.CsaStore(P, device=k_cache.device)
            self.stores[key] = store
            self._seal_cut[key] = 0
        self._last_n[key] = n

        ctx = get_global_ctx()
        pos = getattr(ctx.batch, "positions", None)
        if pos is not None and int(pos.numel()) == 1:
            q_pos = pos.reshape(-1).to(torch.int64)
        else:
            q_pos = torch.tensor([n - 1], dtype=torch.int64, device=idx.device)
        # c(t) is pure integer arithmetic over ONE position: take t from the
        # host int we already need (base), compute c on the host, and build
        # the device-side cutoff tensor with partition_cutoff directly on
        # q_pos (no roundtrip).
        base = int(q_pos[0]) - (n - 1)
        pos_hist = torch.arange(base, base + n, dtype=torch.int64, device=idx.device)
        t_now = base + (n - 1)
        W = glue.W_RECENT
        cut = P * max(0, (t_now + 1 - W) // P)        # P*floor((t+1-W)/P), t>=0
        cut = max(0, min(cut, (n // P) * P))          # only whole pages are sealed
        cutoffs_dev = glue.partition_cutoff(q_pos, P, W)   # device tensor, no sync

        # -- pack the pages that just fell out of the exact window ----------
        if cut > store.n_packed * P:
            lo = store.n_packed * P
            k_rows = self._rows(k_cache, idx, lo, cut)
            v_rows = self._rows(v_cache, idx, lo, cut)
            store.pack_from(k_rows, v_rows, cut // P)

        # -- packed-pool seal: hand the just-packed slots to the engine's shadow
        #    pool (fires only once EVERY full layer has packed the page) ------
        if cut > self._seal_cut.get(key, 0):
            lo_seal = self._seal_cut.get(key, 0)
            self._seal_cut[key] = cut
            self._seal_release(key, k_cache, idx, lo_seal, cut)

        # -- far branch (packed, sparse) ------------------------------------
        O_far = L_far = None
        if store.n_packed > 0:
            O_far, L_far, _meta = glue.far_branch(
                q, store, q_pos, sm_scale, self.page_budget, self._r_k,
                self._r_v, cutoffs_dev, self.timer, sparse=True,
                topup=0, topup_seed=t_now,
                rescore_top=self.rescore_top,
                rescore_samples=self.rescore_samples, rescore_seed=t_now)

        # -- exact recent branch --------------------------------------------
        k_rec = self._rows(k_cache, idx, cut, n)
        v_rec = self._rows(v_cache, idx, cut, n)
        O_rec, L_rec = glue.recent_branch(q, k_rec, v_rec, pos_hist[cut:n], q_pos,
                                          bias, sinks, sm_scale, self.timer)
        O, _L = glue.merge(O_far, L_far, O_rec, L_rec, self.timer)

        rows = O.permute(1, 0, 2).reshape(int(q.shape[0]), -1)
        gated = rows * torch.sigmoid(gate.float())
        out.copy_(gated.to(out.dtype))


def install_csa(config) -> CsaDecoder:
    """Install the native CSA decode hook into the inkling2 attention module.

    Called by the engine after the model, pool and graphs are built -- CUDA is
    initialized and the glue import happens here (see module docstring).
    """
    dec = CsaDecoder(page_tokens=config.csa_page_tokens,
                     page_budget=config.csa_page_budget,
                     rescore_top=config.csa_rescore_top,
                     rescore_samples=config.csa_rescore_samples)
    import freetoken.models.inkling2.attention as attn

    attn._csa_decode_hook = dec
    return dec


def uninstall_csa(dec: CsaDecoder) -> None:
    import freetoken.models.inkling2.attention as attn

    if attn._csa_decode_hook is dec:
        attn._csa_decode_hook = None


__all__ = ["CsaDecoder", "install_csa", "uninstall_csa"]
