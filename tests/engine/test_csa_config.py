"""EngineConfig csa_* keys: default OFF, validation, and the hook default."""
import pytest
import torch
from freetoken.distributed import DistributedInfo
from freetoken.engine.config import EngineConfig


def _cfg(**kw) -> EngineConfig:
    return EngineConfig(
        model_path="/tmp/none", tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16, **kw
    )


def test_csa_defaults_are_off():
    c = _cfg()
    assert not c.csa_active
    assert c.csa_page_tokens == 0 and c.csa_page_budget == 0
    assert c.csa_rescore_top == 0 and c.csa_prefill is False


def test_csa_enable():
    c = _cfg(csa_page_tokens=128, csa_page_budget=64, csa_rescore_top=256, csa_rescore_samples=8)
    assert c.csa_active


def test_half_enabled_raises():
    with pytest.raises(ValueError, match="BOTH csa_page_tokens"):
        _cfg(csa_page_budget=64)
    with pytest.raises(ValueError, match="BOTH csa_page_tokens"):
        _cfg(csa_page_tokens=128)


def test_prefill_rejected_natively():
    with pytest.raises(ValueError, match="csa_prefill"):
        _cfg(csa_page_tokens=128, csa_page_budget=64, csa_prefill=True)


def test_cuda_graphs_rejected():
    with pytest.raises(ValueError, match="cuda_graph_bs"):
        _cfg(csa_page_tokens=128, csa_page_budget=64, cuda_graph_bs=[1])


def test_rescore_samples_validation():
    with pytest.raises(ValueError, match="csa_rescore_samples"):
        _cfg(csa_page_tokens=128, csa_page_budget=64, csa_rescore_top=256, csa_rescore_samples=0)


def test_hook_default_none():
    import freetoken.models.inkling2.attention as attn

    assert attn._csa_decode_hook is None
