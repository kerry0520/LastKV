from types import SimpleNamespace

import pytest

from lastkv.vllm.backends.rmarin_flashinfer import batching
from lastkv.vllm.backends.rmarin_flashinfer.resume import ResumeRegistry, chunk_prefix_hashes


@pytest.mark.parametrize("cached, expected", [(0, 0), (1008, 0), (1024, 1024), (1536, 1024), (2048, 2048)])
def test_paged_resume_respects_cached_prefix(monkeypatch, cached, expected):
    registry = ResumeRegistry()
    monkeypatch.setattr(batching, "RESUME_REGISTRY", registry)
    monkeypatch.setenv("RMARIN_SESSION_RESUME", "1")
    api = SimpleNamespace(Scheduler=object, AsyncScheduler=object, KVCacheBlocks=tuple)
    monkeypatch.setattr(batching, "import_module", lambda name: api)
    scheduler_type = batching._build_chunk_aligned_scheduler_type()
    scheduler = object.__new__(scheduler_type)
    blocks = SimpleNamespace(blocks=(list(range(cached // 16)),))
    manager = SimpleNamespace(
        enable_caching=True,
        empty_kv_cache_blocks=(),
        get_computed_blocks=lambda request: (blocks, cached),
    )
    scheduler.kv_cache_manager = manager
    scheduler.rmarin_chunk_size = 1024
    scheduler.cache_config = SimpleNamespace(block_size=16)
    scheduler._evict_stale_tail = lambda blocks, keep: 0
    scheduler._install_paged_source_resume()

    ids = list(range(2049))
    request = SimpleNamespace(request_id="turn", prompt_token_ids=ids, num_prompt_tokens=len(ids))
    for slot, prefix in enumerate(chunk_prefix_hashes(ids, 1024)):
        registry.set_snapshot(slot, (slot + 1) * 1024, prefix)
    # Arrival reserves the longest match before the page lookup.
    assert registry.register("turn", ids, len(ids)) == 2048
    for _ in range(2):
        pages, boundary = manager.get_computed_blocks(request)
        assert boundary == expected
        assert pages == ((list(range(expected // 16)),) if expected else ())
        assert registry.reserved == ({expected // 1024 - 1: "turn"} if expected else {})
        assert registry.stats["hits"] == int(expected > 0)
        assert registry.stats["resumed_tokens"] == expected


def test_fallback_respects_other_reservations():
    registry = ResumeRegistry()
    registry.configure(1024)
    ids = list(range(2049))
    for slot, prefix in enumerate(chunk_prefix_hashes(ids, 1024)):
        registry.set_snapshot(slot, (slot + 1) * 1024, prefix)
    assert registry.register("other", ids[:1025], 1025) == 1024
    assert registry.register("turn", ids, len(ids)) == 2048
    assert registry.register("turn", ids, len(ids), cached_tokens=1024) == 0
    assert registry.reserved == {0: "other"}
