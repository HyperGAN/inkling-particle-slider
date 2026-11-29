from types import SimpleNamespace

import torch
from inkling_vibe import InklingVibeModel


def test_evicted_prefix_is_frozen_but_final_block_still_receives_gradients():
    weight = torch.tensor(2.0, requires_grad=True)
    cache = {(i,): 1.0 for i in range(24)}

    def last_hidden(key):
        if key not in cache:
            assert not torch.is_grad_enabled()
            cache[key] = float(key[0])
        return weight * cache[key]

    host = SimpleNamespace(
        runtime=SimpleNamespace(prefix_cache=cache, last_hidden=last_hidden)
    )
    ids = torch.tensor([[25]])
    InklingVibeModel.response(host, ids).backward()
    assert weight.grad.item() == 25.0
    assert len(cache) == 24 and (0,) not in cache
    with torch.no_grad():
        assert InklingVibeModel.response(host, ids).item() == 50.0


def test_fit_retains_all_reused_neutral_prefixes_without_repeating_native_passes():
    weight = torch.tensor(2.0, requires_grad=True)
    cache = {(-1,): -1}
    captured = []

    def last_hidden(key):
        if key not in cache:
            assert not torch.is_grad_enabled()
            captured.append(key)
            cache[key] = float(key[0])
        return weight * cache[key]

    host = SimpleNamespace(runtime=SimpleNamespace(prefix_cache=cache, last_hidden=last_hidden))
    rows = [SimpleNamespace(row=SimpleNamespace(neutral=torch.tensor([[i]]))) for i in range(72)]
    InklingVibeModel.prepare_training_prefixes(host, rows)
    assert not cache
    for _ in range(2):
        for row in rows:
            InklingVibeModel.response(host, row.row.neutral).backward()
    assert len(cache) == len(captured) == 72
