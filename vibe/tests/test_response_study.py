"""Small CPU checks for the reproducible Sea Dog study."""
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file


def test_response_study_keeps_questions_separate_and_matches_full_token_prefixes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "experiments" / "base-sea-dog"))
    from response import PROMPTS, QUESTIONS, flow, histories, options

    reserved = flow.reserved_prompt_keys(True, PROMPTS)
    assert len(QUESTIONS) == len(set(QUESTIONS)) == 6
    for i, prompt in enumerate(QUESTIONS):
        assert flow.prompt_key(prompt) not in reserved
        cues = options(i)
        assert len(cues) == 2 and cues[0] != cues[1]
        assert all(prompt not in cue["positive"] for cue in cues)
    trial = dict(positive=dict(tokens=[1, 2, 3, 4, 5]), neutral=dict(tokens=[6, 7, 8, 9, 10]))
    assert histories(trial) == [(), (1,), (1, 2), (1, 2, 3), (1, 2, 3, 4), (6, 7, 8, 9)]
    trial["neutral"] = trial["positive"]
    assert histories(trial) == [(), (1,), (1, 2), (1, 2, 3), (1, 2, 3, 4)]


def test_response_study_checks_bf16_cache_and_uses_the_shared_projection(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "experiments" / "base-sea-dog"))
    from response import MODEL, READOUT, READOUT_TARGETS, SHARD, PreparedResponse, ResponseRow, Responses

    save_file({"model.llm.unembed.weight": torch.ones(16, 8).bfloat16()}, tmp_path / SHARD)
    ids = torch.tensor([[1, 2, 3]])
    r = ResponseRow(neutral=ids, positive=ids, negative=None, latent=ids[:, :0])
    neutral = torch.arange(8).float()[None, :]
    row = PreparedResponse(r, neutral + 1, neutral)
    identity = dict(model=MODEL, native=dict(model="fixture"))
    with pytest.raises(ValueError, match="Inconsistent"):
        Responses(tmp_path, identity, [row, PreparedResponse(r, neutral, neutral + 1)])
    host = Responses(tmp_path, identity, [row, row])
    assert host.identity == dict(identity, protocol=READOUT)
    assert torch.equal(host.response(ids), neutral)
    branch = host.new_adapter("training")
    assert tuple(branch.names) == READOUT_TARGETS
    assert host.next_token_logits(neutral).shape == (1, 16)
    with host.mixer.scales({"training": 1.}):
        loss = host.response(ids).sub(row.target).square().mean()
        loss.backward()
    assert torch.count_nonzero(branch.branches[0].up.weight.grad)
    host.mixer.close()


def test_response_study_reweights_only_requested_lengths_and_preserves_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "experiments" / "base-sea-dog"))
    from response import sample_order

    prefixes = [(), (7,), (7, 9), (7, 9, 4), (7, 9, 4, 1), (), (2,)]
    once = list(range(len(prefixes)))
    early = [0, 1, 2, 5, 6]
    assert sample_order(prefixes, (3, 3, 3)) == once + early * 2
    assert sample_order(prefixes, (3, 3, 3, 5)) == once + [0, 1, 2, 3, 5, 6] * 2 + [3, 3]
    assert sample_order(prefixes, (1, 1, 2)) == once + [2]
    for bad in ((), (0,), (1, -1), (1.5,), (True,), (99,)):
        with pytest.raises(ValueError, match="count"):
            sample_order(prefixes, bad)


def test_follow_up_interviews_use_new_questions_and_the_published_strength(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "experiments" / "base-sea-dog"))
    from confirm import ADDITIONAL, PANELS, STARTERS, TRANSFER
    from response import PROMPTS, QUESTIONS, flow

    assert PANELS["additional"] == (ADDITIONAL, (0, 1))
    assert PANELS["confirmation"] == (PROMPTS.confirmation, (0, 1, .5))
    assert PANELS["transfer"] == (TRANSFER, (0, 1, .5))
    assert PANELS["starters"] == (STARTERS, (0, 1, .5))
    previous = flow.reserved_prompt_keys(True, PROMPTS)
    previous.update(map(flow.prompt_key, (*QUESTIONS, *TRANSFER, *STARTERS)))
    assert len(set(map(flow.prompt_key, ADDITIONAL))) == len(ADDITIONAL) == 8
    assert all(flow.prompt_key(p) not in previous and p.endswith("\nGuest:") for p in ADDITIONAL)
