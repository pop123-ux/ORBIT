"""Adapter tests for attention without RoPE (learned positional embeddings)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from examples.nonrope_compare import LearnedPositionLM, build_adapter, repeat_batch
from orbit import Orbit, QKPairSpec
from orbit.geometry import qk_metrics

ROOT = Path(__file__).resolve().parents[1]


def train(model, optimizer, steps: int = 4) -> list[float]:
    generator = torch.Generator().manual_seed(3)
    losses = []
    for _ in range(steps):
        x = repeat_batch(4, generator)
        optimizer.zero_grad(set_to_none=True)
        loss = model(x)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


@pytest.mark.parametrize("variant", sorted(Orbit.VALID_VARIANTS))
def test_nonrope_adapter_trains_with_every_variant(variant):
    torch.manual_seed(1)
    model = build_adapter(LearnedPositionLM())
    optimizer = Orbit(model, lr=0.01, adamw_lr=1e-3, variant=variant)
    before = model.model.blocks[0].q_proj.weight.detach().clone()

    losses = train(model, optimizer)

    assert all(torch.isfinite(torch.tensor(losses)))
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert not torch.equal(model.model.blocks[0].q_proj.weight, before)
    assert all(int(c.orbit_stats_seen) == 4 for c in model.collectors)


def test_nonrope_metric_is_the_plain_opposite_side_second_moment():
    torch.manual_seed(2)
    model = build_adapter(LearnedPositionLM())
    Orbit(model, lr=0.01, adamw_lr=1e-3)
    model(repeat_batch(4, torch.Generator().manual_seed(4)))
    collector = model.collectors[0]

    mq, mk = collector.orbit_metrics(rotate=True, eps=0.0)

    assert torch.equal(mq, collector.orbit_k_second_moment)
    assert torch.equal(mk, collector.orbit_q_second_moment)


def test_positional_embedding_is_on_the_auxiliary_path():
    model = build_adapter(LearnedPositionLM())
    optimizer = Orbit(model, lr=0.01, adamw_lr=1e-3)

    assert optimizer._meta[id(model.model.position.weight)] == "aux_decay"
    assert optimizer._meta[id(model.model.token.weight)] == "aux_decay"


def test_nonrope_state_dict_roundtrip_has_no_rotary_buffer():
    torch.manual_seed(5)
    model = build_adapter(LearnedPositionLM())
    Orbit(model, lr=0.01, adamw_lr=1e-3)
    model(repeat_batch(2, torch.Generator().manual_seed(6)))
    state = model.state_dict()
    assert "collectors.0.inv_freq" not in state

    restored = build_adapter(LearnedPositionLM())
    restored.load_state_dict(state)
    assert torch.equal(
        restored.collectors[0].orbit_q_second_moment, model.collectors[0].orbit_q_second_moment
    )


def test_nonrope_spec_rejects_contradictions():
    block = LearnedPositionLM().blocks[0]
    with pytest.raises(ValueError, match="rope_base"):
        QKPairSpec(block.q_proj, block.k_proj, n_head=4, rope=False, rope_base=500.0).validate()
    with pytest.raises(TypeError, match="rope"):
        QKPairSpec(block.q_proj, block.k_proj, n_head=4, rope="none").validate()


def test_rotation_without_frequencies_is_rejected():
    moments = torch.eye(2).repeat(2, 4, 1, 1)
    with pytest.raises(ValueError, match="rotate=False"):
        qk_metrics(moments, moments, None, (1,))


def test_nonrope_example_runs():
    result = subprocess.run(
        [sys.executable, "examples/nonrope_compare.py", "--steps", "2", "--seeds", "1"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "orbit_diag" in result.stdout
    assert "muon" in result.stdout
