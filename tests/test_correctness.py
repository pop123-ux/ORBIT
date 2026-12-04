from __future__ import annotations

import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from orbit import Muon, Orbit, OrbitGPT, OrbitGPTConfig
from orbit.model import RotaryAttention
from orbit.optimizer import inverse_metric_power


def tiny_config(**overrides):
    values = dict(
        vocab_size=67,
        block_size=16,
        n_layer=1,
        n_head=1,
        n_embd=16,
        dropout=0.0,
    )
    values.update(overrides)
    return OrbitGPTConfig(**values)


def test_forward_rope_sign_and_optimizer_transport_orientation_are_explicit():
    attn = RotaryAttention(tiny_config(n_embd=2), layer_idx=0)
    q = torch.zeros(1, 1, 9, 2, requires_grad=True)
    k = torch.zeros(1, 1, 9, 2)
    q_vec = torch.tensor([0.8, -1.1])
    k_vec = torch.tensor([1.7, 0.4])
    with torch.no_grad():
        q[0, 0, 8] = q_vec
        k[0, 0, 0] = k_vec

    # Forward attention uses R(-delta).
    score = attn._apply_rope(q)[0, 0, 8] @ attn._apply_rope(k)[0, 0, 0]
    angle = -attn.inv_freq.float() * 8.0
    c, sn = angle.cos(), angle.sin()
    r_forward = torch.stack(
        (
            torch.stack((c, -sn), dim=-1),
            torch.stack((sn, c), dim=-1),
        ),
        dim=-2,
    ).unsqueeze(0)[0, 0]
    assert torch.allclose(score, q_vec @ (r_forward @ k_vec), atol=1e-6, rtol=1e-6)

    (grad_q,) = torch.autograd.grad(score, q)
    assert torch.allclose(grad_q[0, 0, 8], r_forward @ k_vec, atol=1e-6, rtol=1e-6)

    # ORBIT's paper-trained optimizer metric deliberately uses R(+delta).
    r_opt = attn._optimizer_transport_rotation(8)[0, 0]
    assert torch.allclose(r_opt, r_forward.T, atol=1e-6, rtol=1e-6)

    with torch.no_grad():
        k_moment = torch.tensor([[4.0, 1.3], [1.3, 0.7]])
        q_moment = torch.tensor([[1.1, -0.6], [-0.6, 3.2]])
        attn.orbit_k_second_moment.copy_(k_moment.view(1, 1, 2, 2))
        attn.orbit_q_second_moment.copy_(q_moment.view(1, 1, 2, 2))

    mq, mk = attn.orbit_metrics((8,), rotate=True, eps=0.0)
    assert torch.allclose(mq[0, 0], r_opt @ k_moment @ r_opt.T, atol=1e-6, rtol=1e-6)
    assert torch.allclose(mk[0, 0], r_opt.T @ q_moment @ r_opt, atol=1e-6, rtol=1e-6)


def test_negative_delta_is_rejected():
    attn = RotaryAttention(tiny_config(n_embd=2), layer_idx=0)
    with pytest.raises(ValueError, match="causal distances"):
        attn.orbit_metrics((-1,), rotate=True)


@pytest.mark.parametrize("power", [0.5, 1.0, 2.0])
def test_inverse_metric_matches_float64_reference_across_scales(power):
    torch.manual_seed(19)
    metrics = []
    for scale in (1e-8, 1e-4, 1.0, 1e4, 1e8):
        q, _ = torch.linalg.qr(torch.randn(2, 2, dtype=torch.float64))
        values = torch.tensor([scale, scale * 1e3], dtype=torch.float64)
        metrics.append((q * values.unsqueeze(0)) @ q.T)
    metric64 = torch.stack(metrics)
    got, _ = inverse_metric_power(
        metric64.float(),
        power=power,
        eps=1e-12,
        condition_cap=1e6,
    )
    values, vectors = torch.linalg.eigh(metric64)
    reference = (
        vectors * values.pow(-0.5 * power).unsqueeze(-2)
    ) @ vectors.transpose(-1, -2)
    assert torch.allclose(got.double(), reference, atol=2e-3, rtol=2e-3)


def test_joint_frobenius_restore_preserves_qk_budget_and_dtype():
    model = OrbitGPT(tiny_config())
    optimizer = Orbit(model, lr=0.01, adamw_lr=1e-3)
    pair = model.orbit_qk_pairs()[0]
    with torch.no_grad():
        pair["module"].orbit_q_second_moment.copy_(
            torch.tensor([[5.0, 1.4], [1.4, 0.8]])
            .view(1, 1, 2, 2)
            .repeat(1, pair["module"].n_freq, 1, 1)
        )
        pair["module"].orbit_k_second_moment.copy_(
            torch.tensor([[0.9, -0.3], [-0.3, 3.0]])
            .view(1, 1, 2, 2)
            .repeat(1, pair["module"].n_freq, 1, 1)
        )
    torch.manual_seed(23)
    q_update = torch.randn_like(pair["q"], dtype=torch.bfloat16)
    k_update = torch.randn_like(pair["k"], dtype=torch.bfloat16)
    before = q_update.float().square().sum() + k_update.float().square().sum()
    q_after, k_after = optimizer._precondition_pair(pair, q_update, k_update)
    after = q_after.float().square().sum() + k_after.float().square().sum()

    assert q_after.dtype == torch.bfloat16
    assert k_after.dtype == torch.bfloat16
    assert torch.allclose(after, before, atol=0.5, rtol=5e-3)


def test_identity_variant_matches_muon_exactly():
    config = tiny_config(bias=False)
    torch.manual_seed(31)
    orbit_model = OrbitGPT(config)
    muon_model = OrbitGPT(config)
    muon_model.load_state_dict(orbit_model.state_dict())

    orbit_opt = Orbit(
        orbit_model,
        variant="orbit_identity",
        lr=0.01,
        adamw_lr=1e-3,
        weight_decay=0.02,
    )
    muon_opt = Muon(
        muon_model,
        lr=0.01,
        adamw_lr=1e-3,
        weight_decay=0.02,
    )

    generator = torch.Generator().manual_seed(37)
    for _ in range(5):
        x = torch.randint(0, config.vocab_size, (2, 12), generator=generator)
        orbit_loss = orbit_model(x, labels=x).loss
        muon_loss = muon_model(x, labels=x).loss
        assert torch.equal(orbit_loss, muon_loss)
        orbit_loss.backward()
        muon_loss.backward()
        orbit_opt.step()
        muon_opt.step()
        orbit_opt.zero_grad(set_to_none=True)
        muon_opt.zero_grad(set_to_none=True)

    for orbit_param, muon_param in zip(orbit_model.parameters(), muon_model.parameters()):
        assert torch.equal(orbit_param, muon_param)


def test_gradient_checkpointing_updates_statistics_once_per_forward_backward():
    model = OrbitGPT(tiny_config(gradient_checkpointing=True))
    Orbit(model, lr=0.01, adamw_lr=1e-3)
    x = torch.randint(0, model.config.vocab_size, (2, 12))
    model(x, labels=x).loss.backward()
    assert int(model.blocks[0].attn.orbit_stats_seen) == 1


def test_orbit_statistics_roundtrip_in_model_state_dict():
    config = tiny_config()
    model = OrbitGPT(config)
    Orbit(model, lr=0.01, adamw_lr=1e-3)
    x = torch.randint(0, config.vocab_size, (2, 12))
    model(x, labels=x)

    state = model.state_dict()
    assert "blocks.0.attn.orbit_q_second_moment" in state
    assert "blocks.0.attn.orbit_k_second_moment" in state
    assert "blocks.0.attn.orbit_stats_seen" in state

    restored = OrbitGPT(config)
    restored.load_state_dict(state)
    assert torch.equal(
        restored.blocks[0].attn.orbit_q_second_moment,
        model.blocks[0].attn.orbit_q_second_moment,
    )
    assert torch.equal(
        restored.blocks[0].attn.orbit_k_second_moment,
        model.blocks[0].attn.orbit_k_second_moment,
    )
    assert torch.equal(
        restored.blocks[0].attn.orbit_stats_seen,
        model.blocks[0].attn.orbit_stats_seen,
    )


@pytest.mark.parametrize("optimizer_cls", [Orbit, Muon])
def test_standard_scheduler_scales_matrix_and_auxiliary_learning_rates(optimizer_cls):
    model = OrbitGPT(tiny_config())
    optimizer = optimizer_cls(model, lr=0.02, adamw_lr=0.004)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.1)

    matrix_before = optimizer.param_groups[0]["lr"]
    aux_before = optimizer.auxiliary_lr()
    optimizer.step()
    scheduler.step()

    assert optimizer.param_groups[0]["lr"] == pytest.approx(matrix_before * 0.1)
    assert optimizer.auxiliary_lr() == pytest.approx(aux_before * 0.1)


@pytest.mark.parametrize("optimizer_cls", [Orbit, Muon])
def test_legacy_optimizer_checkpoint_migrates_auxiliary_lr_metadata(optimizer_cls):
    model = OrbitGPT(tiny_config())
    optimizer = optimizer_cls(model, lr=0.02, adamw_lr=0.004)
    state = optimizer.state_dict()
    group = state["param_groups"][0]
    ratio = group.pop("adamw_lr_ratio")
    group["adamw_lr"] = group["lr"] * ratio

    restored_model = OrbitGPT(tiny_config())
    restored = optimizer_cls(restored_model, lr=0.02, adamw_lr=0.004)
    restored.load_state_dict(state)
    assert restored.auxiliary_lr() == pytest.approx(0.004)


def _ddp_worker(rank: int, world_size: int, port: int) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(1234)
        config = tiny_config()
        model = OrbitGPT(config)
        optimizer = Orbit(model, lr=0.01, adamw_lr=1e-3)

        # Reproduce DDP's relevant invariant directly: each rank sees different data,
        # gradients are averaged before the optimizer step, and ORBIT must also make
        # its forward second-moment state identical across ranks. Avoiding the DDP
        # wrapper keeps this regression focused on ORBIT and avoids backend-specific
        # DDP destructor races in short-lived CI worker processes.
        for step in range(3):
            generator = torch.Generator().manual_seed(10_000 + 100 * step + rank)
            x = torch.randint(0, config.vocab_size, (2, 12), generator=generator)
            loss = model(x, labels=x).loss
            loss.backward()
            for param in model.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                    param.grad.div_(world_size)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        q_weight = model.blocks[0].attn.q_proj.weight.detach()
        q_moment = model.blocks[0].attn.orbit_q_second_moment.detach()
        weights = [torch.empty_like(q_weight) for _ in range(world_size)]
        moments = [torch.empty_like(q_moment) for _ in range(world_size)]
        dist.all_gather(weights, q_weight)
        dist.all_gather(moments, q_moment)

        for other in weights[1:]:
            assert torch.allclose(weights[0], other, atol=1e-7, rtol=1e-7)
        for other in moments[1:]:
            assert torch.allclose(moments[0], other, atol=1e-7, rtol=1e-7)

        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_distributed_ddp_equivalent_sync_keeps_orbit_state_and_weights_identical():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_ddp_worker, args=(2, port), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# Grouped-query and multi-query attention (orbit.geometry)
# ---------------------------------------------------------------------------


def _random_spd(n: int, freq: int, *, seed: int, dtype=torch.float32) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(n, freq, 2, 2, generator=generator, dtype=torch.float64)
    return (a @ a.transpose(-1, -2) + 0.1 * torch.eye(2, dtype=torch.float64)).to(dtype)


def _legacy_mha_metrics(q_moment, k_moment, inv_freq, deltas, eps):
    """The single-pair metric exactly as ORBIT computed it before GQA support."""
    mq = torch.zeros_like(k_moment)
    mk = torch.zeros_like(q_moment)
    for delta in deltas:
        angle = inv_freq.float() * float(delta)
        c, s = angle.cos(), angle.sin()
        r = torch.stack(
            (torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)), dim=-2
        ).unsqueeze(0)
        rt = r.transpose(-1, -2)
        mq.add_(r @ k_moment @ rt)
        mk.add_(rt @ q_moment @ r)
    mq.div_(len(deltas))
    mk.div_(len(deltas))
    eye = torch.eye(2, dtype=mq.dtype).view(1, 1, 2, 2)
    return mq + eps * eye, mk + eps * eye


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_gqa_group_size_one_reduces_exactly_to_the_mha_metric(reduction):
    from orbit.geometry import qk_metrics

    attn = RotaryAttention(tiny_config(n_head=2, n_kv_head=2), layer_idx=0)
    q_moment = _random_spd(2, attn.n_freq, seed=1)
    k_moment = _random_spd(2, attn.n_freq, seed=2)
    deltas = (1, 2, 4, 8)
    got = qk_metrics(q_moment, k_moment, attn.inv_freq, deltas, eps=1e-5, reduction=reduction)
    want = _legacy_mha_metrics(q_moment, k_moment, attn.inv_freq, deltas, 1e-5)
    assert torch.equal(got[0], want[0])
    assert torch.equal(got[1], want[1])


@pytest.mark.parametrize("n_head,n_kv_head", [(4, 2), (6, 3), (4, 1)])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_gqa_metrics_match_float64_reference(n_head, n_kv_head, reduction):
    from orbit.geometry import qk_metrics, transport_rotation

    freq = 3
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, 2 * freq, 2, dtype=torch.float32) / (2 * freq)))
    q_moment = _random_spd(n_head, freq, seed=11)
    k_moment = _random_spd(n_kv_head, freq, seed=12)
    deltas = (1, 3, 16)
    mq, mk = qk_metrics(q_moment, k_moment, inv_freq, deltas, eps=0.0, reduction=reduction)
    assert mq.shape == (n_head, freq, 2, 2)
    assert mk.shape == (n_kv_head, freq, 2, 2)

    group = n_head // n_kv_head
    q64, k64 = q_moment.double(), k_moment.double()
    rotations = [transport_rotation(inv_freq, d).double()[0] for d in deltas]
    for h in range(n_head):
        expected = sum(r @ k64[h // group] @ r.transpose(-1, -2) for r in rotations) / len(deltas)
        assert torch.allclose(mq[h].double(), expected, atol=1e-5, rtol=1e-5)
    for j in range(n_kv_head):
        per_head = [
            sum(r.transpose(-1, -2) @ q64[h] @ r for r in rotations) / len(deltas)
            for h in range(j * group, (j + 1) * group)
        ]
        expected = sum(per_head) / (group if reduction == "mean" else 1)
        assert torch.allclose(mk[j].double(), expected, atol=1e-5, rtol=1e-5)


def test_gqa_shared_key_head_uses_the_optimizer_transport_orientation():
    attn = RotaryAttention(tiny_config(n_head=4, n_kv_head=2, n_embd=8), layer_idx=0)
    k_moment = torch.tensor([[4.0, 1.3], [1.3, 0.7]])
    q_moments = [
        torch.tensor([[1.1, -0.6], [-0.6, 3.2]]),
        torch.tensor([[2.0, 0.4], [0.4, 0.5]]),
    ]
    with torch.no_grad():
        attn.orbit_k_second_moment[0, 0].copy_(k_moment)
        attn.orbit_q_second_moment[0, 0].copy_(q_moments[0])
        attn.orbit_q_second_moment[1, 0].copy_(q_moments[1])

    r_opt = attn._optimizer_transport_rotation(8)[0, 0]
    mq, mk = attn.orbit_metrics((8,), rotate=True, eps=0.0)
    # Both query heads of key head 0 see that key head through R(+delta).
    for h in (0, 1):
        assert torch.allclose(mq[h, 0], r_opt @ k_moment @ r_opt.T, atol=1e-6, rtol=1e-6)
    # Key head 0 pools its two query heads, each transported by R(+delta)^T.
    pooled = sum(r_opt.T @ m @ r_opt for m in q_moments) / 2
    assert torch.allclose(mk[0, 0], pooled, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="causal distances"):
        attn.orbit_metrics((-1,), rotate=True)


def test_gqa_statistics_are_collected_per_shared_key_head():
    config = tiny_config(n_head=4, n_kv_head=2)
    model = OrbitGPT(config)
    Orbit(model, lr=0.01, adamw_lr=1e-3)
    attn = model.blocks[0].attn
    assert attn.orbit_q_second_moment.shape == (4, attn.n_freq, 2, 2)
    assert attn.orbit_k_second_moment.shape == (2, attn.n_freq, 2, 2)
    assert attn.k_proj.weight.shape == (2 * attn.head_dim, config.n_embd)

    x = torch.randint(0, config.vocab_size, (3, 10))
    model(x, labels=x)
    with torch.no_grad():
        hidden = model.blocks[0].ln1(model.wte(x))
        k = attn.k_proj(hidden).view(3, 10, 2, attn.n_freq, 2).float()
        expected = torch.einsum("bthfi,bthfj->hfij", k, k) / (3 * 10)
    # The first update replaces the identity prior outright.
    assert int(attn.orbit_stats_seen) == 1
    assert torch.allclose(attn.orbit_k_second_moment, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("n_kv_head", [2, 1])
def test_gqa_identity_variant_matches_muon_exactly(n_kv_head):
    config = tiny_config(bias=False, n_head=4, n_kv_head=n_kv_head)
    torch.manual_seed(41)
    orbit_model = OrbitGPT(config)
    muon_model = OrbitGPT(config)
    muon_model.load_state_dict(orbit_model.state_dict())
    orbit_opt = Orbit(orbit_model, variant="orbit_identity", lr=0.01, adamw_lr=1e-3)
    muon_opt = Muon(muon_model, lr=0.01, adamw_lr=1e-3)

    generator = torch.Generator().manual_seed(43)
    for _ in range(4):
        x = torch.randint(0, config.vocab_size, (2, 12), generator=generator)
        orbit_loss = orbit_model(x, labels=x).loss
        muon_loss = muon_model(x, labels=x).loss
        assert torch.equal(orbit_loss, muon_loss)
        orbit_loss.backward()
        muon_loss.backward()
        orbit_opt.step()
        muon_opt.step()
        orbit_opt.zero_grad(set_to_none=True)
        muon_opt.zero_grad(set_to_none=True)
    for orbit_param, muon_param in zip(orbit_model.parameters(), muon_model.parameters()):
        assert torch.equal(orbit_param, muon_param)


def test_gqa_with_one_key_head_per_query_head_trains_exactly_like_mha():
    torch.manual_seed(47)
    mha = OrbitGPT(tiny_config(n_head=2))
    gqa = OrbitGPT(tiny_config(n_head=2, n_kv_head=2))
    gqa.load_state_dict(mha.state_dict())
    opt_mha = Orbit(mha, lr=0.01, adamw_lr=1e-3)
    opt_gqa = Orbit(gqa, lr=0.01, adamw_lr=1e-3)
    generator = torch.Generator().manual_seed(53)
    for _ in range(3):
        x = torch.randint(0, 67, (2, 12), generator=generator)
        for model, opt in ((mha, opt_mha), (gqa, opt_gqa)):
            model(x, labels=x).loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
    for a, b in zip(mha.parameters(), gqa.parameters()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("n_kv_head,reduction", [(2, "mean"), (2, "sum"), (1, "mean")])
def test_gqa_orbit_step_keeps_the_joint_budget_and_trains(n_kv_head, reduction):
    torch.manual_seed(59)
    config = tiny_config(n_head=4, n_kv_head=n_kv_head, kv_group_reduction=reduction)
    model = OrbitGPT(config)
    optimizer = Orbit(model, lr=0.01, adamw_lr=1e-3)
    pair = model.orbit_qk_pairs()[0]
    x = torch.randint(0, config.vocab_size, (2, 12))
    model(x, labels=x)  # collect statistics once

    q_update = torch.randn_like(pair["q"])
    k_update = torch.randn_like(pair["k"])
    before = q_update.square().sum() + k_update.square().sum()
    q_after, k_after = optimizer._precondition_pair(pair, q_update, k_update)
    after = q_after.square().sum() + k_after.square().sum()
    assert torch.allclose(after, before, rtol=1e-4)
    assert not torch.allclose(k_after, k_update)

    before_k = pair["k"].detach().clone()
    for _ in range(3):
        loss = model(x, labels=x).loss
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    assert not torch.equal(pair["k"], before_k)
    assert optimizer.diagnostics()["joint_restore"] > 0.0


def test_gqa_sum_pooling_scales_key_metric_by_group_size():
    from orbit.geometry import qk_metrics

    inv_freq = torch.tensor([1.0, 0.1])
    q_moment = _random_spd(4, 2, seed=61)
    k_moment = _random_spd(2, 2, seed=62)
    _, mk_mean = qk_metrics(q_moment, k_moment, inv_freq, (1, 4), eps=0.0, reduction="mean")
    _, mk_sum = qk_metrics(q_moment, k_moment, inv_freq, (1, 4), eps=0.0, reduction="sum")
    assert torch.allclose(mk_sum, 2.0 * mk_mean, atol=1e-6, rtol=1e-6)


def test_gqa_config_rejects_an_uneven_grouping_and_unknown_reduction():
    with pytest.raises(ValueError, match="multiple of n_kv_head"):
        RotaryAttention(tiny_config(n_head=4, n_kv_head=3), layer_idx=0)
    with pytest.raises(ValueError, match="kv_group_reduction"):
        RotaryAttention(tiny_config(n_head=4, n_kv_head=2, kv_group_reduction="max"), layer_idx=0)


def test_gqa_statistics_roundtrip_in_model_state_dict():
    config = tiny_config(n_head=4, n_kv_head=2)
    model = OrbitGPT(config)
    Orbit(model, lr=0.01, adamw_lr=1e-3)
    x = torch.randint(0, config.vocab_size, (2, 12))
    model(x, labels=x)
    restored = OrbitGPT(config)
    restored.load_state_dict(model.state_dict())
    assert torch.equal(
        restored.blocks[0].attn.orbit_k_second_moment,
        model.blocks[0].attn.orbit_k_second_moment,
    )
