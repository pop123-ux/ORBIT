from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from orbit.geometry import check_reduction, kv_group_size, qk_metrics, transport_rotation


@dataclass(frozen=True)
class QKPairSpec:
    """Describe one query/key projection pair in an external model.

    Separate Q/K linear projections with an even per-head dimension, in
    ordinary multi-head attention or in grouped-query / multi-query attention.

    For GQA/MQA the head mapping is stated, never guessed from shapes: pass
    ``n_kv_head``, the number of key heads. Each key head then serves the
    contiguous group of ``n_head // n_kv_head`` query heads that
    ``repeat_interleave`` (Hugging Face ``repeat_kv``) gives it: query head
    ``h`` reads key head ``h // group``. ``kv_group_reduction`` says how a key
    head pools its group's metrics (``"mean"`` or ``"sum"``, see
    ``orbit.geometry``). Models that interleave groups differently need a
    native integration.

    Pairs are treated as RoPE pairs unless ``rope=False`` is passed; the adapter
    cannot detect this from the modules. With ``rope=False`` (learned or
    sinusoidal positions added to the embeddings, or no positional encoding) the
    metric is the opposite-side second moment with no rotary transport. It is
    still kept in 2x2 blocks over adjacent head dimensions, so ``head_dim`` must
    be even. Without RoPE that pairing has no architectural meaning: it is an
    approximation, not the paper's method.
    """

    q_proj: nn.Linear
    k_proj: nn.Linear
    n_head: int
    rope_base: float = 10_000.0
    stats_beta: float = 0.95
    name: str = ""
    n_kv_head: int | None = None
    kv_group_reduction: str = "mean"
    rope: bool = True

    @property
    def kv_heads(self) -> int:
        return self.n_head if self.n_kv_head is None else int(self.n_kv_head)

    def validate(self) -> None:
        if not isinstance(self.q_proj, nn.Linear) or not isinstance(self.k_proj, nn.Linear):
            raise TypeError("QKPairSpec currently requires nn.Linear q_proj and k_proj modules")
        if self.n_head <= 0:
            raise ValueError("n_head must be positive")
        if self.q_proj.out_features % self.n_head:
            raise ValueError("Q output width must be divisible by n_head")
        head_dim = self.q_proj.out_features // self.n_head
        if head_dim % 2:
            raise ValueError("head_dim must be even: ORBIT metrics use 2x2 blocks")
        if not isinstance(self.rope, bool):
            raise TypeError("rope must be True or False")
        if not self.rope and self.rope_base != 10_000.0:
            raise ValueError("rope_base was set on a pair declared rope=False")
        if self.n_kv_head is None and self.q_proj.out_features != self.k_proj.out_features:
            raise ValueError(
                "Q/K projection widths differ, which looks like GQA/MQA. ORBIT will not guess "
                "the head mapping from shapes: pass n_kv_head (the number of key heads)."
            )
        kv_group_size(self.n_head, self.kv_heads)
        check_reduction(self.kv_group_reduction)
        if self.k_proj.out_features != self.kv_heads * head_dim:
            raise ValueError(
                f"K output width {self.k_proj.out_features} does not match "
                f"n_kv_head ({self.kv_heads}) x head_dim ({head_dim})"
            )


class _HookedQKStatistics(nn.Module):
    """Persistent ORBIT statistics collected from external Q/K projections."""

    def __init__(self, spec: QKPairSpec) -> None:
        super().__init__()
        spec.validate()
        self.n_head = int(spec.n_head)
        self.n_kv_head = spec.kv_heads
        self.kv_group = kv_group_size(self.n_head, self.n_kv_head)
        self.kv_group_reduction = spec.kv_group_reduction
        self.head_dim = spec.q_proj.out_features // self.n_head
        self.n_freq = self.head_dim // 2
        self.stats_beta = float(spec.stats_beta)
        self.name = spec.name
        self.collect_orbit_stats = False
        self._active_forward_id = -1
        self._updated_forward_id = -1
        self._pending_q: torch.Tensor | None = None
        self._pending_k: torch.Tensor | None = None

        self.rope = spec.rope
        inv_freq = None
        if self.rope:
            inv_freq = 1.0 / (
                float(spec.rope_base)
                ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
            )
        self.register_buffer("inv_freq", inv_freq, persistent=True)
        eye = torch.eye(2, dtype=torch.float32).view(1, 1, 2, 2)
        self.register_buffer(
            "orbit_q_second_moment",
            eye.repeat(self.n_head, self.n_freq, 1, 1),
            persistent=True,
        )
        self.register_buffer(
            "orbit_k_second_moment",
            eye.repeat(self.n_kv_head, self.n_freq, 1, 1),
            persistent=True,
        )
        self.register_buffer("orbit_stats_seen", torch.zeros((), dtype=torch.long), persistent=True)

        self._q_handle = spec.q_proj.register_forward_hook(self._capture_q)
        self._k_handle = spec.k_proj.register_forward_hook(self._capture_k)

    def begin_forward(self, forward_id: int) -> None:
        self._active_forward_id = int(forward_id)
        self._pending_q = None
        self._pending_k = None

    def _capture_q(self, _module, _inputs, output) -> None:
        self._capture("q", output)

    def _capture_k(self, _module, _inputs, output) -> None:
        self._capture("k", output)

    def _capture(self, which: str, output) -> None:
        if not self.collect_orbit_stats or not self.training:
            return
        if self._updated_forward_id == self._active_forward_id:
            return
        if not torch.is_tensor(output):
            raise TypeError("ORBIT adapter expects Q/K projection outputs to be tensors")
        if output.ndim != 3:
            raise ValueError(
                "ORBIT adapter expects Q/K projection outputs shaped [batch, time, width]; "
                "use a native integration for a different projection layout"
            )
        heads = self.n_head if which == "q" else self.n_kv_head
        if output.size(-1) != heads * self.head_dim:
            raise ValueError("Q/K projection output width changed after adapter construction")
        if which == "q":
            self._pending_q = output.detach()
        else:
            self._pending_k = output.detach()
        if self._pending_q is not None and self._pending_k is not None:
            self._update_second_moments(self._pending_q, self._pending_k)
            self._updated_forward_id = self._active_forward_id
            self._pending_q = None
            self._pending_k = None

    @torch.no_grad()
    def _update_second_moments(self, q: torch.Tensor, k: torch.Tensor) -> None:
        if q.shape[:2] != k.shape[:2]:
            raise ValueError("Q/K adapter projections must share batch and sequence dimensions")
        q2 = q.float().view(q.size(0), q.size(1), self.n_head, self.n_freq, 2)
        k2 = k.float().view(k.size(0), k.size(1), self.n_kv_head, self.n_freq, 2)
        q_sum = torch.einsum("bthfi,bthfj->hfij", q2, q2)
        k_sum = torch.einsum("bthfi,bthfj->hfij", k2, k2)
        count = q_sum.new_tensor(float(max(1, q.size(0) * q.size(1))))

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            packed = torch.stack((q_sum, k_sum), dim=0)
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
            q_sum, k_sum = packed[0], packed[1]

        q_second_moment = q_sum / count.clamp_min(1.0)
        k_second_moment = k_sum / count.clamp_min(1.0)
        beta = (self.orbit_stats_seen > 0).to(q_second_moment.dtype) * self.stats_beta
        self.orbit_q_second_moment.mul_(beta).add_(q_second_moment * (1.0 - beta))
        self.orbit_k_second_moment.mul_(beta).add_(k_second_moment * (1.0 - beta))
        self.orbit_stats_seen.add_(1)

    def _optimizer_transport_rotation(self, delta: int) -> torch.Tensor:
        return transport_rotation(self.inv_freq, delta)

    @torch.no_grad()
    def orbit_metrics(
        self,
        deltas: Iterable[int] = (1, 2, 4, 8, 16, 32, 64, 128),
        *,
        rotate: bool = True,
        eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return qk_metrics(
            self.orbit_q_second_moment,
            self.orbit_k_second_moment,
            self.inv_freq,
            deltas,
            # Without RoPE there is nothing to transport, whatever the variant asks.
            rotate=rotate and self.rope,
            eps=eps,
            reduction=self.kv_group_reduction,
        )

    @contextmanager
    def suspend_orbit_stat_collection(self):
        previous = self.collect_orbit_stats
        self.collect_orbit_stats = False
        try:
            yield
        finally:
            self.collect_orbit_stats = previous

    def close(self) -> None:
        self._q_handle.remove()
        self._k_handle.remove()


class OrbitAdapter(nn.Module):
    """Wrap an external model with the explicit contract required by ORBIT.

    Function-aware optimizers need architectural semantics that cannot be inferred
    safely from tensor shapes alone: which matrices are Q/K partners, how heads map
    to RoPE frequency pairs, which parameters belong on the auxiliary AdamW path,
    and where unrotated Q/K activations can be observed. The adapter makes those
    choices explicit instead of guessing them.

    Use the returned wrapper for both forward passes and optimizer construction.
    The underlying model remains available as ``adapter.model``.
    """

    def __init__(
        self,
        model: nn.Module,
        qk_pairs: Sequence[QKPairSpec],
        *,
        aux_decay_parameters: Iterable[nn.Parameter | nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if not qk_pairs:
            raise ValueError("OrbitAdapter requires at least one Q/K pair")
        self.model = model
        self._specs = tuple(qk_pairs)
        self.collectors = nn.ModuleList([_HookedQKStatistics(spec) for spec in self._specs])
        self._forward_id = 0
        self._aux_decay = self._resolve_aux_decay(aux_decay_parameters)

    def _resolve_aux_decay(
        self, items: Iterable[nn.Parameter | nn.Module] | None
    ) -> tuple[nn.Parameter, ...]:
        params: list[nn.Parameter] = []
        if items is None:
            for getter_name in ("get_input_embeddings", "get_output_embeddings"):
                getter = getattr(self.model, getter_name, None)
                if callable(getter):
                    module = getter()
                    weight = getattr(module, "weight", None) if module is not None else None
                    if isinstance(weight, nn.Parameter):
                        params.append(weight)
        else:
            for item in items:
                if isinstance(item, nn.Parameter):
                    params.append(item)
                elif isinstance(item, nn.Module):
                    weight = getattr(item, "weight", None)
                    if not isinstance(weight, nn.Parameter):
                        raise TypeError("auxiliary-decay modules must expose a Parameter named weight")
                    params.append(weight)
                else:
                    raise TypeError("aux_decay_parameters accepts Parameters or Modules")
        unique: dict[int, nn.Parameter] = {id(param): param for param in params}
        return tuple(unique.values())

    def orbit_aux_decay_parameters(self) -> tuple[nn.Parameter, ...]:
        return self._aux_decay

    def orbit_qk_pairs(self):
        return [
            {
                "layer": index,
                "module": collector,
                "q": spec.q_proj.weight,
                "k": spec.k_proj.weight,
            }
            for index, (spec, collector) in enumerate(zip(self._specs, self.collectors))
        ]

    def set_orbit_stat_collection(self, enabled: bool) -> None:
        for collector in self.collectors:
            collector.collect_orbit_stats = bool(enabled)

    @contextmanager
    def suspend_orbit_stat_collection(self):
        previous = [collector.collect_orbit_stats for collector in self.collectors]
        for collector in self.collectors:
            collector.collect_orbit_stats = False
        try:
            yield
        finally:
            for collector, enabled in zip(self.collectors, previous):
                collector.collect_orbit_stats = enabled

    def forward(self, *args, **kwargs):
        self._forward_id += 1
        for collector in self.collectors:
            collector.begin_forward(self._forward_id)
        return self.model(*args, **kwargs)

    def close(self) -> None:
        for collector in self.collectors:
            collector.close()
