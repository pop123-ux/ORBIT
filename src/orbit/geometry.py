"""ORBIT's optimizer-side Q/K geometry, for multi-head and grouped-query attention.

In multi-head attention (MHA) every query head has its own key head. In
grouped-query attention (GQA) ``n_head`` query heads share ``n_kv_head`` key
heads, each key head serving a contiguous group of ``g = n_head // n_kv_head``
query heads (query head ``h`` reads key head ``h // g``, the convention of
``repeat_interleave``/Hugging Face ``repeat_kv``). Multi-query attention (MQA)
is the case ``n_kv_head == 1``.

The metrics follow which logits each projection actually feeds:

* a query head's frequency block only meets its own shared key head, so its
  metric is that key head's transported second moment (one key head fans out
  to the ``g`` query heads that read it);
* a key head's frequency block is read by every query head of its group, so its
  metric pools the transported second moments of those ``g`` query heads.

That pooling is a design choice the canonical method does not fix. ``"mean"``
(the default) keeps each key metric on the same scale as one query head, so the
Q/K split of the jointly restored update budget matches MHA. ``"sum"`` is the
total-logit pullback over the group: it is ``g`` times larger, which after the
inverse power shrinks key updates relative to query updates. With ``g == 1``
both reduce exactly to the MHA metric.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

KV_GROUP_REDUCTIONS = ("mean", "sum")


def kv_group_size(n_head: int, n_kv_head: int) -> int:
    """Query heads per key head, validating the grouping."""
    if n_head <= 0 or n_kv_head <= 0:
        raise ValueError("n_head and n_kv_head must be positive")
    if n_head % n_kv_head:
        raise ValueError(
            f"n_head ({n_head}) must be a multiple of n_kv_head ({n_kv_head}) "
            "for grouped-query attention"
        )
    return n_head // n_kv_head


def check_reduction(reduction: str) -> str:
    if reduction not in KV_GROUP_REDUCTIONS:
        raise ValueError(
            f"kv_group_reduction must be one of {KV_GROUP_REDUCTIONS}, got {reduction!r}"
        )
    return reduction


def transport_rotation(inv_freq: torch.Tensor, delta: int) -> torch.Tensor:
    """ORBIT's optimizer-side ``R(+delta)`` per RoPE frequency, shaped ``[1, F, 2, 2]``.

    ``delta`` is the non-negative causal separation ``i - j``. The forward
    attention score contains ``R(-delta)``; ORBIT transports the opposite-side
    second moments in the inverse orientation, ``R(+delta)``.
    """
    if delta < 0:
        raise ValueError("ORBIT deltas are causal distances i-j and must be non-negative")
    angle = inv_freq.float() * float(delta)
    c, s = angle.cos(), angle.sin()
    return torch.stack(
        (
            torch.stack((c, -s), dim=-1),
            torch.stack((s, c), dim=-1),
        ),
        dim=-2,
    ).unsqueeze(0)


def qk_metrics(
    q_second_moment: torch.Tensor,
    k_second_moment: torch.Tensor,
    inv_freq: torch.Tensor | None,
    deltas: Iterable[int],
    *,
    rotate: bool = True,
    eps: float = 1e-5,
    reduction: str = "mean",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(M_Q, M_K)``: ``[n_head, F, 2, 2]`` and ``[n_kv_head, F, 2, 2]``.

    ``q_second_moment`` holds one ``2x2`` moment per query head and frequency,
    ``k_second_moment`` one per key head. For MHA (equal head counts) this is
    exactly the canonical ORBIT metric. ``inv_freq`` may be ``None`` only with
    ``rotate=False``, for attention without RoPE.
    """
    check_reduction(reduction)
    if rotate and inv_freq is None:
        raise ValueError("rotary transport needs inv_freq; pass rotate=False without RoPE")
    s_q = q_second_moment.float()
    s_k = k_second_moment.float()
    if s_q.shape[1:] != s_k.shape[1:]:
        raise ValueError("Q and K second moments must share frequency and 2x2 dimensions")
    n_head, n_kv_head = s_q.size(0), s_k.size(0)
    group = kv_group_size(n_head, n_kv_head)

    if not rotate:
        moved_k, moved_q = s_k.clone(), s_q.clone()
    else:
        moved_k = torch.zeros_like(s_k)
        moved_q = torch.zeros_like(s_q)
        ds = tuple(int(d) for d in deltas) or (0,)
        for delta in ds:
            r = transport_rotation(inv_freq, delta).to(s_q.device)
            rt = r.transpose(-1, -2)
            moved_k.add_(r @ s_k @ rt)
            moved_q.add_(rt @ s_q @ r)
        moved_k.div_(len(ds))
        moved_q.div_(len(ds))

    # Each query head meets only its shared key head.
    mq = moved_k.repeat_interleave(group, dim=0) if group > 1 else moved_k
    # Each key head is read by its whole group of query heads.
    if group == 1:
        mk = moved_q
    else:
        grouped = moved_q.view(n_kv_head, group, *moved_q.shape[1:])
        mk = grouped.mean(dim=1) if reduction == "mean" else grouped.sum(dim=1)

    eye = torch.eye(2, device=mq.device, dtype=mq.dtype).view(1, 1, 2, 2)
    return mq + eps * eye, mk + eps * eye
