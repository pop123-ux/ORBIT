# Architecture

This document covers the ORBIT-specific model/optimizer interface and state.

## Code map

| File | Responsibility |
| --- | --- |
| `src/orbit/geometry.py` | optimizer-side `R(+Delta)` transport and the Q/K metrics for MHA and grouped-query attention |
| `src/orbit/model.py` | reference RoPE attention (MHA, GQA, MQA), Q/K second-moment state |
| `src/orbit/adapter.py` | explicit bridge from compatible external RoPE models to ORBIT's Q/K metric contract |
| `src/orbit/optimizer.py` | Muon candidate, analytic $2\times2$ inverse metric, Q/K preconditioning |
| `src/orbit/baselines.py` | matched Muon control used by repository tests |
| `tests/test_correctness.py` | paper-aligned correctness regressions |
| `tests/test_adapter.py` | external-model adapter regressions |

## Why the interface is explicit

ORBIT is function-aware: the optimizer needs to know which parameters form a Q/K pair, how their outputs map to heads and RoPE frequency pairs, which unrotated activations define the local statistics, and which 2-D parameters should remain on the auxiliary AdamW path. Those facts are properties of the model's computation, not of tensor shape alone.

For that reason, the repository exposes a small explicit model contract and an `OrbitAdapter` rather than trying to identify Q/K semantics automatically. See [`ADAPTERS.md`](ADAPTERS.md) for the generic bridge, supported boundary, and guidance for architecture-specific extensions.

## Model contract

`Orbit` expects

```python
model.orbit_qk_pairs()
model.set_orbit_stat_collection(enabled)
```

Each Q/K pair provides

```python
{
    "q": q_parameter,
    "k": k_parameter,
    "module": attention_module,
}
```

and the attention module provides

```python
attention_module.orbit_metrics(deltas, rotate=True, eps=...)
```

A model may additionally expose

```python
model.orbit_aux_decay_parameters()
```

to identify 2-D parameters such as embeddings and tied output heads that should use the auxiliary AdamW path. The reference `OrbitGPT` remains backward-compatible through its `wte` and `lm_head` attributes, while `OrbitAdapter` exposes the explicit method.

## Forward vs optimizer rotary convention

`RotaryAttention._apply_rope` rotates the query at $i$ by $R(i)$ and the key at $j$ by $R(j)$:

```math
R(i)^\top R(j)=R(j-i).
```

With causal separation $\Delta=i-j\ge0$, the forward score therefore contains $R(-\Delta)$.

ORBIT deliberately uses the inverse orientation for its **optimizer-side transport**. `RotaryAttention._optimizer_transport_rotation(delta)` constructs $R(+\Delta)$, and `orbit_metrics` uses

```math
M_Q=\mathbb E[R(+\Delta)S_KR(+\Delta)^\top],
```

```math
M_K=\mathbb E[R(+\Delta)^\top S_QR(+\Delta)].
```

The regression suite checks the two conventions separately: autograd verifies the forward $R(-\Delta)$ score, while the metric test verifies ORBIT's $R(+\Delta)$ optimizer transport.

## Second-moment state

Each attention layer or adapter collector stores

```text
orbit_q_second_moment  [n_head, n_freq, 2, 2]
orbit_k_second_moment  [n_kv_head, n_freq, 2, 2]
orbit_stats_seen       scalar
```

These are persistent buffers. With ordinary multi-head attention `n_kv_head == n_head`, so checkpoints from before grouped-query support load unchanged.

### Grouped-query attention

`OrbitGPTConfig(n_kv_head=...)` (or `QKPairSpec(n_kv_head=...)` for an external model) gives each key/value head a contiguous group of `n_head // n_kv_head` query heads. The key and value projections are `n_kv_head * head_dim` wide, and the forward pass repeats them across their group before attention. Key statistics are accumulated once per shared key head, from the key projection itself rather than from its repeated copies.

`orbit.geometry.qk_metrics` then builds one query metric per query head (from its shared key head) and one key metric per key head (pooling its query group by `kv_group_reduction`, see [`METHOD.md`](METHOD.md#grouped-query-and-multi-query-attention)). `Orbit._precondition_pair` reshapes the K candidate to `[n_kv_head, frequency, 2, input_dimension]` accordingly; nothing else in the update path changes.

### Gradient checkpointing

The reference model uses non-reentrant checkpointing. The original forward updates the second moments; the recomputation context calls `suspend_orbit_stat_collection()`. This keeps one second-moment update per logical training step.

This is engineering hardening for downstream use. The primary 124M paper experiments did not use gradient checkpointing, so it does not change the optimizer geometry evaluated there. External models with custom checkpoint engines should follow the explicit guidance in [`ADAPTERS.md`](ADAPTERS.md) rather than assuming recomputation semantics are universal.

### Distributed training

`_update_second_moments` forms unnormalized Q/K second-moment sums and a sample count. When `torch.distributed` is initialized, those sufficient statistics are reduced across ranks before normalization and before the EMA. Every replica therefore constructs the same ORBIT metric. The generic adapter uses the same sufficient-statistic reduction rule.

## Q/K update path

`Orbit._spectral_candidate` first constructs the Muon matrix candidate. For each Q/K pair, `Orbit._precondition_pair` then:

1. requests $M_Q,M_K$ from the attention module or adapter collector;
2. optionally diagonalizes them for `orbit_diag`;
3. computes $M^{-p/2}$ with `inverse_metric_power`;
4. reshapes each candidate to `[head, frequency, 2, input_dimension]` (query heads for Q, key heads for K);
5. left-multiplies each two-row RoPE pair by the local transform;
6. applies one shared Q/K Frobenius restoration factor.

This is an output-side left preconditioner. ORBIT does not construct the full parameter-space pullback through the Q/K input activation.

Other hidden two-dimensional matrices stay on the matched spectral path unless explicitly identified as auxiliary-decay parameters by the model/adapter contract.

## Learning-rate coupling

The constructor accepts

```python
Orbit(model, lr=matrix_lr, adamw_lr=aux_lr)
```

and stores

```math
r_{\mathrm{aux}}
=
\frac{\eta_{\mathrm{aux},0}}
     {\eta_{\mathrm{matrix},0}}.
```

The effective auxiliary rate is

```math
\eta_{\mathrm{aux},t}
=
r_{\mathrm{aux}}\eta_{\mathrm{matrix},t}.
```

A standard scheduler therefore needs to update only `lr`.

## Diagnostics

Metric-condition and restoration diagnostics remain device tensors during `step()`. Device-to-host conversion occurs when

```python
optimizer.diagnostics()
```

is called.
