# Adapting ORBIT to external models

ORBIT is intentionally **function-aware**: its update rule depends on what a parameter does in the model, not only on the tensor's shape. That is why a completely automatic "wrap any Transformer" adapter would be unsafe.

For ORBIT to construct the same optimizer geometry as the paper, it must know all of the following:

1. which two matrices form a Query/Key pair;
2. how each projection output is partitioned into attention heads;
3. how each head is partitioned into RoPE frequency pairs;
4. the RoPE frequency convention/base used by that attention module;
5. where the **unrotated** Q/K projection outputs can be observed;
6. which 2-D parameters should remain on the auxiliary AdamW path rather than Muon's spectral path.

Those are architectural semantics. Two tensors can have identical shapes while implementing different computations, so ORBIT deliberately does not guess them from parameter names or dimensions alone. Making these choices explicit is also consistent with the broader research motivation of function-aware optimization: future optimizers may need different local geometries for different computational roles.

## Generic adapter

The package provides `OrbitAdapter` and `QKPairSpec` for external models whose attention modules expose separate `nn.Linear` query and key projections. RoPE is the default and the canonical case; see [Non-RoPE architectures](#non-rope-architectures) for the rest.

```python
from orbit import Orbit, OrbitAdapter, QKPairSpec

base_model = ...

pairs = []
for layer in base_model.layers:
    attn = layer.self_attn
    pairs.append(
        QKPairSpec(
            q_proj=attn.q_proj,
            k_proj=attn.k_proj,
            n_head=base_model.config.num_attention_heads,
            rope_base=getattr(base_model.config, "rope_theta", 10_000.0),
            name="self_attn",
        )
    )

model = OrbitAdapter(base_model, pairs)
model = model.to(device)

optimizer = Orbit(
    model,
    lr=0.02,
    adamw_lr=3e-4,
    weight_decay=0.05,
)

loss = model(input_ids, labels=input_ids).loss
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

Use the **adapter wrapper** for forward passes after construction. The underlying model is available as `model.model`.

If the external model implements Hugging Face-style `get_input_embeddings()` and `get_output_embeddings()`, the adapter automatically keeps those weights on ORBIT's auxiliary AdamW path. Otherwise pass them explicitly:

```python
model = OrbitAdapter(
    base_model,
    pairs,
    aux_decay_parameters=[base_model.embed_tokens, base_model.lm_head],
)
```

## What the adapter records

Forward hooks on each declared `q_proj` and `k_proj` collect the unrotated projection outputs before RoPE is applied. For every declared attention pair, the adapter stores persistent per-head, per-frequency `2 x 2` Q/K second moments and exposes the same `orbit_metrics(...)` contract as the reference `OrbitGPT` implementation.

The optimizer then performs exactly the same high-level path as in the paper:

```text
Muon Q/K candidate
  -> opposite-side Q/K second moments
  -> optimizer-side R(+Delta) transport
  -> local inverse-square-root preconditioning
  -> joint Q/K Frobenius restoration
  -> parameter update
```

The adapter also preserves the distinction between the forward RoPE score, which contains `R(-Delta)`, and ORBIT's optimizer-side transport, which uses `R(+Delta)`.

## Supported generic-adapter boundary

For RoPE pairs, the v0.1 generic adapter deliberately targets the geometry actually evaluated in the paper:

- separate `nn.Linear` Q and K projections;
- ordinary multi-head attention, or grouped-query / multi-query attention with an explicit `n_kv_head` (see below);
- even per-head dimension;
- standard pairwise RoPE frequency layout;
- Q/K projection outputs shaped `[batch, time, width]`.

It rejects GQA/MQA width mismatches unless the head mapping is stated with `n_kv_head`, instead of silently guessing one. Fused-QKV attention, query/key normalization inserted before RoPE, unusual RoPE layouts, recurrent/shared attention modules, or architectures that expose Q/K only after an additional transformation should use a **native integration** or a purpose-built adapter.

That restriction is intentional. A function-aware optimizer should not pretend that architectural semantics are interchangeable when they are not.

## Grouped-query and multi-query attention

Most current RoPE models (LLaMA-style) use grouped-query attention: fewer key/value heads than query heads. State the mapping explicitly with `n_kv_head`:

```python
QKPairSpec(
    q_proj=attn.q_proj,
    k_proj=attn.k_proj,
    n_head=config.num_attention_heads,
    n_kv_head=config.num_key_value_heads,
    rope_base=getattr(config, "rope_theta", 10_000.0),
    kv_group_reduction="mean",
)
```

The adapter assumes the contiguous grouping of `repeat_interleave` / Hugging Face `repeat_kv`: query head `h` reads key head `h // (n_head // n_kv_head)`. It then checks that the K projection is exactly `n_kv_head * head_dim` wide and that `n_head` is a multiple of `n_kv_head`. `n_kv_head=1` is multi-query attention. A model that interleaves its groups differently needs a native integration.

Key statistics are collected once per key head from the K projection, and each key head's metric pools the metrics of its query group: `"mean"` by default, or `"sum"` for the total-logit pullback. [`METHOD.md`](METHOD.md#grouped-query-and-multi-query-attention) gives the formulas and the trade-off.

## Non-RoPE architectures

Attention with learned or sinusoidal positions added to the embeddings, or with no positional encoding, can use the adapter by declaring each pair:

```python
QKPairSpec(q_proj=attn.q_proj, k_proj=attn.k_proj, n_head=n_head, rope=False)
```

The model must provide:

- separate `nn.Linear` Q and K projections with outputs shaped `[batch, time, width]`;
- an even per-head dimension, and `n_kv_head` for GQA/MQA;
- `rope=False` on the pair. The adapter cannot detect this: a pair without it is treated as RoPE;
- every positional embedding table listed in `aux_decay_parameters`, together with the token embeddings:

```python
model = OrbitAdapter(
    base_model,
    pairs,
    aux_decay_parameters=[base_model.token_embedding, base_model.position_embedding],
)
```

Passing this argument replaces the automatic lookup, and an unlisted 2-D table gets the Muon matrix update.

**What the metric is.** It is the opposite-side second moment in 2x2 blocks over adjacent head dimensions, with no rotary transport, so `deltas` has no effect and `orbit` behaves like `orbit_norope`.

**When it is appropriate.** Use it to experiment with function-aware Q/K preconditioning on a model without RoPE. It is not the paper's method, and the paper's results do not carry over. Without RoPE nothing makes adjacent dimensions a pair, so the block structure is arbitrary. `variant="orbit_diag"` drops the within-pair coupling and does not depend on the pairing.

It is not appropriate for relative-position methods that change the attention score (such as ALiBi or relative bias), which have not been tested, or for fused QKV or QK normalization.

### Toy comparison

[`examples/nonrope_compare.py`](../examples/nonrope_compare.py) trains a two-layer, width-64 model with learned positions to repeat 8 random tokens:

```bash
python examples/nonrope_compare.py --steps 200 --seeds 5
```

Measured on CPU (Intel Xeon 2.30GHz, 2 cores, Python 3.13, PyTorch 2.16), 200 steps, 5 seeds:

| optimizer | held-out loss, mean [min, max] | median step |
| --- | --- | --- |
| `muon` | 0.0136 [0.0111, 0.0204] | 8.3 to 8.7 ms |
| `orbit` | 0.0122 [0.0087, 0.0218] | 10.0 to 10.1 ms |
| `orbit_diag` | 0.0139 [0.0080, 0.0238] | 10.9 to 11.1 ms |

The loss differences are smaller than the spread between seeds, at 50 and 100 steps too: **this does not show that ORBIT is better or worse than Muon.** All three reach about 100% accuracy. Across runs of 50 to 200 steps, an `orbit` step took about 15% to 25% longer than a Muon step. Step times are for this toy scale only. The adapter's Q/K statistics take 2 KiB here. GPU peak memory is printed when CUDA is available and was not measured for this table.

## Gradient checkpointing

The reference `OrbitGPT` has a native checkpoint-aware integration that suppresses duplicate statistic updates during recomputation.

The generic adapter deduplicates the normal one-attention-module-per-top-level-forward case by associating statistics with the adapter's top-level forward call. This is sufficient for the common forward/backward loop used by the reference path, but models with unusual shared-layer execution, delayed backward across multiple top-level forwards, or custom checkpoint engines should prefer a native integration and explicitly use `suspend_orbit_stat_collection()` around recomputation.

For experiments intended as publication evidence, verify the statistic-update count for the target architecture rather than assuming checkpoint behavior is identical across frameworks.

## Native integration contract

For maximum control, a model can implement ORBIT directly instead of using hooks. The optimizer expects:

```python
model.orbit_qk_pairs()
model.set_orbit_stat_collection(enabled)
```

Each Q/K pair must provide

```python
{
    "q": q_parameter,
    "k": k_parameter,
    "module": metric_provider,
}
```

where `metric_provider` exposes

```python
metric_provider.n_head
metric_provider.n_freq
metric_provider.orbit_metrics(deltas, rotate=True, eps=...)
```

A model may additionally expose

```python
model.orbit_aux_decay_parameters()
```

to identify 2-D parameters such as embeddings or tied output heads that should use the auxiliary AdamW path.

`OrbitGPT` is the reference native integration; `OrbitAdapter` is the reusable bridge for compatible external models.

## Research direction

The adapter is intentionally explicit because ORBIT is only one example of a larger design space. A normalization scale, routing matrix, Q/K projection, convolutional kernel, or recurrent state transition each participates in a different computation. Function-aware optimization asks whether the optimizer should exploit those differences rather than treating all same-shaped tensors identically.

The repository therefore treats adapters not merely as compatibility glue, but as a place to encode and test architectural hypotheses. Extensions for GQA/MQA, QK normalization, learned/modified RoPE, MoE routing, or other parameter-specific geometries should make their semantic mapping explicit and add regression tests for the claimed computation.
