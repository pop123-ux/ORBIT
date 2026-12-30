# Changelog

## Unreleased

- attention without RoPE through the adapter (`QKPairSpec(rope=False)`): opposite-side second-moment metric with no rotary transport, an example with learned positions, and tests;
- grouped-query and multi-query attention (`OrbitGPTConfig(n_kv_head=...)`, `QKPairSpec(n_kv_head=...)`): query statistics per query head, key statistics per shared key head, and a key metric that pools its query group (`kv_group_reduction="mean"` or `"sum"`);
- `orbit.geometry`: one implementation of the `R(+Delta)` transport and the Q/K metrics shared by the reference model and the adapter;
- tests: float64 reference for grouped metrics, exact reduction to the canonical metric for one key head per query head, Muon parity under GQA/MQA, GQA adapter training and state round trips.

## 0.1.0

Initial ORBIT research release candidate.

- canonical paper-trained optimizer-side `R(+Delta)` rotary transport;
- Muon-based Q/K candidate updates with local `2 x 2` inverse-square-root preconditioning;
- joint Q/K Frobenius restoration;
- identity, no-RoPE, and diagonal ablation variants;
- persistent Q/K statistic state, DDP aggregation, checkpoint-safe reference integration, and scheduler-safe auxiliary learning-rate coupling;
- standalone 124M primary-paper reproduction runner and exact frozen matched configuration;
- exact non-ASTRO optimizer definitions used in the paper: AdamW, Muon, NorMuon, and published/reference AdaMuon;
- lightweight synthetic baseline examples for API and update-rule experimentation, intentionally separate from the full research campaign;
- explicit adapter API for compatible external RoPE models;
- regression tests for forward-vs-optimizer rotary orientation, metric numerics, Muon control parity, paper baselines, checkpointing, distributed statistics, state persistence, adapters, and paper protocol selection.

The GitHub `v0.1.0` tag/release should be created from the final verified public commit so that the paper points to an immutable software snapshot.
