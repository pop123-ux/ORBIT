"""ORBIT through ``OrbitAdapter`` on a transformer without RoPE, against Muon.

The model uses learned positional embeddings. The task is synthetic: each
sequence is 8 random tokens followed by the same 8 tokens again, and the model
is scored on predicting the repeat for sequences it was not trained on.

This is a small mechanical demonstration, not a benchmark: nothing is tuned and
the results say nothing about larger models.

    python examples/nonrope_compare.py
    python examples/nonrope_compare.py --steps 300 --seeds 5
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from torch import nn
import torch.nn.functional as F

from orbit import Orbit, OrbitAdapter, QKPairSpec
from orbit.baselines import Muon

VOCAB, HALF, WIDTH, N_HEAD, N_LAYER = 32, 8, 64, 4, 2
OPTIMIZERS = ("muon", "orbit", "orbit_diag")


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.q_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.k_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.v_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.o_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        h = self.norm1(x)
        q, k, v = (
            proj(h).view(batch, length, N_HEAD, -1).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(y.transpose(1, 2).reshape(batch, length, WIDTH))
        return x + self.mlp(self.norm2(x))


class LearnedPositionLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Embedding(2 * HALF, WIDTH)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYER)])
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, VOCAB, bias=False)
        self.head.weight = self.token.weight
        for embedding in (self.token, self.position):
            nn.init.normal_(embedding.weight, std=0.02)

    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.token(ids) + self.position(torch.arange(ids.size(1), device=ids.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Next-token loss."""
        return F.cross_entropy(self.logits(ids)[:, :-1].flatten(0, 1), ids[:, 1:].flatten())


def build_adapter(model: LearnedPositionLM) -> OrbitAdapter:
    pairs = [
        QKPairSpec(block.q_proj, block.k_proj, n_head=N_HEAD, rope=False, name=f"block{i}")
        for i, block in enumerate(model.blocks)
    ]
    # The positional table must be listed: only token embeddings can be found
    # automatically, and an unlisted 2-D table would get the Muon matrix update.
    return OrbitAdapter(model, pairs, aux_decay_parameters=[model.token, model.position])


def repeat_batch(size: int, generator: torch.Generator) -> torch.Tensor:
    half = torch.randint(0, VOCAB, (size, HALF), generator=generator)
    return torch.cat((half, half), dim=1)


@torch.no_grad()
def evaluate(model: OrbitAdapter, ids: torch.Tensor) -> tuple[float, float]:
    """Loss and accuracy on the repeated tokens of unseen sequences."""
    model.eval()
    # Position HALF - 1 predicts the first repeated token, which starts the copy.
    logits = model.model.logits(ids)[:, HALF - 1 : -1]
    target = ids[:, HALF:]
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    accuracy = (logits.argmax(-1) == target).float().mean()
    model.train()
    return float(loss), float(accuracy)


def make_optimizer(name: str, model: OrbitAdapter) -> torch.optim.Optimizer:
    if name == "muon":
        return Muon(model, lr=2e-2, adamw_lr=2e-3, weight_decay=0.01)
    return Orbit(model, lr=2e-2, adamw_lr=2e-3, weight_decay=0.01, variant=name)


def state_bytes(model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """Bytes held in model buffers and optimizer state (not peak memory)."""
    tensors = list(model.buffers()) + [
        value
        for state in optimizer.state.values()
        for value in state.values()
        if torch.is_tensor(value)
    ]
    return sum(t.numel() * t.element_size() for t in tensors)


def run(name: str, seed: int, steps: int, device: torch.device) -> dict[str, float]:
    torch.manual_seed(seed)
    model = build_adapter(LearnedPositionLM()).to(device)
    optimizer = make_optimizer(name, model)
    train = torch.Generator().manual_seed(1000 + seed)
    held_out = repeat_batch(256, torch.Generator().manual_seed(2000 + seed)).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    times = []
    for _ in range(steps):
        ids = repeat_batch(32, train).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        model(ids).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    loss, accuracy = evaluate(model, held_out)
    result = {
        "loss": loss,
        "accuracy": accuracy,
        "ms": 1000 * statistics.median(times),
        "state_kib": state_bytes(model, optimizer) / 1024,
        "stats_kib": sum(b.numel() * b.element_size() for b in model.collectors.buffers()) / 1024,
    }
    if device.type == "cuda":
        result["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    model.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    if args.steps < 1 or args.seeds < 1:
        raise SystemExit("--steps and --seeds must be at least 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"toy repeat task, learned positions (no RoPE), {device.type}, "
          f"{args.steps} steps, {args.seeds} seed(s)")
    for name in OPTIMIZERS:
        runs = [run(name, seed, args.steps, device) for seed in range(args.seeds)]
        losses = [r["loss"] for r in runs]
        line = (
            f"{name:11s} held-out loss={statistics.mean(losses):.4f} "
            f"[{min(losses):.4f}, {max(losses):.4f}] "
            f"accuracy={statistics.mean(r['accuracy'] for r in runs):.3f} "
            f"median step={statistics.median(r['ms'] for r in runs):.2f} ms "
            f"state={runs[0]['state_kib']:.1f} KiB "
            f"(adapter statistics {runs[0]['stats_kib']:.1f} KiB)"
        )
        if device.type == "cuda":
            line += f" peak={max(r['peak_mib'] for r in runs):.1f} MiB"
        print(line)


if __name__ == "__main__":
    main()
