"""Time eleven core operations at the shapes real models use (BERT-base, GPT-2-small, ResNet,
ImageNet and SAC/TD3 sizes), each as one call of forward, reduction to a scalar and backward, then
full training steps (forward, cross entropy, backward, one AdamW update) of an MLP and of a
two-block pre-norm transformer encoder at batches 32 and 64. Every input is F32 on the CPU with the
default intra-op threads. Each item prints one `host: <name> <shape> median <ms> min <ms> calls <n>`
line, the same names in the same order as the Rust program.

PyTorch twin of `crates/train-station-examples/src/bin/runtime_and_performance/speed_comparison.rs`
(guide: `docs/performance.md#speed-comparison`).

Run: `.venv/bin/python crates/train-station-examples/pytorch/runtime_and_performance/speed_comparison.py
[--only ops|training] [--batch 32|64] [--output DIRECTORY]`. The default output is
`<temp>/train-station-examples/speed_comparison/pytorch`.

What is measured: wall-clock `time.perf_counter` around one call. Up to `WARMUP` discarded calls
(fewer once three or more have run `WARMUP_SECONDS`), then timed calls until they total
`TIMED_SECONDS` and at least `MINIMUM_CALLS` ran, the same rule as the Rust program. Reported:
median (`sorted(times)[n // 2]`), minimum and the number of timed calls. The timings depend on this
machine and its load; nothing asserts on them.

Train Station vs PyTorch in this example:
- Execution is deferred in Train Station: a timed call realizes the loss and every gradient (a
  training step every updated parameter) with `eval()` inside the timer. PyTorch eager runs each op
  as it is called, so the timer needs no realize step.
- Both sides call the fused operation: `linear`, `matmul`, `scaled_dot_product_attention`,
  `layer_norm` (epsilon 1e-5), `softmax`, `gelu`, `cross_entropy` and `conv2d`.
- GELU: the `gelu` item uses the error-function form on both sides (`GeluApproximation::Erf`, the
  `F.gelu` default); the transformer's feed-forward uses the tanh form on both sides, because the
  Rust program reuses the examples' feed-forward layer, whose GELU is the tanh form.
- Gradients are cleared to `None` after each call (`zero_grad()` in Train Station, `leaf.grad =
  None` and `optimizer.zero_grad()` here).
- AdamW: lr 1e-3, betas (0.9, 0.999), epsilon 1e-8, weight decay 0.01, no amsgrad on both sides;
  Train Station's is the examples' `AdamW`, a per-parameter loop like `torch.optim.AdamW` on CPU.
- Initial values and data come from each framework's own seeded generator: shapes and work match,
  values do not.
"""

import argparse
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# Warm-up calls; warm-up ends early once three or more calls have run `WARMUP_SECONDS`. Timed
# calls go on until they total `TIMED_SECONDS` and at least `MINIMUM_CALLS` ran.
WARMUP = 10
WARMUP_SECONDS = 0.5
TIMED_SECONDS = 1.0
MINIMUM_CALLS = 5
BATCHES = (32, 64)
CLASSES = 3
# MLP input width and transformer token features.
FEATURES = 64
TOKENS = 64
WIDTH = 256
# Attention heads: 4 heads of 64 features.
HEADS = 4
FEEDFORWARD = 1024
BLOCKS = 2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01


class Report:
    """Prints each line once and keeps it for `summary.txt`."""

    def __init__(self) -> None:
        self._lines: list[str] = []

    def say(self, text: str) -> None:
        print(text, flush=True)
        self._lines.append(text)

    def finish(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.txt").write_text("\n".join(self._lines) + "\n")


def ensure(condition: bool, claim: str) -> None:
    """Raises when a stated claim does not hold, like the Rust `ensure`."""
    if not condition:
        raise SystemExit(f"check failed: {claim}")


Leaves = list[torch.Tensor]


@dataclass(frozen=True)
class Operation:
    """One core operation, timed as forward, reduction to a scalar and backward."""

    name: str
    shape: str
    leaves: tuple[tuple[int, ...], ...]
    forward: Callable[[Leaves, torch.Tensor | None], torch.Tensor]


# Sources: SAC/TD3 defaults (hidden 256, batch 256); BERT-base (width 768, 12 heads of 64,
# feed-forward 3072) at batch 32 and sequence 128; a GPT-2-small-style context of 512 at batch 8;
# ImageNet's 1000 classes; ResNet stage 1 (64 channels at 56 x 56).
OPERATIONS = (
    Operation(
        "linear-rl",
        "x[256,256]w[256,256]+b",
        ((256, 256), (256, 256), (256,)),
        lambda x, _: F.linear(x[0], x[1], x[2]).sum(),
    ),
    Operation(
        "linear-proj",
        "x[32,128,768]w[768,768]+b",
        ((32, 128, 768), (768, 768), (768,)),
        lambda x, _: F.linear(x[0], x[1], x[2]).sum(),
    ),
    Operation(
        "linear-ffn",
        "x[32,128,768]w[3072,768]+b",
        ((32, 128, 768), (3072, 768), (3072,)),
        lambda x, _: F.linear(x[0], x[1], x[2]).sum(),
    ),
    Operation(
        "matmul-1024",
        "[1024,1024]@[1024,1024]",
        ((1024, 1024), (1024, 1024)),
        lambda x, _: torch.matmul(x[0], x[1]).sum(),
    ),
    Operation(
        "attention",
        "qkv[32,12,128,64]",
        ((32, 12, 128, 64),) * 3,
        lambda x, _: F.scaled_dot_product_attention(x[0], x[1], x[2]).sum(),
    ),
    Operation(
        "attention-causal",
        "qkv[8,12,512,64]causal",
        ((8, 12, 512, 64),) * 3,
        lambda x, _: F.scaled_dot_product_attention(x[0], x[1], x[2], is_causal=True).sum(),
    ),
    Operation(
        "layer-norm",
        "x[32,128,768]w[768]+b",
        ((32, 128, 768), (768,), (768,)),
        lambda x, _: F.layer_norm(x[0], (768,), x[1], x[2]).sum(),
    ),
    Operation(
        "softmax",
        "x[32,12,128,128]dim-1",
        ((32, 12, 128, 128),),
        lambda x, _: F.softmax(x[0], dim=-1).sum(),
    ),
    Operation(
        "gelu",
        "x[32,128,3072]erf",
        ((32, 128, 3072),),
        lambda x, _: F.gelu(x[0]).sum(),
    ),
    Operation(
        "cross-entropy",
        "logits[256,1000]i64",
        ((256, 1000),),
        lambda x, targets: F.cross_entropy(x[0], targets),
    ),
    Operation(
        "conv2d",
        "x[32,64,56,56]w[64,64,3,3]p1+b",
        ((32, 64, 56, 56), (64, 64, 3, 3), (64,)),
        lambda x, _: F.conv2d(x[0], x[1], x[2], padding=1).sum(),
    ),
)


def operation_inputs(operation: Operation) -> tuple[Leaves, torch.Tensor | None]:
    """Standard normal leaves that require gradients (the work does not depend on the values)
    and, for cross entropy, the I64 class targets."""
    generator = torch.Generator().manual_seed(7)
    leaves = [
        torch.randn(shape, generator=generator).requires_grad_(True) for shape in operation.leaves
    ]
    targets = None
    if operation.name == "cross-entropy":
        targets = torch.randint(0, 1000, (256,), generator=generator)
    return leaves, targets


def forward_backward(
    operation: Operation, leaves: Leaves, targets: torch.Tensor | None
) -> torch.Tensor:
    """One timed call: forward, backward, then the gradients cleared."""
    loss = operation.forward(leaves, targets)
    loss.backward()

    for leaf in leaves:
        leaf.grad = None
    return loss.detach()


def check(operation: Operation, leaves: Leaves, targets: torch.Tensor | None) -> None:
    """An untimed call that checks every gradient: present, finite and of its leaf's shape."""
    operation.forward(leaves, targets).backward()

    for leaf in leaves:
        gradient = leaf.grad
        ensure(gradient is not None, f"{operation.name}: every leaf receives a gradient")
        ensure(
            gradient.shape == leaf.shape and bool(torch.isfinite(gradient.sum())),
            f"{operation.name}: every gradient is finite and has its leaf's shape",
        )
        leaf.grad = None


class MultiheadAttention(nn.Module):
    """Query, key, value and output projections around the fused attention, op for op the
    examples' Rust `MultiheadAttention`."""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, WIDTH)
        self.output = nn.Linear(WIDTH, WIDTH)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        batch, length, _ = input.shape

        def split_heads(projected: torch.Tensor) -> torch.Tensor:
            return projected.reshape(batch, length, HEADS, WIDTH // HEADS).transpose(1, 2)

        heads = F.scaled_dot_product_attention(
            split_heads(self.query(input)),
            split_heads(self.key(input)),
            split_heads(self.value(input)),
        )
        merged = heads.transpose(1, 2).contiguous().reshape(batch, length, WIDTH)
        return self.output(merged)


class Block(nn.Module):
    """One pre-norm encoder block: `h = x + attention(norm(x))`, then `h + feedforward(norm(h))`."""

    def __init__(self) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(WIDTH)
        self.attention = MultiheadAttention()
        self.feedforward_norm = nn.LayerNorm(WIDTH)
        self.hidden = nn.Linear(WIDTH, FEEDFORWARD)
        self.projection = nn.Linear(FEEDFORWARD, WIDTH)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        attended = input + self.attention(self.attention_norm(input))
        hidden = F.gelu(self.hidden(self.feedforward_norm(attended)), approximate="tanh")
        return attended + self.projection(hidden)


class Encoder(nn.Module):
    """`[batch, tokens, features]` to class logits: a linear embedding, the encoder blocks, a
    final layer norm, the mean over tokens and a linear head."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Linear(FEATURES, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.final_norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, CLASSES)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding(input)
        for block in self.blocks:
            hidden = block(hidden)

        pooled = self.final_norm(hidden).mean(dim=1)
        return self.head(pooled)


def input_shape(architecture: str, batch: int) -> tuple[int, ...]:
    if architecture == "mlp":
        return (batch, FEATURES)
    return (batch, TOKENS, FEATURES)


class Training:
    """One model with its optimizer and fixed batch."""

    def __init__(self, architecture: str, batch: int) -> None:
        torch.manual_seed(1)
        if architecture == "mlp":
            self._network = nn.Sequential(
                nn.Linear(FEATURES, WIDTH),
                nn.ReLU(),
                nn.Linear(WIDTH, WIDTH),
                nn.ReLU(),
                nn.Linear(WIDTH, CLASSES),
            )
        else:
            self._network = Encoder()
        self._optimizer = torch.optim.AdamW(
            self._network.parameters(),
            lr=LEARNING_RATE,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=WEIGHT_DECAY,
        )

        generator = torch.Generator().manual_seed(2)
        self._inputs = torch.randn(input_shape(architecture, batch), generator=generator)
        self._labels = torch.randint(0, CLASSES, (batch,), generator=generator)

    def step(self) -> torch.Tensor:
        """One step; returns the loss before the update."""
        loss = F.cross_entropy(self._network(self._inputs), self._labels)
        loss.backward()

        ensure(
            all(parameter.grad is not None for parameter in self._network.parameters()),
            "every parameter receives a gradient",
        )
        self._optimizer.step()
        self._optimizer.zero_grad()
        return loss.detach()


def measure(run: Callable[[], torch.Tensor]) -> tuple[float, float, int]:
    """Median and minimum milliseconds of the timed runs after the warm-up, and their count.

    Eager PyTorch has no deferred work, so the timer wraps the call itself; the loss is checked
    finite after it stops.
    """
    started = time.perf_counter()
    for call in range(1, WARMUP + 1):
        run()
        if call >= 3 and time.perf_counter() - started >= WARMUP_SECONDS:
            break

    times = []
    total = 0.0
    while len(times) < MINIMUM_CALLS or total < TIMED_SECONDS:
        started = time.perf_counter()
        loss = run()
        elapsed = time.perf_counter() - started
        total += elapsed
        times.append(elapsed * 1e3)
        ensure(bool(torch.isfinite(loss)), "every timed loss is finite")

    times.sort()
    return times[len(times) // 2], times[0], len(times)


def timing_line(name: str, shape: str, timing: tuple[float, float, int]) -> str:
    """`host: <name> <shape> median <ms> min <ms> calls <n>`, the line the Rust program prints."""
    median, minimum, calls = timing
    return f"host: {name:<16} {shape:<30} median {median:>10.3f} min {minimum:>10.3f} calls {calls}"


def main() -> None:
    default_output = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "speed_comparison" / "pytorch"
    )
    parser = argparse.ArgumentParser(description="Speed comparison, PyTorch twin.")
    parser.add_argument("--only", choices=("ops", "training"))
    parser.add_argument("--batch", type=int, choices=BATCHES)
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()

    report = Report()
    report.say(
        f"host: torch {torch.__version__}, device cpu, {torch.get_num_threads()} intra-op "
        "threads (default); timings depend on this machine"
    )

    if arguments.only != "training":
        report.say(
            "step 1: core operations, F32, one forward + sum + backward per call (ms per call)"
        )
        for operation in OPERATIONS:
            leaves, targets = operation_inputs(operation)
            check(operation, leaves, targets)
            timing = measure(lambda: forward_backward(operation, leaves, targets))
            report.say(timing_line(operation.name, operation.shape, timing))

    if arguments.only != "ops":
        report.say(
            "step 2: training steps, forward + cross entropy + backward + AdamW (ms per step)"
        )
        batches = BATCHES if arguments.batch is None else (arguments.batch,)
        for architecture in ("mlp", "transformer"):
            for batch in batches:
                training = Training(architecture, batch)
                timing = measure(training.step)
                report.say(timing_line(architecture, f"batch={batch}", timing))

    report.say("artifacts: summary.txt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
