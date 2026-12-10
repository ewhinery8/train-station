"""PyTorch twin of the `training_loop` example: one complete, readable supervised loop.

Shuffled minibatches from a seeded generator, forward and backward, a non-finite-gradient policy,
global-norm clipping, AdamW, validation under `no_grad` each epoch, metrics and early stopping.
`--model mlp|cnn|gru|transformer` picks the model and its generated task; the loop is the same for
all four. The run ends by proving, on a held-out test set no step trained on or stopped on, that
the model learned: an accuracy bar and a margin over the untrained model, else it fails.

Rust program: crates/train-station-examples/src/bin/models_and_training/training_loop.rs
Guide:        docs/tutorials/models_and_training/training_loop.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/models_and_training/training_loop.py \
                [--model mlp|cnn|gru|transformer] [--output DIR] [--seed-offset N]
              (output default: <temp>/train-station-examples/training_loop/pytorch; `--seed-offset`
              is a PyTorch-twin extra that shifts all five seeds, used to check other seeds)

The random streams differ (Train Station's counter-based generator vs torch.Generator), so the
generated data, the initial weights and every printed loss differ; the sizes, budgets,
hyperparameters, checks and the structure are the same. The accuracy bars below were set from
this twin's own runs on three seeds (see `ACCURACY_BAR`), not copied from the Rust program.

Train Station vs PyTorch in this example:
  * No `Model`/`Parameters` plumbing: `model.parameters()` goes to `torch.optim.AdamW`, and
    `model.train()` / `model.eval()` replace the explicit `Mode` argument.
  * Train Station passes `store.gradients()` to `optimizer.step`; torch's optimizer reads `p.grad`
    itself, so clipping is `clip_grad_norm_` on the parameters (in place).
  * Non-finite policy: Train Station checks the gradients before clipping. Here the norm that
    `clip_grad_norm_` returns is checked and the step is skipped when it is not finite; the
    gradients are discarded either way, so parameters and optimizer state are untouched.
  * A shuffled epoch is `torch.randperm(n, generator=g)` cut into full batches. Train Station's
    sampler key has a public counter that the epoch line prints; `torch.Generator` exposes only
    an opaque `get_state()`, so the epoch line has no shuffle counter here.
"""

import argparse
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Every seed is fixed, so the run replays exactly (shifted together by --seed-offset).
TRAIN_SEED, VALIDATION_SEED, INIT_SEED, SHUFFLE_SEED, TEST_SEED = 11, 12, 13, 14, 15

# The data and the work budget: every count is finite.
TRAIN, VALIDATION, TEST, BATCH, EPOCHS = 512, 128, 256, 32, 30

# The stable defaults: AdamW, global-norm clipping, early stopping on validation loss.
LEARNING_RATE, WEIGHT_DECAY, MAX_GRADIENT_NORM = 0.01, 0.01, 1.0
PATIENCE, MIN_IMPROVEMENT = 5, 1e-4

MARGIN = 0.25  # the trained model must beat the untrained one's test accuracy by this much
VOCABULARY, REPEAT_CONTEXT, REPEAT_PERIOD = 8, 8, 3
FIRST_SCORED = REPEAT_PERIOD - 1
SCORED = REPEAT_CONTEXT - FIRST_SCORED

# Minimum held-out accuracy per model: below the lowest test accuracy measured on three seeds of
# this twin (offsets 0, 1, 2) and never below 0.9.
ACCURACY_BAR = {"mlp": 0.9, "cnn": 0.95, "gru": 0.95, "transformer": 0.95}


class Report:
    """Prints each line once and keeps it for `summary.txt`; collects the metric series."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.metrics = ["series,step,value"]

    def say(self, text: str) -> None:
        print(text)
        self.lines.append(text)

    def metric(self, series: str, step: int, value: float) -> None:
        ensure(math.isfinite(value), f"metric {series} at step {step} is not finite")
        self.metrics.append(f"{series},{step},{value}")

    def finish(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.txt").write_text("\n".join(self.lines) + "\n")
        if len(self.metrics) > 1:
            (directory / "metrics.csv").write_text("\n".join(self.metrics) + "\n")


def ensure(condition: bool, statement: str) -> None:
    """Raises SystemExit (exit code 1) unless `condition` holds."""
    if not condition:
        raise SystemExit(f"check failed: {statement}")


def stream(seed: int) -> torch.Generator:
    """A seeded generator for one generated task (the Rust program's `Stream::new(seed)`)."""
    return torch.Generator().manual_seed(seed)


def initialize(model: nn.Module) -> None:
    """Re-draws every weight with the Train Station recipe from the global torch seed."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Linear | nn.Conv2d):
                module.weight.normal_(0.0, module.weight[0].numel() ** -0.5)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.GRUCell):
                for weight in (module.weight_ih, module.weight_hh):
                    weight.normal_(0.0, module.hidden_size**-0.5)
                module.bias_ih.zero_()
                module.bias_hh.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.normal_(0.0, 0.1)
            elif isinstance(module, nn.MultiheadAttention):
                module.in_proj_weight.normal_(0.0, module.embed_dim**-0.5)
                module.in_proj_bias.zero_()


def mlp() -> nn.Module:
    """`2 -> 64 -> 64 -> 2` with tanh between layers."""
    return nn.Sequential(
        nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2)
    )


class Cnn(nn.Module):
    """`[B,8,8,1]` channels-last -> conv3x3 -> batch norm -> relu -> max pool -> linear `[B,3]`."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 16, 3)
        self.norm = nn.BatchNorm2d(16)
        self.head = nn.Linear(16 * 3 * 3, 3)

    def forward(self, images: Tensor) -> Tensor:
        hidden = self.norm(self.conv(images.permute(0, 3, 1, 2))).relu()
        return self.head(F.max_pool2d(hidden, 2).flatten(1))


class Gru(nn.Module):
    """One GRU cell applied at every step of an ordinary loop, then a linear head."""

    def __init__(self) -> None:
        super().__init__()
        self.cell = nn.GRUCell(2, 64)
        self.head = nn.Linear(64, 2)

    def forward(self, sequence: Tensor) -> Tensor:
        state = sequence.new_zeros(sequence.shape[0], 64)
        for step in range(sequence.shape[1]):
            state = self.cell(sequence[:, step], state)
        return self.head(state)


class Transformer(nn.Module):
    """Embeddings, pre-norm causal attention, residual feed-forward, final norm, tied head."""

    def __init__(self) -> None:
        super().__init__()
        self.tokens = nn.Embedding(VOCABULARY, 64)
        self.positions = nn.Embedding(REPEAT_CONTEXT, 64)
        self.attention_norm = nn.LayerNorm(64)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(64)
        self.feedforward = nn.Sequential(
            nn.Linear(64, 256), nn.GELU(approximate="tanh"), nn.Linear(256, 64)
        )
        self.final_norm = nn.LayerNorm(64)

    def forward(self, tokens: Tensor) -> Tensor:
        length = tokens.shape[1]
        embedded = self.tokens(tokens) + self.positions(torch.arange(length))
        normalized = self.attention_norm(embedded)
        causal = torch.ones(length, length, dtype=torch.bool).triu(1)  # True = not allowed
        attended, _ = self.attention(
            normalized, normalized, normalized, attn_mask=causal, need_weights=False
        )
        hidden = embedded + attended
        hidden = hidden + self.feedforward(self.feedforward_norm(hidden))
        scored = F.linear(self.final_norm(hidden), self.tokens.weight)  # tied output: [B, 8, 8]
        return scored[:, FIRST_SCORED:].reshape(-1, VOCABULARY)  # scored rows [B*6, 8]


def rings(g: torch.Generator, count: int) -> tuple[Tensor, Tensor]:
    """Normal points `[count, 2]`; class 1 when outside the unit circle."""
    points = torch.randn(count, 2, generator=g)
    return points, (points.square().sum(1) > 1.0).long()


def bars(g: torch.Generator, count: int) -> tuple[Tensor, Tensor]:
    """Noisy 8x8 channels-last images `[count, 8, 8, 1]`: horizontal, vertical or diagonal line."""
    kind = torch.randint(0, 3, (count, 1, 1, 1), generator=g)
    row, column = (torch.randint(0, 8, (count, 1, 1, 1), generator=g) for _ in range(2))
    shift = torch.randint(-2, 3, (count, 1, 1, 1), generator=g)  # diagonal row - column = shift
    axis = torch.arange(8)
    height, width = axis.view(1, 8, 1, 1), axis.view(1, 1, 8, 1)
    lines = ((kind == 0) & (height == row)) | ((kind == 1) & (width == column))
    lines = lines | ((kind == 2) & (height - width == shift))
    return lines.float() + 0.3 * torch.randn(count, 8, 8, 1, generator=g), kind.flatten()


def signals(g: torch.Generator, count: int) -> tuple[Tensor, Tensor]:
    """Delayed recall: only step 0 of channel 0 holds the label (+-1); channel 1 is noise 0.5."""
    labels = torch.randint(0, 2, (count,), generator=g)
    signal = torch.zeros(count, 16, 1)
    signal[:, 0, 0] = 2.0 * labels.float() - 1.0
    return torch.cat([signal, 0.5 * torch.randn(count, 16, 1, generator=g)], dim=2), labels


def repeats(g: torch.Generator, count: int) -> tuple[Tensor, Tensor]:
    """A random block of 3 tokens repeated 3 times: 8 inputs, labels for the 6 scored positions."""
    sequence = torch.randint(0, VOCABULARY, (count, REPEAT_PERIOD), generator=g).repeat(1, 3)
    return sequence[:, :REPEAT_CONTEXT], sequence[:, 1 : REPEAT_CONTEXT + 1][:, FIRST_SCORED:]


ARCHITECTURES = {
    "mlp": (mlp, rings),
    "cnn": (Cnn, bars),
    "gru": (Gru, signals),
    "transformer": (Transformer, repeats),
}


@dataclass
class EarlyStopping:
    """Early stopping on a metric where lower is better. A NaN or infinite metric never improves."""

    patience: int
    min_delta: float
    best: float | None = None
    stale: int = 0

    def observe(self, metric: float) -> bool:
        """Records one epoch's metric; returns True when training should stop."""
        if math.isfinite(metric) and (self.best is None or metric < self.best - self.min_delta):
            self.best, self.stale = metric, 0
            return False

        self.stale += 1
        return self.stale >= self.patience


def validate(model: nn.Module, inputs: Tensor, labels: Tensor) -> tuple[float, float]:
    """Loss and accuracy in inference mode with no graph recorded."""
    model.eval()
    with torch.no_grad():
        logits = model(inputs)
        targets = labels.reshape(-1)
        return F.cross_entropy(logits, targets).item(), (
            logits.argmax(1) == targets
        ).float().mean().item()


def train_epoch(model, optimizer, data, shuffle) -> tuple[float, int]:
    """One shuffled pass of full batches. Returns the mean training loss and the skipped updates."""
    model.train()
    inputs, labels = data
    batches = TRAIN // BATCH
    order = torch.randperm(TRAIN, generator=shuffle)[: batches * BATCH]
    total, skipped = torch.zeros(()), 0

    for indices in order.split(BATCH):
        loss = F.cross_entropy(model(inputs[indices]), labels[indices].reshape(-1))
        loss.backward()

        # A non-finite gradient skips the update; otherwise clip (done in place), then step.
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRADIENT_NORM)
        if torch.isfinite(norm):
            optimizer.step()
        else:
            skipped += 1

        optimizer.zero_grad()
        total += loss.detach()

    return total.item() / batches, skipped


def main() -> None:
    default = Path(tempfile.gettempdir()) / "train-station-examples" / "training_loop" / "pytorch"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=list(ARCHITECTURES), default="mlp")
    parser.add_argument("--output", type=Path, default=default, help="directory for summary.txt")
    parser.add_argument("--seed-offset", type=int, default=0, help="shifts every seed")
    arguments = parser.parse_args()
    name, offset = arguments.model, arguments.seed_offset
    build, make_task = ARCHITECTURES[name]
    report = Report()

    report.say(f"step 1: generated {name} task, replayed exactly by its seed")
    train, validation, test = (
        make_task(stream(seed + offset), count)
        for seed, count in [(TRAIN_SEED, TRAIN), (VALIDATION_SEED, VALIDATION), (TEST_SEED, TEST)]
    )
    report.say(
        f"train inputs {list(train[0].shape)} labels {list(train[1].shape)}; "
        f"validation inputs {list(validation[0].shape)}; test inputs {list(test[0].shape)}"
    )

    report.say("step 2: build the model and the optimizer")
    torch.manual_seed(INIT_SEED + offset)
    model = build()
    initialize(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=WEIGHT_DECAY,
    )
    parameters = list(model.parameters())
    report.say(
        f"{len(parameters)} parameter tensors, {sum(p.numel() for p in parameters)} elements; "
        f"AdamW lr {LEARNING_RATE}, weight decay {WEIGHT_DECAY}, gradient norm <= {MAX_GRADIENT_NORM}"
    )
    _, untrained = validate(model, *test)

    report.say(
        f"step 3: up to {EPOCHS} epochs of {TRAIN // BATCH} batches of {BATCH}, "
        f"early stop after {PATIENCE} epochs without improvement"
    )
    shuffle = stream(SHUFFLE_SEED + offset)
    stopping = EarlyStopping(PATIENCE, MIN_IMPROVEMENT)

    for epoch in range(1, EPOCHS + 1):
        train_loss, skipped = train_epoch(model, optimizer, train, shuffle)
        loss, score = validate(model, *validation)
        report.say(
            f"epoch {epoch}: train {train_loss:.4f}, validation {loss:.4f}, "
            f"accuracy {score:.3f}, skipped {skipped}"
        )
        report.metric(f"{name}.validation_loss", epoch, loss)
        report.metric(f"{name}.validation_accuracy", epoch, score)

        if stopping.observe(loss):
            report.say(
                f"early stop: no improvement for {PATIENCE} epochs, best {stopping.best:.4g}"
            )
            break

    # The test set was used by no step above: not for training, not for stopping.
    report.say("step 4: held-out test accuracy of the final weights")
    loss, trained = validate(model, *test)
    bar = ACCURACY_BAR[name]
    report.say(
        f"test accuracy: untrained {untrained:.3f}, trained {trained:.3f} (loss {loss:.4f}); "
        f"bars: at least {bar} and {MARGIN} over untrained"
    )
    ensure(trained >= bar, f"{name} did not learn: test accuracy {trained:.3f} is below {bar}")
    ensure(
        trained >= untrained + MARGIN,
        f"{name} did not learn: test accuracy {trained:.3f} is not {MARGIN} over untrained {untrained:.3f}",
    )

    report.say("artifacts: summary.txt metrics.csv")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
