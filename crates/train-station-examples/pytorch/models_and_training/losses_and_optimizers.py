"""PyTorch twin of the `losses_and_optimizers` example.

Computes the common losses with hand-checkable numbers, runs five optimizers on the same tiny
problem (minimize `sum(w^2)` from `w = [1, -2]`), then shows gradient accumulation and
global-norm clipping.

Rust program: crates/train-station-examples/src/bin/models_and_training/losses_and_optimizers.rs
Guide:        docs/tutorials/models_and_training/losses_and_optimizers.md
Run:          .venv/bin/python \
                crates/train-station-examples/pytorch/models_and_training/losses_and_optimizers.py \
                [--output DIR]   (default: <temp>/train-station-examples/losses_and_optimizers/pytorch)

Every number in this example is deterministic and independent of the random stream, so the
values printed here match the Rust program (the clipped gradients are printed rounded to six
decimals; Rust prints the shortest float32 text, 0.5999999).

Train Station vs PyTorch in this example:
  * Losses are plain functions of tensors in both. Train Station composes them from public
    operations (`mse_loss`, `huber_loss`, `kl_div_loss`, ...) in the examples package; PyTorch has
    them as `torch.nn.functional` calls: `F.mse_loss`, `F.l1_loss`, `F.huber_loss`,
    `F.binary_cross_entropy_with_logits`, `F.cross_entropy`, `F.kl_div(reduction="batchmean")`
    and `1 - F.cosine_similarity`.
  * Train Station optimizers are structs whose `step(&mut parameters, &gradients)` takes the
    gradients explicitly; a `torch.optim.Optimizer` owns its parameter list and reads each
    `p.grad` itself (so clipping edits `p.grad` in place before `step()`).
  * The optimizer equations are the same ones: SGD velocity `v = m v + g`, AdamW decoupled weight
    decay, RMSprop and Adagrad with epsilon added after the square root. Checked against a
    hand-written float32 version of the Train Station equations (max difference 3e-8 over the
    trajectories), so the settings below are the Train Station values one for one.
  * `backward()` adds into `.grad` (as `backward` does in Train Station), which is what makes
    gradient accumulation work; `zero_grad()` clears it (to None by default) like
    `zero_gradients`, which clears the published gradient.
  * `clip_grad_norm_` clips `p.grad` in place and returns the total norm; Train Station's
    `clip_global_norm` returns the clipped gradients and the norm as a Tensor.
"""

import argparse
import tempfile
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

UPDATES, LOG_EVERY = 200, 20
INITIAL_LOSS = 5.0  # sum(w^2) at the start, w = [1, -2]
LEARNED_FRACTION = 0.01  # every optimizer must end below this fraction of the initial loss


class Report:
    """Prints each line once and keeps it for `summary.txt`; collects the metric series."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.metrics = ["series,step,value"]

    def say(self, text: str) -> None:
        print(text)
        self.lines.append(text)

    def metric(self, series: str, step: int, value: float) -> None:
        ensure(value == value and abs(value) != float("inf"), f"metric {series} is not finite")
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


def fixed(values: Tensor) -> str:
    """Fixed six-decimal text for a host value list, e.g. `[0.500000, -1.250000]`."""
    return "[" + ", ".join(f"{value:.6f}" for value in values.tolist()) + "]"


def leaf(*values: float) -> Tensor:
    return torch.tensor(values, requires_grad=True)


def step_1_regression(report: Report) -> None:
    report.say("step 1: regression losses")

    prediction = leaf(1.0, 2.0, 3.0)
    target = torch.tensor([1.0, 1.0, 5.0])
    loss = F.mse_loss(prediction, target)
    loss.backward()

    report.say(f"mse_loss    {loss.item():.4f} (hand: (0 + 1 + 4) / 3)")
    report.say(f"d mse_loss / d prediction = 2 (p - t) / 3 -> {fixed(prediction.grad)}")
    report.say(f"l1_loss     {F.l1_loss(prediction, target).item():.4f} (hand: (0 + 1 + 2) / 3)")
    huber = F.huber_loss(prediction, target, delta=1.0).item()
    report.say(f"huber_loss  {huber:.4f} (delta 1: quadratic near 0, linear beyond)")


def step_2_classification(report: Report) -> None:
    report.say("step 2: classification and similarity losses")

    # Logits +-1000 would overflow a hand-written sigmoid; the logit form stays finite.
    logits = torch.tensor([1000.0, -1000.0])
    labels = torch.tensor([0.0, 1.0])
    stable = F.binary_cross_entropy_with_logits(logits, labels).item()
    report.say(f"bce_with_logits_loss at +-1000 -> {stable} (finite)")
    ensure(abs(stable) != float("inf") and stable == stable, "the logit form is stable")

    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0], [1.0, 1.0, 1.0]])
    classes = torch.tensor([0, 2, 1])
    # Composed by hand from log_softmax and gather, as the Rust loss is; torch fuses it in F.
    composed = -F.log_softmax(logits, dim=1).gather(1, classes.unsqueeze(1)).mean().item()
    fused = F.cross_entropy(logits, classes).item()
    report.say(f"cross_entropy {composed:.4f}; torch's fused F.cross_entropy {fused:.4f}")
    ensure(abs(composed - fused) < 1e-6, "composed equals fused")

    log_probabilities = F.log_softmax(logits, dim=1)
    uniform = torch.full((3, 3), 1.0 / 3.0)
    kl = F.kl_div(log_probabilities, uniform, reduction="batchmean").item()
    report.say(f"kl_div_loss(log_probs, uniform) {kl:.4f}")

    up, along = torch.tensor([0.0, 1.0]), torch.tensor([0.0, 2.0])
    cosine = (1.0 - F.cosine_similarity(up, along, dim=-1, eps=1e-8)).mean().item()
    report.say(f"cosine_loss of parallel vectors {cosine:.4f}")


def descend(
    report: Report, name: str, make_optimizer: Callable[[list[Tensor]], torch.optim.Optimizer]
) -> None:
    """Minimizes `sum(w^2)` from `w = [1, -2]`, reports sparsely and fails unless the loss ends
    below `LEARNED_FRACTION` of its starting value."""
    parameters = [leaf(1.0, -2.0)]
    optimizer = make_optimizer(parameters)

    for count in range(1, UPDATES + 1):
        loss = parameters[0].square().sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()  # clears the gradient, as `zero_gradients` does

        if count % LOG_EVERY == 0:
            report.metric(f"{name}.loss", count, loss.item())
            report.say(f"{name:<13} update {count}: w = {fixed(parameters[0].detach())}")

    last = parameters[0].detach().square().sum().item()
    report.say(f"{name:<13} loss {INITIAL_LOSS:.4f} -> {last:.6f}")
    ensure(last < LEARNED_FRACTION * INITIAL_LOSS, "the optimizer minimizes the loss")


def step_3_optimizers(report: Report) -> None:
    report.say("step 3: optimizers minimize sum(w^2) from w = [1, -2]")
    optim = torch.optim

    # SGD velocity v = m v + g; plain p -= lr v; Nesterov p -= lr (g + m v): torch's convention.
    descend(report, "sgd_momentum", lambda p: optim.SGD(p, lr=0.1, momentum=0.9))
    descend(report, "nesterov", lambda p: optim.SGD(p, lr=0.1, momentum=0.9, nesterov=True))
    # AdamW decoupled decay p *= 1 - lr wd, then the bias-corrected Adam step.
    adamw = dict(lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    descend(report, "adamw", lambda p: optim.AdamW(p, **adamw))
    # RMSprop and Adagrad both add epsilon after the square root, as Train Station does.
    descend(report, "rmsprop", lambda p: optim.RMSprop(p, lr=0.1, alpha=0.9, eps=1e-8))
    descend(report, "adagrad", lambda p: optim.Adagrad(p, lr=0.5, lr_decay=0.0, eps=1e-10))


def step_4_accumulation_and_clipping(report: Report) -> None:
    report.say("step 4: accumulate microbatches, then clip the global norm")

    inputs = torch.tensor([1.0, 2.0, 3.0])
    targets = torch.tensor([2.0, 4.0, 7.0])
    weight = leaf(1.0)

    # Two microbatches of 2 and 1 samples, each weighted by the full batch size of 3.
    for start, length in [(0, 2), (2, 1)]:
        errors = inputs[start : start + length] * weight - targets[start : start + length]
        (errors.square().sum() / 3.0).backward()  # backward adds into weight.grad

    accumulated = weight.grad
    report.say(f"accumulated gradient {fixed(accumulated)} (full batch: 2 (-1 - 4 - 12) / 3)")
    ensure(
        abs(accumulated.item() + 34.0 / 3.0) < 1e-5, "accumulation equals the full-batch gradient"
    )

    first, second = torch.zeros(2, requires_grad=True), torch.zeros(1, requires_grad=True)
    first.grad, second.grad = torch.tensor([3.0, 0.0]), torch.tensor([4.0])
    norm = torch.nn.utils.clip_grad_norm_([first, second], max_norm=1.0)
    clipped = [first.grad.tolist(), second.grad.tolist()]
    clipped = [[round(value, 6) for value in row] for row in clipped]
    report.say(f"norm {norm.item():.1f} clipped to 1 -> {clipped}")


def main() -> None:
    default = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "losses_and_optimizers" / "pytorch"
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=default, help="directory for summary.txt")
    arguments = parser.parse_args()
    report = Report()

    step_1_regression(report)
    step_2_classification(report)
    step_3_optimizers(report)
    step_4_accumulation_and_clipping(report)

    report.say("artifacts: summary.txt metrics.csv")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
