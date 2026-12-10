"""PyTorch twin of `tensors`: create, view, broadcast, reduce, index, cast, move and draw Tensors.

You have a few numbers and want to know how Tensors behave: how to create them, read their shape
and dtype, slice and combine them, reduce them, pick elements by index or mask, change dtype, move
between devices, draw replayable random values, and what a mistake looks like. Every step prints
what it did, with the same `step N:` lines as the Rust program.

Rust program: crates/train-station-examples/src/bin/basics/tensors.rs
Guide:        docs/tutorials/basics/tensors.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/basics/tensors.py [--output DIR]

Train Station vs PyTorch, as this example shows it:
  * Views: a Train Station in-place method on a view rebinds only the view handle (the base is
    never changed); in PyTorch `view.add_(100)` writes through shared storage and the base changes.
    Step 2 shows both and the `.clone()` that gives copy semantics.
  * Dtype casts: Train Station refuses an inexact F32 -> I64 cast unless you choose a rounding
    mode, and the error appears when a deferred result is realized; PyTorch `.to(torch.int64)`
    truncates silently and runs eagerly.
  * Random values: Train Station takes an explicit key per call; a PyTorch `torch.Generator` holds
    hidden state that each draw advances. Step 8 replays a draw by saving and restoring that state.
  * Errors: Train Station methods return `Result` (kind `Shape`, `Device`); PyTorch raises
    `RuntimeError`.
  * Dtype names print as PyTorch spells them (`float32`), not `f32`.
Random streams differ from Train Station's counter-based generator, so only structure and
deterministic values match; nothing here depends on a random value.
"""

import argparse
import tempfile
from pathlib import Path

import torch


class Report:
    """Prints each line once and keeps it for `summary.txt`."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def say(self, text: str) -> None:
        print(text)
        self.lines.append(text)

    def finish(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.txt").write_text("\n".join(self.lines) + "\n")


def ensure(condition: bool, message: str) -> None:
    """Raises SystemExit with `message` when a stated property does not hold."""
    if not condition:
        raise SystemExit(f"check failed: {message}")


def show(tensor: torch.Tensor) -> str:
    """Observation boundary: a float Tensor as six-decimal host text."""
    return "[" + ", ".join(f"{value:.6f}" for value in tensor.flatten().tolist()) + "]"


def dtype_name(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def step_1_create(report: Report) -> torch.Tensor:
    report.say("step 1: create (F32 on the CPU by default)")

    scalar = torch.tensor(2.5)
    matrix = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)
    classes = torch.tensor([1, 2, 3])

    report.say(f"scalar {list(scalar.shape)} {dtype_name(scalar)}, rank {scalar.ndim}")
    report.say(f"matrix {list(matrix.shape)} {dtype_name(matrix)}")
    report.say(f"classes {list(classes.shape)} {dtype_name(classes)}")

    report.say(f"arange(0,5,1) {show(torch.arange(0.0, 5.0, 1.0))}")
    report.say(f"linspace(0,1,5) {show(torch.linspace(0.0, 1.0, 5))}")
    report.say(f"full([2], 7) {show(torch.full((2,), 7.0))}")

    return matrix


def step_2_views(report: Report, matrix: torch.Tensor) -> None:
    report.say("step 2: views share data, updates copy")

    report.say(f"transpose {list(matrix.transpose(0, 1).shape)} -> {show(matrix.transpose(0, 1))}")
    report.say(f"select row 1 -> {show(matrix.select(0, 1))}")
    report.say(f"narrow columns 1..3 -> {show(matrix.narrow(1, 1, 2))}")

    # PyTorch difference: `reshape` of a contiguous Tensor is a view and `add_` writes through the
    # shared storage, so the base changes. Train Station rebinds the view handle and keeps the base.
    base = matrix.clone()
    view = base.reshape(3, 2)
    view.add_(100.0)
    report.say(f"view after add_(100) -> {show(view)}")
    report.say(f"PyTorch: the base changed too -> {show(base)}")
    ensure(base[0, 0].item() == 101.0, "an in-place update writes through the shared storage")

    # PyTorch way to get Train Station's behaviour: clone first, then update the copy.
    copy = matrix.reshape(3, 2).clone().add_(100.0)
    report.say(f"clone().add_(100) -> {show(copy)}; matrix is unchanged -> {show(matrix)}")
    ensure(matrix[0, 0].item() == 1.0, "the base keeps its value")


def step_3_broadcasting(report: Report, matrix: torch.Tensor) -> None:
    report.say("step 3: broadcasting and its errors")

    row = torch.tensor([10.0, 20.0, 30.0])
    column = torch.tensor([100.0, 200.0]).unsqueeze(1)

    report.say(f"[2,3] + [3]   -> {show(matrix + row)}")
    report.say(f"[2,3] + [2,1] -> {show(matrix + column)}")

    # PyTorch raises where Train Station methods return an `Err`.
    wrong = torch.tensor([1.0, 2.0])
    try:
        matrix + wrong
    except RuntimeError as error:
        report.say(f"[2,3] + [2] -> {type(error).__name__} error: {error}")
        return
    raise SystemExit("check failed: [2,3] + [2] cannot broadcast")


def step_4_reductions(report: Report, matrix: torch.Tensor) -> None:
    report.say("step 4: reductions name their axes")

    columns = matrix.sum(dim=0)
    row_means = matrix.mean(dim=1, keepdim=True)
    report.say(f"sum() {matrix.sum().item():g}")
    report.say(f"sum over axis 0 {list(columns.shape)} {show(columns)}")
    report.say(f"mean over axis 1, keepdim {list(row_means.shape)} {show(row_means)}")

    # exp(1000) overflows F32, so the stable form subtracts the maximum first.
    huge = torch.tensor([1000.0, 1000.0])
    report.say(f"logsumexp([1000, 1000]) {show(huge.logsumexp(dim=0, keepdim=False))}")
    ensure(torch.isinf(huge.exp().sum()).item(), "the naive form overflows")


def step_5_indexing_and_masks(report: Report) -> None:
    report.say("step 5: indexing and masks")

    values = [4.0, -1.0, 7.0, 2.0, 0.0, 5.0, -3.0, 6.0, 9.0, 1.0, 8.0, -2.0]
    scores = torch.tensor(values).reshape(3, 4)

    report.say(f"scores[1, 1..3] -> {show(scores[1, 1:3])}")

    rows = scores.index_select(0, torch.tensor([2, 0]))
    report.say(f"index_select rows [2, 0] -> {show(rows)}")

    columns = torch.tensor([2, 1, 0]).unsqueeze(1)
    report.say(f"gather one column per row [2, 1, 0] -> {show(scores.gather(1, columns))}")

    selected = scores.masked_select(scores > 0)
    report.say(f"masked_select(scores > 0) -> shape {list(selected.shape)} {show(selected)}")

    best = scores.argmax(dim=1).tolist()
    report.say(f"argmax per row -> {best}")
    ensure(best == [2, 3, 0], "the largest score of each row")


def step_6_dtypes(report: Report) -> None:
    report.say("step 6: dtype conversion is explicit, never silent")

    fractions = torch.tensor([2.9, -2.9, 0.4])
    wide = fractions.to(torch.float64).square().sum()
    report.say(f"F32 -> F64, square, sum computes in {dtype_name(wide)}: {wide.item():.6f}")

    # PyTorch: no equivalent of the exact-by-default refusal. `.to(torch.int64)` truncates 2.9
    # silently and eagerly; the closest explicit rounding rules are torch.round/floor/ceil/trunc.
    truncated = fractions.to(torch.int64)
    report.say(
        f"F32 -> I64 never refuses in PyTorch; it truncates silently -> {truncated.tolist()}"
    )
    report.say(f"explicit rules: round -> {fractions.round().to(torch.int64).tolist()}")
    ensure(truncated.tolist() == [2, -2, 0], "truncation drops the fraction toward zero")
    report.say(f"Truncate -> {truncated.tolist()}")


def step_7_devices(report: Report) -> None:
    report.say("step 7: explicit device transfer")

    value = torch.tensor([1.0, 2.0])
    same = value.to("cpu")
    report.say(f"to(cpu) keeps the device and returns the same Tensor: {same is value}")
    ensure(same.device == value.device, "the CPU stays the CPU")

    if torch.cuda.is_available():
        moved = value.to("cuda")
        report.say(f"a GPU is one more device: to(cuda) -> {moved.device}")
    else:
        report.say("skipped: to(cuda) needs a CUDA device and none is available")

    # A destination PyTorch does not know is refused with a RuntimeError.
    try:
        value.to("nonexistent")
    except RuntimeError as error:
        report.say(f"an unknown device -> {type(error).__name__} error")
        return
    raise SystemExit("check failed: an unregistered device")


def step_8_random_keys(report: Report) -> None:
    report.say("step 8: random Tensors take a key")

    # PyTorch: no explicit key. A Generator holds hidden state that each draw advances; saving
    # and restoring `get_state()` is the closest to naming a position in the stream.
    generator = torch.Generator().manual_seed(42)
    key = generator.get_state()
    first = torch.rand(2, 3, generator=generator)
    generator.set_state(key)
    replay = torch.rand(2, 3, generator=generator)
    advanced = torch.rand(2, 3, generator=generator)

    ensure(torch.equal(first.view(torch.int32), replay.view(torch.int32)), "same state replays")
    ensure(not torch.equal(first, advanced), "an advanced generator draws new values")
    report.say(
        f"same state: identical bits; generator advanced by {first.numel()} samples: new values"
    )


def main() -> None:
    default_output = Path(tempfile.gettempdir()) / "train-station-examples" / "tensors" / "pytorch"
    parser = argparse.ArgumentParser(description="PyTorch twin of the `tensors` example")
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()
    report = Report()

    matrix = step_1_create(report)
    step_2_views(report, matrix)
    step_3_broadcasting(report, matrix)
    step_4_reductions(report, matrix)
    step_5_indexing_and_masks(report)
    step_6_dtypes(report)
    step_7_devices(report)
    step_8_random_keys(report)

    report.say("artifacts: summary.txt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
