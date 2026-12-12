"""PyTorch twin of the `save_and_load_models` example: keep a trained model, then resume it.

Trains a CNN (convolution, batch norm with running statistics, max pool, linear head) with AdamW;
saves an inference artifact (`state_dict`: parameters and buffers, whose parameters load back
trainable) and a training checkpoint (adds
optimizer state, gradients, the generator state and counters); resumes bit for bit; and shows a
damaged checkpoint refused before anything changes.

Rust program: crates/train-station-examples/src/bin/models_and_training/save_and_load_models.rs
Guide:        docs/training.md#models-and-checkpoints
Run:          .venv/bin/python \
                crates/train-station-examples/pytorch/models_and_training/save_and_load_models.py \
                [--output DIR]   (default: <temp>/train-station-examples/save_and_load_models/pytorch)

The random streams differ (Train Station's counter-based generator vs torch.Generator), so the
generated data, the accuracies and the byte sizes differ; the steps, the checks and the
bit-identical resume are the same. Resume is exact because the CPU kernels are deterministic for
a fixed thread count and the data generator's state is part of the checkpoint;
`torch.use_deterministic_algorithms(True)` is set so a nondeterministic kernel would raise.

Train Station vs PyTorch in this example:
  * Train Station saves a named-Tensor archive with a text manifest and a SHA-256 digest per entry,
    and validates names, shapes, dtypes and digests from the header before reading any payload.
    `torch.save` writes a pickle-based zip; `torch.load(weights_only=True)` refuses everything that
    is not tensors, containers and plain numbers or strings (no code can run) but has no digests:
    a flipped payload byte loads silently. So the checkpoint carries its own manifest and one
    SHA-256 digest, and `check_checkpoint` validates them before the live run changes.
  * `load_state_dict(strict=True)` checks names and shapes but copies with a cast, so an F64 weight
    loads into an F32 parameter without error; the dtype check is explicit here.
  * `requires_grad` is saved by both. `state_dict()` detaches by default, so the inference artifact
    uses `state_dict(keep_vars=True)` to keep it, as Train Station's archive does for its
    parameter Tensors.
  * AdamW's step counts live in `optimizer.state_dict()` as one tensor per parameter and the
    random key is `Generator.get_state()`, an opaque byte tensor; Train Station keeps both as
    integers in the manifest. Batch norm adds a third buffer, `num_batches_tracked`.
"""

import argparse
import hashlib
import pickle
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MODEL = "cnn"
PAUSE_AFTER, EPOCHS = 2, 4
LEARNED_MARGIN = 0.25  # accuracy the model must gain over its untrained self by the first pause
BATCH, BATCH_SEED, HELD_OUT_SEED, MICRO_BATCHES, STEPS_PER_EPOCH = 16, 21, 99, 2, 20
ADAMW = dict(lr=0.02, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
# What a file must agree with before anything is loaded from it.
IDENTITY = {"format": "pytorch-examples.model", "version": "1", "kind": "save_and_load_models"}


class CheckpointError(ValueError):
    """A checkpoint that is refused before any application state changes."""


class Report:
    """Prints each line once and keeps it for `summary.txt`."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def say(self, text: str) -> None:
        print(text)
        self.lines.append(text)

    def finish(self, directory: Path) -> None:
        (directory / "summary.txt").write_text("\n".join(self.lines) + "\n")


def ensure(condition: bool, statement: str) -> None:
    """Raises SystemExit (exit code 1) unless `condition` holds."""
    if not condition:
        raise SystemExit(f"check failed: {statement}")


class Cnn(nn.Module):
    """`[B,8,8,1]` channels-last -> conv3x3 -> batch norm -> relu -> max pool -> linear `[B,3]`."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 16, 3)
        self.norm = nn.BatchNorm2d(16)
        self.head = nn.Linear(16 * 3 * 3, 3)
        with torch.no_grad():  # the Train Station recipe: N(0, 1/fan_in) weights, zero biases
            for layer in (self.conv, self.head):
                layer.weight.normal_(0.0, layer.weight[0].numel() ** -0.5)
                layer.bias.zero_()

    def forward(self, images: Tensor) -> Tensor:
        hidden = self.norm(self.conv(images.permute(0, 3, 1, 2))).relu()
        return self.head(F.max_pool2d(hidden, 2).flatten(1))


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


def tensor_bytes(tensor: Tensor) -> bytes:
    return bytes(tensor.detach().reshape(-1).contiguous().view(torch.uint8).tolist())


def digest(tensors: list[Tensor]) -> str:
    """SHA-256 over the exact bytes of `tensors`."""
    return hashlib.sha256(b"".join(tensor_bytes(tensor) for tensor in tensors)).hexdigest()


class Run:
    """Everything one training run owns: model, optimizer, data generator and counters."""

    def __init__(self, seed: int) -> None:
        torch.manual_seed(seed)  # seed 7 trains; any other values are overwritten by a load
        self.model = Cnn()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), **ADAMW)
        self.generator = torch.Generator().manual_seed(
            BATCH_SEED
        )  # the next batch is drawn from its state
        self.epoch = self.step = 0

    def accumulate(self) -> None:
        """Forward and backward on the next batch; gradients add to those already stored."""
        self.model.train()
        inputs, labels = bars(self.generator, BATCH)
        loss = F.cross_entropy(self.model(inputs), labels)
        (loss / MICRO_BATCHES).backward()

    def update(self) -> None:
        """One optimizer update from the accumulated gradients, which it then clears."""
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.step += 1

    def train_until(self, epoch: int) -> None:
        while self.epoch < epoch:
            for _ in range(STEPS_PER_EPOCH):
                for _ in range(MICRO_BATCHES):
                    self.accumulate()
                self.update()
            self.epoch += 1

    def accumulated(self) -> list[Tensor]:
        """The gradients of every parameter, or none when no update is half accumulated."""
        gradients = [p.grad for p in self.model.parameters()]
        return [] if None in gradients else gradients

    @torch.no_grad()
    def predict(self) -> tuple[Tensor, float]:
        """Logits and accuracy on a fixed held-out batch, using the running statistics."""
        self.model.eval()
        inputs, labels = bars(torch.Generator().manual_seed(HELD_OUT_SEED), 64)
        logits = self.model(inputs)
        return logits, (logits.argmax(1) == labels).float().mean().item()

    def fingerprint(self) -> str:
        """Every checkpointed value as exact bits, to compare two runs."""
        counters = torch.tensor([self.epoch, self.step])
        return digest([counters, self.generator.get_state(), *entries(self.payload()).values()])

    def payload(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rng": self.generator.get_state(),
            "gradients": self.accumulated(),
        }


def entries(payload: dict) -> dict[str, Tensor]:
    """Every tensor of a checkpoint under a flat name, as the archive entries of Train Station."""
    named = {f"model.{name}": tensor for name, tensor in payload["model"].items()}
    for index, state in payload["optimizer"]["state"].items():
        named.update({f"adamw.{kind}.{index}": tensor for kind, tensor in state.items()})
    named["rng"] = payload["rng"]
    named.update({f"gradient.{index}": g for index, g in enumerate(payload["gradients"])})
    return dict(sorted(named.items()))


def save_checkpoint(path: Path, run: Run) -> None:
    """Parameters and buffers, AdamW state, gradients (only when paused inside an update), the
    generator state and the integers: epoch and step."""
    payload = run.payload()
    payload["manifest"] = IDENTITY | {
        "model": MODEL,
        "progress": [run.epoch, run.step],
        "accumulated": int(bool(payload["gradients"])),
        "digest": digest(list(entries(payload).values())),
    }
    torch.save(payload, path)


def check_checkpoint(payload: dict, blank: Run) -> None:
    """Validates the manifest, every name, shape and dtype and the digest against a blank run.
    Raises `CheckpointError` before any state is assigned."""
    manifest = payload["manifest"]
    for key, wanted in (IDENTITY | {"model": MODEL}).items():
        if manifest.get(key) != wanted:
            raise CheckpointError(f"manifest `{key}` is `{manifest.get(key)}`, needs `{wanted}`")

    parameters = list(blank.model.parameters())
    expected = {f"model.{name}": tensor for name, tensor in blank.model.state_dict().items()}
    for index, parameter in enumerate(parameters):
        for kind in ("exp_avg", "exp_avg_sq"):
            expected[f"adamw.{kind}.{index}"] = parameter
        expected[f"adamw.step.{index}"] = torch.zeros(())
    expected["rng"] = blank.generator.get_state()
    if manifest.get("accumulated") == 1:
        expected.update({f"gradient.{index}": p for index, p in enumerate(parameters)})

    found = entries(payload)
    if found.keys() != expected.keys():
        missing, extra = expected.keys() - found.keys(), found.keys() - expected.keys()
        raise CheckpointError(
            f"entry names differ: missing {sorted(missing)}, extra {sorted(extra)}"
        )
    for name, tensor in found.items():
        if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
            raise CheckpointError(f"entry `{name}` is {tensor.dtype} {list(tensor.shape)}")

    if digest(list(found.values())) != manifest["digest"]:
        raise CheckpointError("SHA-256 digest mismatch")


def restore_checkpoint(path: Path) -> Run:
    """Builds a new run from the file. The live run is replaced only if this returns."""
    payload = torch.load(path, weights_only=True)  # tensors and plain values only: no code runs
    run = Run(seed=0)
    check_checkpoint(payload, run)

    run.model.load_state_dict(payload["model"])
    run.optimizer.load_state_dict(payload["optimizer"])
    run.generator.set_state(payload["rng"])
    run.epoch, run.step = payload["manifest"]["progress"]
    for parameter, gradient in zip(run.model.parameters(), payload["gradients"]):
        parameter.grad = gradient.clone()

    return run


def step_1_train(report: Report) -> Run:
    report.say("step 1: build the model and train")

    run = Run(seed=7)
    report.say(f"parameters: {[name for name, _ in run.model.named_parameters()]}")
    report.say(f"buffers: {[name for name, _ in run.model.named_buffers()]}")

    untrained = run.predict()[1]  # inference mode: changes no value
    run.train_until(PAUSE_AFTER)
    accuracy = run.predict()[1]
    report.say(f"epoch {run.epoch}, accuracy {accuracy:.3f} (untrained {untrained:.3f})")
    ensure(accuracy >= untrained + LEARNED_MARGIN, "the model learned before it is saved")

    return run


def step_2_inference(report: Report, directory: Path, run: Run) -> None:
    report.say("step 2: inference artifact")

    path = directory / "inference.pt"
    # keep_vars=True saves the parameters themselves, so requires_grad is kept; the default
    # state_dict() detaches them and the file would hold plain values only.
    torch.save(run.model.state_dict(keep_vars=True), path)
    report.say(f"inference.pt: {path.stat().st_size} bytes")

    loaded = torch.load(path, weights_only=True)
    trainable = sum(tensor.requires_grad for tensor in loaded.values())
    report.say(
        f"loaded with requires_grad restored: {trainable} of {len(loaded)} Tensors (the parameters)"
    )
    ensure(
        trainable == len(list(run.model.parameters())),
        "every parameter, and nothing else, loads trainable",
    )

    served = Run(seed=0)  # new objects with other values; strict=True checks names and shapes
    served.model.load_state_dict(torch.load(path, weights_only=True))
    same = digest([run.predict()[0]]) == digest([served.predict()[0]])
    report.say(f"reloaded model, outputs bit-identical: {same}")
    ensure(same, "the reloaded model predicts like the trained one")


def step_3_checkpoint(report: Report, directory: Path, run: Run) -> None:
    report.say("step 3: training checkpoint")

    path = directory / "checkpoint.pt"
    save_checkpoint(path, run)
    steps = [int(state["step"]) for state in run.optimizer.state_dict()["state"].values()]
    tensors = len(entries(run.payload()))
    report.say(f"checkpoint.pt: {path.stat().st_size} bytes, {tensors} Tensors")
    report.say(f"generator state {len(run.generator.get_state())} bytes, AdamW steps {steps}")


def step_4_resume(report: Report, directory: Path, run: Run) -> None:
    report.say("step 4: resume")

    resumed = restore_checkpoint(directory / "checkpoint.pt")
    run.train_until(EPOCHS)  # the original run never stopped
    resumed.train_until(EPOCHS)
    same = run.fingerprint() == resumed.fingerprint()
    report.say(f"epoch {EPOCHS}, every value bit-identical: {same}")
    ensure(same, "a resumed run equals the uninterrupted run")


def step_5_gradients(report: Report, directory: Path, run: Run) -> None:
    report.say("step 5: pause inside gradient accumulation")

    path = directory / "paused.pt"
    run.accumulate()  # the first of two batches of the next update
    save_checkpoint(path, run)
    run.accumulate()
    run.update()

    kept = restore_checkpoint(path)
    report.say(f"restored {len(kept.accumulated())} gradients, one per parameter")
    kept.accumulate()
    kept.update()

    lost = restore_checkpoint(path)
    lost.optimizer.zero_grad()  # as if the gradients had not been saved
    lost.accumulate()
    lost.update()

    reference = run.fingerprint()
    with_gradients, without = reference == kept.fingerprint(), reference == lost.fingerprint()
    report.say(
        f"equal to the uninterrupted run: with gradients {with_gradients}, without {without}"
    )
    ensure(with_gradients and not without, "gradients make the resume exact")


# Each edit damages a loaded checkpoint in place; the byte-level damage is in `tamper`.
EDITS = {
    "manifest version 2": lambda p: p["manifest"].update(version="2"),
    "renamed entry": lambda p: p["model"].update({"head.kernel": p["model"].pop("head.weight")}),
    "reshaped weight": lambda p: p["model"].update(
        {"head.weight": p["model"]["head.weight"].reshape(144, 3)}
    ),
    "F64 weight": lambda p: p["model"].update({"head.weight": p["model"]["head.weight"].double()}),
    "pickled callable": lambda p: p.update(hook=print),  # not tensors, containers or plain values
}


def tamper(source: Path, destination: Path, alteration: str) -> None:
    """Writes `destination` as a damaged copy of the checkpoint `source`."""
    if alteration in EDITS:
        payload = torch.load(source, weights_only=True)
        EDITS[alteration](payload)
        torch.save(payload, destination)
        return

    raw = bytearray(source.read_bytes())
    if alteration == "truncated file":
        raw = raw[: len(raw) // 2]
    else:  # tensor storage is stored uncompressed: flip the first byte of the head weight
        weight = torch.load(source, weights_only=True)["model"]["head.weight"]
        raw[raw.find(tensor_bytes(weight))] ^= 0x01
    destination.write_bytes(raw)


def step_6_refused(report: Report, directory: Path, run: Run) -> None:
    report.say("step 6: a damaged checkpoint is refused")

    before = run.fingerprint()
    damaged = directory / "damaged.pt"
    for alteration in ["flipped payload byte", "truncated file", *EDITS]:
        tamper(directory / "checkpoint.pt", damaged, alteration)
        try:
            restore_checkpoint(damaged)
        except (CheckpointError, pickle.UnpicklingError, RuntimeError, OSError) as error:
            report.say(f"{alteration}: {type(error).__name__}: {str(error).splitlines()[0][:70]}")
        else:
            raise SystemExit(f"check failed: {alteration} must be refused")
    damaged.unlink()
    ensure(run.fingerprint() == before, "the live run is unchanged")


def main() -> None:
    default = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "save_and_load_models" / "pytorch"
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=default, help="directory for the artifacts")
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    report = Report()

    run = step_1_train(report)
    step_2_inference(report, directory, run)
    step_3_checkpoint(report, directory, run)
    step_4_resume(report, directory, run)
    step_5_gradients(report, directory, run)
    step_6_refused(report, directory, run)

    report.say("artifacts: summary.txt and three .pt files")
    report.finish(directory)


if __name__ == "__main__":
    main()
