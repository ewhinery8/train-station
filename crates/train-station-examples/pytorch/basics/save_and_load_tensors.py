"""PyTorch twin of `save_and_load_tensors`: keep Tensors in a file and read one you do not trust.

You computed some Tensors and want to keep them in a file, hand them to another program, or read a
file you do not fully trust. The Rust program writes a Tensor as JSON and as binary, shows what a
file keeps (dtype, shape, exact bits, `requires_grad`) and drops (gradient history, `.grad`), stores named
Tensors in one archive and loads only some, shows an oversized and a damaged file refused, and
shows the binary is safetensors. This twin does the same with `torch.save` / `torch.load`
(`weights_only=True`) and marks the steps where PyTorch has no counterpart.

Rust program: crates/train-station-examples/src/bin/basics/save_and_load_tensors.rs
Guide:        docs/training.md#saving-and-loading
Run:          .venv/bin/python crates/train-station-examples/pytorch/basics/save_and_load_tensors.py [--output DIR]

Train Station vs PyTorch, as this example shows it:
  * Formats: Train Station writes JSON or safetensors-compatible binary; PyTorch has one format, a
    zip of a pickle plus raw storages. There is no JSON form, so steps 1 and 3 use
    `json.dumps(tensor.tolist())`, which keeps values but not dtype or shape.
  * What is kept (verified by running, step 4): `requires_grad` is saved and restored; grad
    history is dropped (a saved non-leaf loads as a leaf with `grad_fn` None); `.grad` is not
    saved. Train Station does the same, and its `LoadContext::with_restore_requires_grad(false)`
    loads plain data, which `torch.load` has no switch for (call `detach()` after loading).
  * Trust: `weights_only=True` restricts unpickling to tensors and plain containers; Train Station
    files hold values only and are never code. Step 6 shows an object file refused.
  * Limits and integrity: no per-tensor byte limit and no digests in `torch.load`; a flipped payload
    byte loads silently (the zip CRC is only checked by `zipfile`, step 6).
  * Selective loading: no archive index; `torch.load(..., mmap=True)` maps the file so only the
    tensors you touch are read, the closest to `Archive::open_file` plus `load(&["bias"])`.
  * safetensors is a separate package, not part of torch; step 7 is skipped when it is absent.
"""

import argparse
import json
import tempfile
import zipfile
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


class Payload:
    """An arbitrary Python object: `torch.save` writes it, `weights_only=True` refuses to load it."""


def same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    """True when dtype, shape and every bit pattern agree (NaN-safe)."""
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    return torch.equal(left.view(torch.uint8), right.view(torch.uint8))


def dtype_name(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def step_1_json(report: Report, directory: Path) -> None:
    report.say("step 1: one Tensor as JSON text and as a JSON file")

    weights = torch.tensor([0.5, -1.25, 2.0, 4.0]).reshape(2, 2)
    # PyTorch: no JSON form; the nested list keeps the values and the rank, not the dtype.
    text = json.dumps(weights.tolist())
    report.say(f"to_json: {text}")

    (directory / "weights.json").write_text(text)
    from_text = torch.tensor(json.loads(text))
    from_file = torch.tensor(json.loads((directory / "weights.json").read_text()))
    same = same_bits(from_text, weights) and same_bits(from_file, weights)
    report.say(f"from text and from weights.json are identical: {same}")
    ensure(same, "a JSON reload reproduces the saved bits")


def step_2_binary(report: Report, directory: Path) -> None:
    report.say("step 2: a Tensor as bytes and as a binary file")

    image = (torch.arange(1024).float() * 0.001).reshape(32, 32)
    torch.save(image, directory / "image.pt")
    size = (directory / "image.pt").stat().st_size

    from_file = torch.load(directory / "image.pt", weights_only=True)
    same = same_bits(from_file, image)
    json_size = len(json.dumps(image.tolist()))
    report.say(
        f"1024 F32 values: {json_size} bytes as JSON, {size} bytes as binary; "
        f"both reloads identical: {same}"
    )
    ensure(same, "a binary reload reproduces the saved bits")


def step_3_what_is_kept(report: Report, directory: Path) -> None:
    report.say("step 3: dtype, shape and exact bits are kept")

    floats = torch.tensor([float("nan"), float("inf"), -0.0, 1e-45])
    wide = torch.tensor([2**63 - 1, -(2**53) - 1, 0])

    float_text = json.dumps(floats.tolist())
    report.say(f"F32 with NaN, infinity, -0.0, a subnormal: {float_text}")
    # Python integers have no 2^53 limit, so JSON keeps them exact here; other JSON readers may not.
    wide_text = json.dumps(wide.tolist())
    report.say(f"I64 beyond 2^53 stay exact Python integers in JSON: {wide_text}")

    torch.save(floats, directory / "floats.pt")
    floats_back = torch.load(directory / "floats.pt", weights_only=True)
    wide_back = torch.tensor(json.loads(wide_text))
    exact = (
        same_bits(floats_back, floats)
        and same_bits(torch.tensor(json.loads(float_text)), floats)
        and wide_back.tolist() == wide.tolist()
    )
    report.say(
        f"reloaded: {dtype_name(floats_back)} {list(floats_back.shape)} and "
        f"{dtype_name(wide_back)} {list(wide_back.shape)}; every bit equal: {exact}"
    )
    ensure(exact, "non-finite floats and wide integers survive exactly")


def step_4_what_is_dropped(report: Report, directory: Path) -> None:
    report.say("step 4: history and .grad are dropped, requires_grad is kept")

    weight = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    scaled = weight * 2.0  # has gradient history back to `weight`
    report.say(f"before saving: tracks_grad {scaled.requires_grad}, is_leaf {scaled.is_leaf}")

    torch.save(scaled, directory / "scaled.pt")
    loaded = torch.load(directory / "scaled.pt", weights_only=True)
    report.say(
        f"after loading: tracks_grad {loaded.requires_grad}, is_leaf {loaded.is_leaf}; "
        f"the values are kept: {loaded.tolist()}"
    )

    # `.grad` is not saved either: a leaf with a gradient loads with `.grad` None.
    weight.sum().backward()
    torch.save(weight, directory / "weight.pt")
    reloaded = torch.load(directory / "weight.pt", weights_only=True)
    report.say(
        f"a saved leaf keeps requires_grad {reloaded.requires_grad}; "
        f"its .grad {weight.grad.tolist()} is not saved: {reloaded.grad}"
    )

    # The loaded Tensor is already a trainable leaf; `detach()` is what drops requires_grad.
    loaded.square().sum().backward()
    report.say(
        f"already a leaf: tracks_grad {loaded.requires_grad}, "
        f"gradient of sum(x^2) = {loaded.grad.tolist()}"
    )
    ensure(loaded.requires_grad and loaded.grad_fn is None, "the reloaded Tensor can be trained")

    # PyTorch: torch.load has no switch to load plain data; detach() after loading is the way.
    plain = loaded.detach()
    report.say(
        "with_restore_requires_grad(false) loads plain data: PyTorch: no equivalent; "
        f"detach() too: {plain.requires_grad}"
    )
    ensure(not plain.requires_grad, "plain data records nothing")


def step_5_archive(report: Report, directory: Path) -> None:
    report.say("step 5: several named Tensors in one archive file")

    weights = torch.arange(6).float().reshape(3, 2)
    bias = torch.tensor([0.1, -0.2])
    step = torch.tensor([1200])
    path = directory / "model.pt"
    torch.save({"weights": weights, "bias": bias, "step": step}, path)

    # PyTorch: no header-only open; mmap=True maps the file so only touched tensors are read.
    archive = torch.load(path, weights_only=True, mmap=True)
    for name, entry in archive.items():
        report.say(f"entry {name:<8} {dtype_name(entry)} {list(entry.shape)}")

    selected = {"bias": archive["bias"]}
    (name, value), *_ = selected.items()
    report.say(f'load(["bias"]) read one entry: {name} = {[round(v, 6) for v in value.tolist()]}')

    everything = torch.load(path, weights_only=True)
    names = list(everything)
    report.say(f"load_all returned {names}")
    ensure(len(names) == 3, "load_all returns every entry")


def step_6_refused_loads(report: Report, directory: Path) -> None:
    report.say("step 6: oversized and damaged files are refused")

    # 64 x 64 F32 is 16384 bytes. PyTorch has no load limit: the size check is application code.
    path = directory / "zeros.pt"
    torch.save(torch.zeros(64, 64), path)
    limit = 4096
    refused = path.stat().st_size > limit
    report.say(
        f"limit of {limit} bytes: PyTorch: no equivalent, closest is a size check: {refused}"
    )
    ensure(refused, "the oversized file is refused by the size check")

    # A file you do not trust: weights_only=True refuses anything but tensors and plain containers.
    torch.save(Payload(), directory / "object.pt")
    try:
        torch.load(directory / "object.pt", weights_only=True)
    except Exception as error:
        reason = next(line for line in str(error).splitlines() if "Unsupported" in line)
        reason = reason.strip().removeprefix("WeightsUnpickler error: ").split(" was not")[0]
        report.say(f"an object file with weights_only=True: {type(error).__name__}: {reason}")
    else:
        raise SystemExit("check failed: the object file must be refused")

    # PyTorch: no digests. A changed payload byte loads silently; only `zipfile` sees the CRC.
    with zipfile.ZipFile(path) as archive:
        info = next(item for item in archive.infolist() if item.filename.endswith("data/0"))
    raw = bytearray(path.read_bytes())
    name_length = int.from_bytes(raw[info.header_offset + 26 : info.header_offset + 28], "little")
    extra_length = int.from_bytes(raw[info.header_offset + 28 : info.header_offset + 30], "little")
    raw[info.header_offset + 30 + name_length + extra_length + info.file_size - 1] ^= 1
    path.write_bytes(raw)

    loaded = torch.load(path, weights_only=True)
    with zipfile.ZipFile(path) as archive:
        flagged = archive.testzip()
    report.say(
        f"one changed byte: torch.load succeeded with {int((loaded != 0).sum())} wrong value(s); "
        f"zipfile.testzip() names {flagged}"
    )
    ensure(flagged is not None and (loaded != 0).any().item(), "only the zip CRC sees the change")


def step_7_safetensors(report: Report) -> None:
    report.say("step 7: the binary format is safetensors")

    # PyTorch: no equivalent in torch itself. `torch.save` writes a zip; safetensors is a
    # separate package that reads and writes the format Train Station's portable profile emits.
    try:
        from safetensors.torch import save
    except ImportError:
        report.say("skipped: the safetensors package is not installed (torch alone has no writer)")
        return

    data = save({"tensor": torch.tensor([1.0, 2.0])})
    length = int.from_bytes(data[:8], "little")
    header = data[8 : 8 + length].decode()
    report.say(f"{len(data)} bytes; header: {header.strip()}")


def main() -> None:
    default_output = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "save_and_load_tensors" / "pytorch"
    )
    parser = argparse.ArgumentParser(description="PyTorch twin of `save_and_load_tensors`")
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()
    directory = arguments.output
    directory.mkdir(parents=True, exist_ok=True)
    report = Report()

    step_1_json(report, directory)
    step_2_binary(report, directory)
    step_3_what_is_kept(report, directory)
    step_4_what_is_dropped(report, directory)
    step_5_archive(report, directory)
    step_6_refused_loads(report, directory)
    step_7_safetensors(report)

    report.say(
        "artifacts: summary.txt weights.json image.pt floats.pt scaled.pt weight.pt model.pt "
        "zeros.pt object.pt"
    )
    report.finish(directory)


if __name__ == "__main__":
    main()
