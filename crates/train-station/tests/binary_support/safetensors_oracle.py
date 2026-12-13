"""Upstream safetensors 0.8.0 exchange, without NumPy or PyTorch conversions.

Uses the public raw-byte deserialize/serialize_file API. Keeping the ctypes buffers
alive through serialization preserves NaN payloads, signed zero and integer extremes.
"""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

try:
    import safetensors
except ModuleNotFoundError as error:
    if error.name != "safetensors":
        raise
    print("upstream safetensors package unavailable", file=sys.stderr)
    sys.exit(77)


VERSION = "0.8.0"
DTYPES = {
    "bool": "bool",
    "i8": "int8",
    "u8": "uint8",
    "i16": "int16",
    "u16": "uint16",
    "i32": "int32",
    "u32": "uint32",
    "i64": "int64",
    "u64": "uint64",
    "f16": "float16",
    "bf16": "bfloat16",
    "f32": "float32",
    "f64": "float64",
    "c64": "complex64",
}

# Independent input values, rather than copies of files written by Train Station.
VALUES = {
    "bool": ("bool", [3], "010001"),
    "i8": ("i8", [3], "ff007f"),
    "u8": ("u8", [3], "0001ff"),
    "i16": ("i16", [3], "feff0000ff7f"),
    "u16": ("u16", [3], "00000100ffff"),
    "i32": ("i32", [3], "feffffff00000000ffffff7f"),
    "u32": ("u32", [3], "0000000001000000ffffffff"),
    "i64": ("i64", [3], "feffffffffffffff0000000000000000ffffffffffffff7f"),
    "u64": ("u64", [3], "00000000000000000100000000000000ffffffffffffffff"),
    "f16": ("f16", [3], "0080017e003c"),
    "bf16": ("bf16", [3], "0080c17f803f"),
    "f32": ("f32", [3], "000000804523c17f0000c03f"),
    "f64": ("f64", [3], "0000000000000080bc9a78563412f8ff000000000000f83f"),
    "c64": ("c64", [2], "0000803f000000800100c07f00000040"),
    "scalar": ("f32", [], "0000003f"),
    "empty": ("f32", [0, 3], ""),
}


def read(path: Path) -> dict[str, object]:
    entries = {}
    for name, tensor in safetensors.deserialize(path.read_bytes()):
        entries[name] = {
            "dtype": tensor["dtype"],
            "shape": tensor["shape"],
            "wire_hex": bytes(tensor["data"]).hex(),
        }
    return {"version": safetensors.__version__, "entries": entries}


def write(directory: Path) -> None:
    for variant in ("vectors", "scalars"):
        buffers = []
        tensors = {}
        for name, (dtype, shape, text) in VALUES.items():
            wire = bytes.fromhex(text)
            if variant == "scalars":
                if wire:
                    count = 1
                    for dimension in shape:
                        count *= dimension
                    wire = wire[: len(wire) // count]
                    shape = []
                else:
                    shape = [2, 0, 3]

            # TensorSpec borrows this address; retain every non-null buffer until the
            # synchronous serializer returns, including a backing byte for empty tensors.
            buffer = ctypes.create_string_buffer(wire, max(1, len(wire)))
            buffers.append(buffer)
            tensors[name] = safetensors.TensorSpec(
                dtype=DTYPES[dtype],
                shape=shape,
                data_ptr=ctypes.addressof(buffer),
                data_len=len(wire),
            )

        safetensors.serialize_file(
            tensors,
            str(directory / f"{variant}.safetensors"),
            metadata={"note": 'upstream café "quoted" \\ \n'},
        )


def main() -> None:
    if safetensors.__version__ != VERSION:
        raise RuntimeError(f"expected safetensors {VERSION}, got {safetensors.__version__}")

    command = sys.argv[1]
    if command == "probe":
        print(json.dumps({"version": safetensors.__version__}))
    elif command == "read":
        print(json.dumps(read(Path(sys.argv[2])), sort_keys=True))
    elif command == "write":
        write(Path(sys.argv[2]))
        print(json.dumps({"version": safetensors.__version__, "files": 2}))
    else:
        raise ValueError(f"unknown oracle command {command}")


if __name__ == "__main__":
    main()
