"""Hand-written, stdlib-only safetensors reader/writer used as an independent oracle.

This is NOT the upstream safetensors reader. It is written from the published format text
(https://github.com/huggingface/safetensors#format, audited against safetensors 0.8.0
`safetensors/src/tensor.rs`) and the Train Station v1 profile in docs/file-formats.md. It shares
no code with the Rust crate.

  python3 -I spec_oracle.py write DIR   write the permanent fixtures (the two *-requires-grad
                                        files are committed under fixtures/binary/v1-requires-grad/,
                                        the rest under fixtures/binary/v1/)
  python3 -I spec_oracle.py read FILE   strictly parse FILE, print JSON, exit 1 if invalid
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys

MAX_HEADER = 100_000_000
# upstream code -> bytes per element (sub-byte and 8-bit float codes are not Train Station types)
CODES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "C64": 8,
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F16": 2,
    "BF16": 2,
}
LOGICAL = {
    "bool": "BOOL",
    "u8": "U8",
    "i8": "I8",
    "i16": "I16",
    "u16": "U16",
    "i32": "I32",
    "u32": "U32",
    "f32": "F32",
    "c64": "C64",
    "f64": "F64",
    "i64": "I64",
    "u64": "U64",
    "f16": "F16",
    "bf16": "BF16",
}
WIDTH = dict(
    bool=1,
    u8=1,
    i8=1,
    i16=2,
    u16=2,
    i32=4,
    u32=4,
    f32=4,
    c64=8,
    f64=8,
    i64=8,
    u64=8,
    f16=2,
    bf16=2,
    i128=16,
    u128=16,
    c128=16,
)
# logical dtypes that can require gradients (real floating and complex)
DIFFERENTIABLE = {"f16", "bf16", "f32", "f64", "c64", "c128"}


class Invalid(Exception):
    pass


def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    seen = set()
    for key, _ in pairs:
        if key in seen:
            raise Invalid("duplicate key %r" % key)
        seen.add(key)
    return dict(pairs)


def numel(shape: list[int]) -> int:
    count = 1
    for dimension in shape:
        count *= dimension
    return count


def parse(data: bytes) -> tuple[dict, dict | None, bytes]:
    """Returns (header dict, metadata dict or None, payload bytes). Raises Invalid."""
    if len(data) < 8:
        raise Invalid("shorter than 8 bytes")
    (n,) = struct.unpack("<Q", data[:8])
    if n > MAX_HEADER or 8 + n > len(data):
        raise Invalid("header length")
    raw = data[8 : 8 + n]
    if raw[:1] != b"{":
        raise Invalid("header does not begin with {")
    stripped = raw.rstrip(b" ")
    if not stripped.endswith(b"}"):
        raise Invalid("trailing non-space after header object")
    try:
        header = json.loads(stripped.decode("utf-8"), object_pairs_hook=unique_pairs)
    except (ValueError, UnicodeDecodeError) as error:
        raise Invalid("header json: %s" % error)
    if not isinstance(header, dict):
        raise Invalid("header is not an object")
    metadata = header.pop("__metadata__", None)
    if metadata is not None:
        if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
            raise Invalid("__metadata__ values must be strings")
    payload = data[8 + n :]
    spans = []
    for name, info in header.items():
        if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
            raise Invalid("tensor %r members" % name)
        if info["dtype"] not in CODES:
            raise Invalid("unsupported dtype %r" % info["dtype"])
        shape = info["shape"]
        if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
            raise Invalid("shape of %r" % name)
        offsets = info["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(o) is int and o >= 0 for o in offsets)
        ):
            raise Invalid("data_offsets of %r" % name)
        begin, end = offsets
        if end - begin != numel(shape) * CODES[info["dtype"]]:
            raise Invalid("length of %r" % name)
        spans.append((begin, end, name))
    cursor = 0
    for begin, end, name in sorted(spans):
        if begin != cursor:
            raise Invalid("gap or overlap before %r" % name)
        cursor = end
    if cursor != len(payload):
        raise Invalid("payload not fully indexed")
    return header, metadata, payload


def interpret(header: dict, metadata: dict | None, payload: bytes) -> dict:
    """Canonical description: portable view plus Train Station v1 logical view."""
    metadata = dict(metadata or {})
    marker = metadata.pop("train_station.profile", None)
    manifest_text = metadata.pop("train_station.manifest", None)
    digest_text = metadata.pop("train_station.sha256", None)
    requires_grad_text = metadata.pop("train_station.requires_grad", None)
    reserved = [k for k in metadata if k.startswith("train_station.")]
    if reserved:
        raise Invalid("unknown reserved field %r" % reserved)
    manifest = {}
    if marker is not None:
        if marker != "1":
            raise Invalid("unsupported profile %r" % marker)
        if manifest_text is None:
            raise Invalid("marker without manifest")
        parsed = json.loads(manifest_text, object_pairs_hook=unique_pairs)
        if set(parsed) != {"version", "entries"} or parsed["version"] != 1:
            raise Invalid("manifest shape or version")
        manifest = parsed["entries"]
    elif manifest_text is not None:
        raise Invalid("manifest without marker")
    digests = (
        json.loads(digest_text, object_pairs_hook=unique_pairs) if digest_text is not None else {}
    )
    requires_grad = []
    if requires_grad_text is not None:
        requires_grad = json.loads(requires_grad_text, object_pairs_hook=unique_pairs)
        if not isinstance(requires_grad, list) or not all(
            isinstance(n, str) for n in requires_grad
        ):
            raise Invalid("requires_grad is not an array of names")
        if len(set(requires_grad)) != len(requires_grad):
            raise Invalid("repeated requires_grad name")
    entries = {}
    for name, info in sorted(header.items()):
        begin, end = info["data_offsets"]
        wire = payload[begin:end]
        entry = {
            "physical_dtype": info["dtype"],
            "physical_shape": info["shape"],
            "wire_hex": wire.hex(),
        }
        if name in manifest:
            spec = manifest[name]
            if set(spec) != {"dtype", "shape", "codec"}:
                raise Invalid("manifest entry members")
            width = spec["codec"]["wire_width"]
            if info["dtype"] != "U8" or info["shape"] != [numel(spec["shape"]) * width]:
                raise Invalid("extended entry %r is not its manifest U8" % name)
            entry.update(
                logical_dtype=spec["dtype"]["name"],
                logical_shape=spec["shape"],
                extended=True,
                codec=spec["codec"],
            )
        else:
            code = next(k for k, v in LOGICAL.items() if v == info["dtype"])
            entry.update(logical_dtype=code, logical_shape=info["shape"], extended=False)
        entry["requires_grad"] = name in requires_grad
        # A custom dtype's capability is known only to its registered codec, not to this oracle.
        known = entry["logical_dtype"] in WIDTH
        if entry["requires_grad"] and known and entry["logical_dtype"] not in DIFFERENTIABLE:
            raise Invalid("%r requires gradients but its dtype cannot" % name)
        if name in digests:
            if hashlib.sha256(wire).hexdigest() != digests[name]:
                raise Invalid("digest mismatch for %r" % name)
            entry["digest_verified"] = True
        entries[name] = entry
    unknown = set(manifest) - set(header)
    unknown |= set(digests) - set(header)
    unknown |= set(requires_grad) - set(header)
    if unknown:
        raise Invalid("orphan manifest, digest or requires_grad names %r" % sorted(unknown))
    return {
        "profile": "train_station_v1" if marker is not None else "portable",
        "application": dict(sorted(metadata.items())),
        "entries": entries,
    }


# ---------------------------------------------------------------- permanent fixture values
def le(fmt: str, *values: int) -> bytes:
    return struct.pack("<" + fmt, *values)


def bits_f32(pattern: int) -> bytes:
    return struct.pack("<I", pattern)


# name -> (logical dtype, shape, canonical little-endian wire bytes)
VALUES = {
    "bool": ("bool", [3], bytes([1, 0, 1])),
    "i8": ("i8", [3], le("3b", -1, 0, 127)),
    "u8": ("u8", [3], bytes([0, 1, 255])),
    "i16": ("i16", [3], le("3h", -2, 0, 32767)),
    "u16": ("u16", [3], le("3H", 0, 1, 65535)),
    "i32": ("i32", [3], le("3i", -2, 0, 2147483647)),
    "u32": ("u32", [3], le("3I", 0, 1, 4294967295)),
    "i64": ("i64", [3], le("3q", -2, 0, 9223372036854775807)),
    "u64": ("u64", [3], le("3Q", 0, 1, 18446744073709551615)),
    "f32": ("f32", [3], bits_f32(0x80000000) + bits_f32(0x7FC12345) + bits_f32(0x3FC00000)),
    "f64": ("f64", [3], le("3Q", 0x8000000000000000, 0xFFF8123456789ABC, 0x3FF8000000000000)),
    "f16": ("f16", [3], le("3H", 0x8000, 0x7E01, 0x3C00)),
    "bf16": ("bf16", [3], le("3H", 0x8000, 0x7FC1, 0x3F80)),
    "c64": ("c64", [2], le("4I", 0x3F800000, 0x80000000, 0x7FC00001, 0x40000000)),
    "scalar": ("f32", [], bits_f32(0x3F000000)),
    "empty": ("f32", [0, 3], b""),
}
WIDE = {
    "i128": ("i128", [2], le("16b", *([-1] * 16)) + (1 << 100).to_bytes(16, "little")),
    "u128": ("u128", [2], bytes(16) + bytes([255] * 16)),
    "c128": ("c128", [1], le("2Q", 0x8000000000000000, 0x7FF8000000000001)),
    "wide_empty": ("i128", [0], b""),
}


def encode_header(entries: list[tuple[str, str, list[int], bytes]], metadata: dict | None) -> dict:
    """entries: list of (name, physical code, shape, bytes) in payload order."""
    header = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    for name, code, shape, wire in entries:
        header[name] = {"dtype": code, "shape": shape, "data_offsets": [offset, offset + len(wire)]}
        offset += len(wire)
    return header


def assemble(header: dict, payload: bytes, padding: int = 0, indent: int | None = None) -> bytes:
    text = json.dumps(header, separators=(",", ":") if indent is None else None, indent=indent)
    raw = text.encode("utf-8")
    raw += b" " * (padding + (-(len(raw) + padding)) % 8)
    return struct.pack("<Q", len(raw)) + raw + payload


def build(names: list[str], table: dict[str, tuple[str, list[int], bytes]]) -> tuple[list, dict]:
    entries, manifest = [], {}
    for name in sorted(names):
        logical, shape, wire = table[name]
        if logical in LOGICAL:
            entries.append((name, LOGICAL[logical], shape, wire))
        else:
            entries.append((name, "U8", [len(wire)], wire))
            manifest[name] = {
                "dtype": {"name": logical, "version": "1.0.0"},
                "shape": shape,
                "codec": {
                    "name": "le-" + logical,
                    "version": "1.0.0",
                    "wire_width": WIDTH[logical],
                },
            }
    return entries, manifest


def write_all(directory: str) -> None:
    def save(name: str, data: bytes) -> None:
        with open("%s/%s" % (directory, name), "wb") as handle:
            handle.write(data)

    portable = sorted(VALUES)
    entries, _ = build(portable, VALUES)
    header = encode_header(entries, {"note": "portable", "zeta": "last"})
    # Different key order and extra padding than the Rust writer: the reader must not care.
    save("portable-all.safetensors", assemble(header, b"".join(e[3] for e in entries), padding=16))

    table = dict(VALUES, **WIDE)
    entries, manifest = build(sorted(table, reverse=True), table)
    metadata = {
        "stage": "fixture",
        "train_station.profile": "1",
        "train_station.manifest": json.dumps({"version": 1, "entries": manifest}),
    }
    save(
        "v1-all.safetensors",
        assemble(encode_header(entries, metadata), b"".join(e[3] for e in entries)),
    )

    entries, manifest = build(["f32", "scalar", "empty"], VALUES)
    metadata = {
        "train_station.profile": "1",
        "train_station.manifest": json.dumps({"version": 1, "entries": {}}),
    }
    save(
        "v1-empty-manifest.safetensors",
        assemble(encode_header(entries, metadata), b"".join(e[3] for e in entries), indent=2),
    )

    entries, manifest = build(["f32", "i128", "empty", "wide_empty"], dict(VALUES, **WIDE))
    wires = {e[0]: e[3] for e in entries}
    digests = {name: hashlib.sha256(wire).hexdigest() for name, wire in wires.items()}
    metadata = {
        "train_station.profile": "1",
        "train_station.sha256": json.dumps(digests),
        "train_station.manifest": json.dumps({"version": 1, "entries": manifest}),
    }
    save(
        "v1-digests.safetensors",
        assemble(encode_header(entries, metadata), b"".join(e[3] for e in entries)),
    )

    wire = bytes([7]) + struct.pack("<I", 0xDEADBEEF) + bytes([9]) + struct.pack("<I", 5)
    manifest = {
        "point": {
            "dtype": {"name": "test-padded", "version": "1"},
            "shape": [2],
            "codec": {"name": "fields-padded", "version": "1", "wire_width": 5},
        }
    }
    metadata = {
        "train_station.profile": "1",
        "train_station.manifest": json.dumps({"version": 1, "entries": manifest}),
    }
    save(
        "v1-custom.safetensors",
        assemble(encode_header([("point", "U8", [len(wire)], wire)], metadata), wire),
    )

    save("empty-archive.safetensors", struct.pack("<Q", 8) + b"{}      ")

    # requires_grad lists names in any order; the reader must not care.
    table = dict(VALUES, **WIDE)
    entries, manifest = build(["f32", "c128", "i64", "scalar"], table)
    metadata = {
        "train_station.profile": "1",
        "train_station.manifest": json.dumps({"version": 1, "entries": manifest}),
        "train_station.requires_grad": json.dumps(["scalar", "f32", "c128"]),
    }
    save(
        "v1-requires-grad.safetensors",
        assemble(encode_header(entries, metadata), b"".join(e[3] for e in entries)),
    )

    entries, _ = build(["f32", "bf16", "i32"], VALUES)
    metadata = {"note": "portable", "train_station.requires_grad": json.dumps(["bf16", "f32"])}
    save(
        "portable-requires-grad.safetensors",
        assemble(encode_header(entries, metadata), b"".join(e[3] for e in entries)),
    )


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "write":
        write_all(argv[2])
        return 0
    if len(argv) == 3 and argv[1] == "read":
        try:
            with open(argv[2], "rb") as handle:
                header, metadata, payload = parse(handle.read())
            print(json.dumps(interpret(header, metadata, payload), sort_keys=True))
            return 0
        except Invalid as error:
            print("INVALID: %s" % error)
            return 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
