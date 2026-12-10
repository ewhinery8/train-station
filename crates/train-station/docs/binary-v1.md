# Train Station binary Tensor archives, version 1

Status: frozen for version 1. A version-1 archive written by any release must remain loadable
by every later reader; `tests/fixtures/binary/v1/` holds permanent examples produced by an
independent hand-written writer (`tests/binary_support/spec_oracle.py`),
never by this crate.

The container is **safetensors framing**, not a new format: an eight-byte little-endian header
length, a bounded UTF-8 JSON header, then the concatenated little-endian tensor payloads. The
specification followed is [huggingface/safetensors#format](https://github.com/huggingface/safetensors#format),
audited against `safetensors/src/tensor.rs` at release **0.8.0** (dtype codes, 100,000,000-byte
header maximum, exact contiguous coverage, sorted-offset validation, space padding). No pickle,
object deserialization, path extraction or executable payload exists. The Portable profile's
compatibility contract is equal dtype, shape and canonical bytes in both directions with upstream
Python `safetensors` **0.8.0**, enforced by the release gate below. The hand-written oracle checks
the additional Train Station v1 profile semantics separately.

A Tensor archive carries logical values and shapes only: no storage layout, aliasing, gradients,
graph history, device identity or runtime-local identifiers. Loaded values are detached CPU
Tensors in the load context.

## Layout

```
offset 0        u64 little endian: N, the byte length of the header
offset 8        N bytes: the header, a JSON object, UTF-8
offset 8 + N    payload: every tensor's canonical little-endian bytes, back to back
```

The header is one JSON object. Members:

| Member | Value |
|---|---|
| `__metadata__` | optional object whose values are all strings (free-form string-to-string map) |
| any other name | tensor object `{"dtype": CODE, "shape": [dims], "data_offsets": [begin, end]}` |

* Offsets are relative to the first payload byte; `end - begin` equals `product(shape) * width`.
  `[]` is a scalar; a zero dimension gives an empty range. Ranges, sorted by offset, must start
  at 0 and cover the payload exactly: no gap, overlap, reversed range or trailing byte. Several
  zero-length ranges may share one offset.
* The first header byte must be `{`. Only ASCII spaces may follow the closing brace (the
  specification allows trailing space padding to keep the payload aligned). Writers pad the header
  with spaces to a multiple of eight bytes, so every payload begins at a file offset that is a
  multiple of eight. That padding is not padding between tensor payloads: there is none.
* Duplicate names, a repeated `__metadata__`, repeated members inside an object, unknown tensor
  members, non-string metadata values, and unrecognized dtype codes are errors. Recognized but
  unsupported dtypes remain inspectable, as described below. Names are compared
  after JSON string decoding, so `"a"` and `"a"` are the same name.
* `N` is limited by the caller's `metadata_bytes` and, independent of policy, by the 100,000,000
  byte format maximum. Header size, entry count, rank, name length, overflowing products and
  every range are checked before any payload byte is read or any Tensor is allocated.
* This reader is stricter than serde-based upstream parsing in two documented ways: unknown tensor
  members are rejected, and only spaces (not other JSON whitespace) may follow the closing brace.

## Dtypes

| Logical dtype | Safetensors code | Bytes | Wire bytes |
|---|---|---:|---|
| `bool` | `BOOL` | 1 | `0x00` or `0x01` only; any other byte is malformed |
| `u8` `i8` | `U8` `I8` | 1 | two's complement |
| `i16` `u16` | `I16` `U16` | 2 | little endian |
| `i32` `u32` | `I32` `U32` | 4 | little endian |
| `i64` `u64` | `I64` `U64` | 8 | little endian |
| `f16` `bf16` | `F16` `BF16` | 2 | IEEE/bfloat bit pattern, little endian (payload bits preserved) |
| `f32` `f64` | `F32` `F64` | 4, 8 | IEEE bit pattern, little endian (NaN payloads and signed zero preserved) |
| `c64` | `C64` | 8 | `f32` real then `f32` imaginary, little endian |
| `i128` `u128` `c128` | none | 16 | little endian; `c128` is `f64` real then `f64` imaginary |
| custom | none | codec width | the registered codec's canonical bytes |

The wire bytes are exactly the explicit built-in codecs `le-<dtype>` version `1.0.0` of the
companion crate, so file data is always little endian: big-endian hosts convert through the
codecs. Recognized codes without a Train Station logical type are `F4`, `F6_E2M3`, `F6_E3M2`,
`F8_E4M3`, `F8_E5M2`, `F8_E8M0`, `F8_E4M3FNUZ` and `F8_E5M2FNUZ`, as defined by
[safetensors 0.8.0](https://github.com/huggingface/safetensors/blob/v0.8.0/safetensors/src/tensor.rs).
Opening retains these entries as `Encoding::UnsupportedSafetensors`, with the original code in
`EntryMetadata::dtype_name()`, an empty `dtype_version()`, and the declared shape and byte range.
Their ranges must still agree with the shape and bit width; packed sub-byte entries must end on
a byte boundary. Inspection reads no payload. Selecting an unsupported entry, including through
`load_all`, fails with `UnsupportedCodec` naming both the entry and the dtype code before any
payload read or Tensor allocation. Supported entries in the same archive can be loaded normally.
Unrecognized codes still fail at open with `UnsupportedCodec`. `C64` requires a safetensors
release that defines it (0.8.0 does).

`IoError` is `Send + Sync` and retains a source with those same bounds. `IoErrorKind`,
`SafetensorsDtype`, `Encoding` and `ArchiveProfile` are non-exhaustive; downstream matches need
a fallback arm.

## Profiles

### Portable

Native codes only; no `train_station.*` metadata field. Unsupported values (`i128`, `u128`,
`c128`, custom dtypes) fail with `UnsupportedCodec` before the first byte reaches the
destination; no dtype code is ever invented. Select with `ArchiveOptions::with_profile(Portable)`.

### Upstream compatibility gate

`tests/binary_oracle.rs` invokes the upstream Python package through the crate-local
`tests/binary_support/safetensors_oracle.py`. Its public raw-byte `deserialize` and
`serialize_file`/`TensorSpec` APIs avoid framework dtype conversions; NumPy and PyTorch are
unnecessary. The package is an external reference process, not a Rust dependency.
The API is pinned to [safetensors 0.8.0](https://github.com/huggingface/safetensors/blob/v0.8.0/bindings/python/src/lib.rs).

The gate exchanges two files in each direction, each containing all 14 native portable dtypes:
one with vectors and one with scalars, plus zero-extent entries. It compares exact bytes,
including NaN payloads, signed zero and integer extremes, along with dtype and shape. Upstream
also reads the permanent portable and empty-archive fixtures. An unindexed payload byte is a
negative control. The original hand-written profile, digest, custom-codec and fixture-reproduction
checks remain in the same test target.

With Python `safetensors==0.8.0` installed in the selected interpreter, run from the repository:

```sh
TS_REQUIRE_SAFETENSORS_ORACLE=1 \
  cargo test -p train-station --features io --test binary_oracle -- --nocapture
```

`TS_SAFETENSORS_PYTHON` can select an interpreter by executable path (for example, one in a
virtual environment); the default is `python3`. Python runs with `-I`. With
`TS_REQUIRE_SAFETENSORS_ORACLE=1`, a missing interpreter or package fails the gate. An installed
package with another version, or any oracle error, also fails. Without the requirement variable,
an unavailable interpreter or package produces an explicit skip for local development.

Repeat the required target from the extracted Cargo package using its manifest and the V3
dependency setup. Both scripts and the permanent fixtures are inside the package; neither oracle
reads files outside it. Record the printed upstream version, positive test/file counts, source
and package identities, and both command results in the W6 execution record. Source inspection
alone does not supply that execution evidence. Other-platform and filesystem checks (HW-09 in the hardware validation backlog)
remain separate, and upstream timing belongs to B1–B5.

W6 verified this gate on Linux x86-64 GNU/WSL2 on 1 December 2026 with safetensors 0.8.0:
all four tests passed in both the checkout and the extracted Cargo package. Each exchanged file
contained 16 entries covering the 14 portable dtypes. The two permanent fixtures, malformed
payload control and missing-interpreter regression passed. Logs and SHA256 identities are kept
in the maintainers' W6 execution record; HW-09 in the hardware validation backlog retains the other-platform and filesystem limits.

### Train Station v1 (default writer profile)

Entries with a native code stay ordinary tensors. Every other logical type is stored as a
physical `U8` entry of shape `[wire_bytes]` holding the canonical codec bytes, described by the
manifest. **A generic safetensors reader sees such an entry as an opaque byte tensor and cannot
tell what it holds**; only a reader of this profile reconstructs the logical type.

`__metadata__` always contains, even when no entry is extended:

| Key | Value |
|---|---|
| `train_station.profile` | the string `"1"` |
| `train_station.manifest` | a JSON object string, below |

Manifest (version 1), a JSON object with exactly the members `version` (the integer 1) and
`entries`:

```json
{"version":1,"entries":{
  "<entry name>":{
    "dtype":{"name":"i128","version":"1.0.0"},
    "shape":[2,3],
    "codec":{"name":"le-i128","version":"1.0.0","wire_width":16}}}}
```

* `entries` maps each extended entry's name to exactly `dtype`, `shape` and `codec`. `dtype`
  holds exactly `name` and `version`; `codec` holds exactly `name`, `version` and `wire_width`
  (bytes per logical element, positive). Unknown members, repeated members and repeated names
  are errors; whitespace is free.
* Each manifest entry must name a physical tensor whose dtype is `U8`, whose shape is
  `[product(shape) * wire_width]` and whose range has exactly that length. A manifest entry
  without a physical tensor, and a logical dtype that has a native code (it must be ordinary),
  are errors.
* Writers emit the manifest in compact form with entries in ascending name (byte) order.
* A custom dtype is identified by its registered dtype name/version and codec name/version/width.
  Loading resolves them against the **explicit** registry in the load context; unknown versions,
  names or widths are errors and nothing is ever loaded from the file as code.

Evolution rules. A profile value other than `"1"` or a manifest `version` other than 1 is
`UnsupportedVersion`; a reader never reinterprets a future version as version 1. A marker without
a manifest, a manifest without a marker, and any other `train_station.`-prefixed key are
`MalformedData`. **An archive with neither marker nor manifest is ordinary safetensors**: plain
`U8` cannot reveal that someone stripped the profile metadata. Applications that expect Train
Station data must set `ArchiveReadOptions::require_profile(ProfileRequirement::TrainStationV1)`;
the crate never claims a stripped marker is detectable. The profile semantics are mandatory
reload information and are unaffected by application metadata.

### Application fields

`ApplicationFields` are bounded string pairs written to `__metadata__` in ascending key order.
The `train_station.` prefix is reserved and rejected on insertion, so user fields cannot collide
with `train_station.profile`, `train_station.manifest` or `train_station.sha256`.

## Deterministic ordering

* Header: `__metadata__` first (keys ascending by byte order), then the tensors in payload order.
* Payload: descending file element width (8, 4, 2, 1 bytes), then ascending entry name by byte
  order; extended entries are width 1. Every entry therefore starts at a multiple of its element
  width relative to the (8-aligned) payload start. File offsets never prove native pointer
  alignment of a loaded Tensor.
* Input order does not change the bytes. Output is compact JSON with no insignificant whitespace.

## Integrity

`train_station.sha256` is an optional JSON object string mapping entry names to the SHA-256 of
the entry's exact canonical wire range, as 64 lowercase hexadecimal digits (uppercase, other
lengths and non-hex bytes are errors; a digest for a name with no tensor is an error). It is
independent of the profile. The digest of an empty range is that of the empty string. Digests use
the crate's public streaming `Sha256` (`new`, `update`, `finalize`) or its one-shot
`Sha256::digest` function, derived from [FIPS 180-4](https://doi.org/10.6028/NIST.FIPS.180-4).
Portable integer arithmetic is the default. `Sha256::try_new_sha_ni` explicitly selects
SHA-NI only after detecting both `sha` and `sse4.1` on x86-64; otherwise it returns `None`.
`Sha256::new_portable` forces the fallback for validation. Default promotion awaits B1/B3
measurements, with B4 owning its disposition.

Arithmetic per compression block: both bodies consume 64 bytes in 64 rounds. The portable
body uses a 256-byte message schedule; SHA-NI uses a 64-byte ring, 32 SHA256RNDS2
instructions and 12 each of SHA256MSG1/SHA256MSG2. Both consume the same 256 bytes of round
constants. Streams own their state and one 64-byte tail buffer, without allocation or helper
threads. Tiny/empty messages, padding boundaries, unaligned input and long streams are the
correctness and future timing controls; no speedup is claimed from these arithmetic counts.

* Default writing omits digests. Default reading verifies every digest of a **selected** entry
  while its bytes are decoded (no second read) and fails with `IoErrorKind::Integrity` on mismatch;
  `require_digests(true)` additionally rejects a selected entry that declares none.
* Opening structurally validates every declaration, but a digest is neither read nor claimed
  verified for an unselected entry. Verifying the whole archive means loading every entry
  (`load_all`).
* A digest detects a payload that differs from the declared bytes; it does not authenticate the
  archive. Anyone who can rewrite the file can rewrite the digests and the header; keep
  authenticity separate. Without a declared digest a same-length corruption of a payload can
  go undetected. Digests do not make several entries a consistent application snapshot.

Pass counts when writing with digests: a **generic `Write`** traverses every payload twice (a
hash pass into SHA-256 over the immutable snapshot, then the write) and buffers no whole tensor;
a **seekable file** or `to_binary` traverses once through a hashing tee and then overwrites the
reserved fixed-width 64-character digest fields in the header, before the file is published.

## Reading

`Archive::open` reads the length prefix and the bounded header only. While decoding that
header, the visitor checks the entry count before retaining a tensor name or decoding its
row, rank before decoding each additional axis, and decoded UTF-8 name length before
retaining an owned name. The wire buffer and JSON string-decoding scratch remain bounded
by the admitted header byte limit. Metadata fields do not count as tensor entries; their
keys obey the name limit. Selection cardinality is checked against both open and load
policies before reserving selection storage, including for `load_all`. Every `load` seeks to and
reads exactly the selected ranges, in requested order, with one `LoadSession` for the whole
batch: duplicate or missing names, unregistered codecs, a missing required digest and any
exceeded aggregate limit are rejected before the first payload byte is read or Tensor allocated;
the result is returned only when every Tensor is complete and every digest holds. A reader reused
over an externally changing file stays memory safe: each load rechecks the extent measured at
open (`Integrity` when it differs) and every decode must consume exactly the declared range. A
change that keeps the length is undetectable without a digest. There is no memory map.

Every load intersects its context policy with the opening policy. Limits have these scopes:

| Limit | Binary scope |
|---|---|
| `encoded_bytes`, `metadata_bytes`, `entries` | Complete archive extent, encoded header bytes and all tensor rows, including unselected rows. |
| `name_bytes` | Decoded UTF-8 bytes of every tensor name and metadata key, including reserved metadata keys and unselected rows. Schema keys such as `__metadata__`, `shape` and `dtype` are excluded. |
| `depth` | Whole header container depth: empty root = 1, metadata object without tensors = 2, any tensor row = 3 (root, row object, shape/offset array), including scalars and empty arrays. |
| `rank` | All physical and manifest logical shapes at open; selected logical shapes under the intersected policy at load. |
| `tensor_bytes`, `selected_bytes` | Native address extent of each selected tensor and their sum per load. Unselected payloads are not charged. |
| `chunk_bytes` | Simultaneous wire and typed conversion staging, excluding tensors; intersected for each load. |

Name length and header depth are cached at open and checked before payload preflight even
for an empty selection. Metadata values are strings: JSON text inside application values,
the manifest or digest declarations does not add header depth or introduce header names.
Reserved manifest and digest strings still receive their separate grammar and consistency
checks at open. Metadata values and any JSON encoded inside them remain bounded by the
encoded header byte limit. All equality boundaries are inclusive.

| Failure | Kind |
|---|---|
| I/O error | `Io` |
| Header grammar, ranges, profile consistency, repeated names, selection errors, invalid Bool | `MalformedData` |
| Unknown profile/manifest version, codec version | `UnsupportedVersion` |
| Unrecognized dtype code at open, unsupported dtype selected for load, unknown codec or width; portable output of an unsupported type | `UnsupportedCodec` |
| Policy bound exceeded (header, entries, rank, names, depth, bytes) | `Limit` |
| Digest mismatch or missing, changed or truncated source | `Integrity` |
| Replacement refused before commit / failure after replacement | `FileCommit` / `Durability` |

## Writing and publication

`write_archive` plans the whole batch first (names, dtypes, codecs, sizes, ordering, header,
limits) so that any rejection happens before the writer receives a byte. A failure afterwards
(a failing writer, a late codec error) may leave a partial archive in a generic writer.
`save_archive`/`save_binary` reuse the shared atomic helper: an exclusive sibling temporary, a
completed buffered write, optional `Durability::Sync` of the file (and, on Unix only, of the parent
directory after the replacement; elsewhere the replacement is unconfirmed), then replacement. The
temporary's name keeps only the first 32 characters of the destination name, so any destination
name the platform accepts can be saved. A failure before the replacement keeps the old
destination and removes the temporary; `IoErrorKind::Durability` means the replacement happened
but its durability is unconfirmed. Replacement of one file is not a transaction across several
files or application state.

The borrowed tensors are the batch snapshot: in-place host writes copy storage that any other
handle, view or lease shares (`src/tensor/host_mut.rs`), so no entry changes while the batch is
borrowed; the write observes each tensor's completed host values. Device tensors must be moved to
the host explicitly first. Only logical values are saved, in row-major order, never native stride
or capacity bytes.

## Application checkpoints

An application owns a versioned manifest naming the expected tensors, dimensions and
hyperparameters, and stores it in the same archive under a nonreserved `ApplicationFields` key, so
one atomic file is the checkpoint boundary and `Archive::metadata()` returns it before any payload
is read. A named archive may hold model parameters, normalization state, optimizer moments,
counters and RNG state as typed tensors (integers are preserved exactly), replay buffers, simulator
state and metrics.

* **Inference-only export** holds parameters and normalization state. **Resume state** also holds
  optimizer state, counters and RNG, and is defined only at completed update/collection
  boundaries; mid-backward, partial gradient accumulation and in-flight asynchronous work are
  unsupported unless an application defines its own complete protocol. Record the boundary and the
  kind in the application manifest so the two are not confused.
* Tied parameters are re-established by model construction; value archives never infer aliasing.
* An application loads and validates the full requested set (`Archive::load` is all-or-nothing)
  before replacing anything, and copies into existing tensors with the existing checked
  `Tensor::copy_`. The loader never mutates a model.
* Sharding across files, background or distributed saving, mapping and automatic architecture
  reconstruction are not provided.

## Hand-annotated example

Portable archive of one `F32` tensor `tensor` = `[1.0]` (header 59 bytes plus 5 spaces):

```
40 00 00 00 00 00 00 00                    N = 64
7b 22 74 65 6e 73 6f 72 22 3a 7b 22 64 74  {"tensor":{"dt
79 70 65 22 3a 22 46 33 32 22 2c 22 73 68  ype":"F32","sh
61 70 65 22 3a 5b 31 5d 2c 22 64 61 74 61  ape":[1],"data
5f 6f 66 66 73 65 74 73 22 3a 5b 30 2c 34  _offsets":[0,4
5d 7d 7d 20 20 20 20 20                    ]}}     (5 padding spaces)
00 00 80 3f                                payload: 1.0f32
```

The default profile writes the same tensor with
`"__metadata__":{"train_station.manifest":"{\"version\":1,\"entries\":{}}","train_station.profile":"1"}`
before it (N = 168).

## Limits of this specification

Not provided: compression, quantization, sharding, memory mapping, sub-byte or 8-bit float
dtypes, authenticity. Generic readers see extended
entries as opaque `U8`. Large valid archives are supported through configurable finite `Limits`
and selective loading.
