# <img src="assets/icons/memory.png" height="44" align="absmiddle" alt=""> File formats

This is the specification of the two persistence formats of the `io` feature: the tensor JSON
document and the binary tensor archive, both at version 1. The API that reads and writes them is
`train_station::io` (see its rustdoc); this page defines the bytes.

## At a glance

| | JSON v1 | Binary v1 |
|---|---|---|
| Holds | One tensor, plus optional metadata | Any number of named tensors, plus string metadata |
| Container | One UTF-8 JSON object | safetensors framing: length, JSON header, raw payload |
| Use it for | Small tensors, inspection, diffs, interchange with any JSON tool | Checkpoints, large tensors, selective loading, Python `safetensors` |
| API | `Tensor::save_json` / `Tensor::load_json`; control: `save_json_with` / `load_json_with` | `Tensor::save` / `Tensor::load`, `io::save_named` / `io::load_named`; control: `Tensor::save_with` / `load_with`, `save_archive`, `Archive::open_file_with` / `load` |
| Permanent examples | [`tests/fixtures/v1/`](../crates/train-station/tests/fixtures/v1/) | [`tests/fixtures/binary/v1/`](../crates/train-station/tests/fixtures/binary/v1/) |

Rules shared by both formats:

- **Frozen.** A version-1 file written by any release loads in every later release. A format
  change takes a new version number; readers reject unknown versions instead of coercing them.
- **Values only.** A file holds logical values and shapes in row-major order, plus whether each
  tensor required gradients. It never holds storage layout, strides, aliasing, `.grad`, graph
  history, device identity or runtime-local identifiers. Loaded tensors are fresh CPU leaves in
  the load context (see [Gradient tracking](#gradient-tracking)).
- **No code from files.** Custom dtypes resolve only against the explicit `CodecRegistry` of the
  load context. A file never causes code to load.
- **Bounded.** Every read and write is checked against `Limits`. A read is checked against the
  `LoadContext` it is given (the defaults for the one-call loaders and `Archive::open`); writes
  are checked against their options. All limit boundaries are inclusive, and a limit error names
  the limit and both values, for example `selected_bytes limit 268435456 exceeded: 335544320`
  (`at least N` when a streamed count stops at its first excess). See
  [Default limits](#default-limits).
- **Little endian.** Wire bytes are the built-in codecs `le-<dtype>` version `1.0.0`; big-endian
  hosts convert through the codecs.

The JSON fixtures are hand-written; the binary fixtures come from an independent stdlib-only
Python writer ([`spec_oracle.py`](../crates/train-station/tests/binary_support/spec_oracle.py)).
Neither passes through this crate's writer.

### Default limits

Writes and reads share `Limits::default()`, so every file written with the defaults reads back
with the defaults. Data extents are unbounded either way; pass `Limits::unbounded()` to write a
header beyond the read defaults (a trusted reader then needs the same).

Reads use `Limits::default()`. It bounds what a file's header can make the reader build,
independent of the file's size, and leaves the data extents to the file itself:

| Limit | Read default | Why it is safe |
|---|---|---|
| `rank` | 64 | Axes per shape |
| `entries` | 65,536 | Tensor rows and declarations per archive |
| `name_bytes` | 4096 | Per decoded name |
| `metadata_bytes` | 16 MiB | Header or JSON metadata |
| `depth` | 64 | Container nesting |
| `chunk_bytes` | 64 KiB | Conversion staging per load |
| `tensor_bytes`, `selected_bytes`, `encoded_bytes` | unbounded | A payload is admitted only after the reader checks it against the bytes the source actually holds |

A binary archive's ranges must cover its measured payload exactly and each range must equal its
shape times its wire width before any tensor is allocated, so allocation is at most the file's
length times the largest native-to-wire width ratio (1 for every built-in dtype). JSON counts every
`data` element in its preflight pass and allocates only when the count matches the shape, so
allocation is at most the native width per element of text: no built-in element is wider than 16
bytes or shorter than 2 bytes of text, a bound of 8 times the document's length. JSON therefore
needs no separate default. Any well-formed file whose bytes are present loads with the defaults.

Set `tensor_bytes`, `selected_bytes` or `encoded_bytes` in a `LoadContext` to cap the memory one
load may use, for example for uploads from untrusted sources; raise the header bounds for
unusual trusted files, or use `Limits::unbounded()`.

### Gradient tracking

Saving records `requires_grad` and loading restores it, as `torch.save` / `torch.load` do:

| Saved tensor | File | Loaded tensor (default context) |
|---|---|---|
| Plain data | no flag | plain data |
| Requires-grad leaf | flag | new requires-grad leaf, no `.grad` |
| Recorded output (non-leaf) | flag | new requires-grad leaf, no history |
| `tensor.detach()` | no flag | plain data |

- Only real floating and complex dtypes (`f16`, `bf16`, `f32`, `f64`, `c64`, `c128` and custom
  dtypes declared floating or complex) can carry the flag. A flag on any other dtype is
  `MalformedData`, also when the context does not restore it.
- A file without the flag loads as plain data. The writer adds the flag only for tensors that
  require gradients, so the bytes of plain data are unchanged.
- `LoadContext::with_restore_requires_grad(false)` loads every tensor as plain data; the flag is
  still validated. Either way, `requires_grad(true)` or `requires_grad(false)` changes a loaded
  tensor afterwards.
- Restoring needs a runtime whose catalog supports gradients; on a gradient-free selective
  catalog the load fails with `Tensor` unless the context opts out.

As with `torch.save`, `.grad`, hooks and history are not saved, and a saved non-leaf loads as a
leaf; PyTorch also cannot set `requires_grad` on an integer tensor. Differences from PyTorch:

- `torch.save` pickles the flag for every tensor, true or false; these formats write it only when
  true.
- `state_dict()` detaches by default, so `torch.save(model.state_dict())` stores no flag. Saving
  the parameter tensors themselves (here, or `state_dict(keep_vars=True)` there) stores it.
- Python `safetensors` stores no flag. Binary v1 keeps it in `__metadata__`, which upstream
  readers accept as an ordinary string field and ignore.
- `torch.load` always restores the flag; here the load context can opt out.

## JSON v1

A document is one UTF-8 JSON text (RFC 8259; numbers follow the I-JSON profile, RFC 7493) holding
a single object. Generic JSON libraries can parse it; rebuilding a tensor requires this schema.
A third-party parse and reserialize cycle is not promised to preserve bits.

```json
{"format":"train-station.tensor","version":1,"dtype":"f32","shape":[3],"encoding":"values",
 "data":[1.5,"bits:80000000","bits:7fc12345"]}
```

### Root object

Exactly these members, in any order. Names compare after JSON string decoding, so an escaped
spelling of a name is that name, and a repeated decoded name is an error.

| Member | Required | Value |
|---|---|---|
| `format` | yes | the string `"train-station.tensor"` |
| `version` | yes | the integer `1`; any other integer is an unsupported version |
| `dtype` | yes | a built-in spelling string, or a custom descriptor object |
| `shape` | yes | array of nonnegative integers, each at most 2^53 - 1; `[]` is a scalar |
| `encoding` | yes | `"values"` for built-in dtypes, `"hex"` for custom codecs |
| `codec` | custom only | custom codec descriptor object |
| `data` | yes | flat array of exactly `product(shape)` element tokens, row-major |
| `requires_grad` | no | `true` or `false`; absent means `false` |
| `metadata` | no | metadata object |

- Any other root member is rejected; extensions belong in `metadata.application`.
- `requires_grad: true` is valid only for a dtype that can require gradients
  ([Gradient tracking](#gradient-tracking)); writers emit it only when true, after `encoding`
  (and `codec`). Any value other than a JSON boolean is rejected.
- `codec` beside a built-in dtype, a missing `codec` beside a custom dtype, or an `encoding` that
  does not match the dtype form is rejected.
- A document without `metadata` is the minimal document. Selecting metadata fields never removes
  a required member.

### Built-in dtypes and element tokens

Spellings: `bool`, `i8`, `i16`, `i32`, `i64`, `i128`, `u8`, `u16`, `u32`, `u64`, `u128`, `f32`,
`f64`, `f16`, `bf16`, `c64`, `c128`. They use `"encoding": "values"` and only the built-in codecs
`le-<name>` version `1.0.0`; a registry that binds another codec to a built-in dtype is rejected.

| Dtype | Element token |
|---|---|
| `bool` | `true` or `false`, never numbers |
| `i8` `i16` `i32` `u8` `u16` `u32` | JSON integer within range; no fraction or exponent |
| `i64` `i128` `u64` `u128` | decimal string `-?(0\|[1-9][0-9]*)` within range: `-` only for signed, no `+`, no leading zeros, no `-0`; never passes through a float |
| `f32` `f64` | a JSON number, or a bit string |
| `f16` `bf16` | a bit string only |
| `c64` `c128` | `[real, imaginary]`, each an `f32` or `f64` token |

**Bit string.** `bits:` then exactly `2 * width` lowercase hex digits: the big-endian value of the
IEEE bit pattern (`f32` 8 digits, `f64` 16, `f16` and `bf16` 4). Uppercase, a missing prefix or
any other length is malformed.

**Writer.** For `f32`/`f64` it emits the shortest decimal that round-trips at the declared width
for every finite value except negative zero, and a bit string for negative zero, infinities and
NaNs (payloads preserved). Every `f16`/`bf16` value is a bit string. Output never contains `NaN`,
`Infinity`, comments, trailing commas or locale text.

**Reader.** For `f32`/`f64` it accepts any JSON number or any bit string, finite values included.

- A decimal is rounded once, to nearest-even, directly at the declared width
  (`str::parse::<f32>` / `<f64>`), never through binary64 first.
- A decimal that rounds to infinity is an error (write a bit string). One that underflows rounds
  to zero or the nearest subnormal.
- An integer token is rounded to nearest-even at the width. Integer `-0` equals `0`, since JSON
  integers carry no sign of zero; write `-0.0` or a bit string for negative zero.

### Custom dtypes

```json
{"format":"train-station.tensor","version":1,
 "dtype":{"name":"my-dtype","version":"1"},
 "shape":[2],"encoding":"hex",
 "codec":{"name":"my-codec","version":"1","wire_width":5},
 "data":["0100000000","02efcdab89"]}
```

- `dtype.name` and `dtype.version` are the registered dtype identity; the name must not be a
  built-in spelling.
- `codec.name`, `codec.version` and `codec.wire_width` are the registered codec identity and its
  positive wire width in bytes.
- Each element is one string of exactly `2 * wire_width` lowercase hex digits: the codec's wire
  bytes in order.
- A name, version or width that matches no explicit registration in the load context is
  `UnsupportedCodec` or `UnsupportedVersion`.

### Metadata

```json
"metadata":{"name":"weights","tags":["a","b"],
            "source":{"device":"cuda:0","tracking":true},
            "application":{"epoch":3,"id":"9007199254740993"}}
```

| Member | Value |
|---|---|
| `name` | string |
| `tags` | array of strings |
| `source.device` | string; a descriptive hint that never restores a device |
| `source.tracking` | boolean; a descriptive hint that is never restored (the root `requires_grad` is) |
| `application` | any ordinary JSON value |

- Every member is optional and validated on its own. Unknown members and duplicate decoded names,
  at any depth including inside `application`, are errors.
- Writers sort `application` object keys. Store precision-critical counters as strings.
- Absent `metadata` loads as empty metadata; tensor-only loaders validate and discard it. An empty
  member object is accepted on read. The writer omits `metadata` when no selected field is
  present.

### Limits

| Limit | JSON scope |
|---|---|
| `encoded_bytes` | The document extent `[position, end)` from the reader's start position. Bytes after the root object other than whitespace are an error. Bounds the preflight and the decode pass each, not their sum |
| `metadata_bytes` | The `metadata` member: decoded UTF-8 bytes of every key and string, plus 8 for each number lexeme (plus its length), boolean, null, array and object |
| `depth` | Open containers: root object 1, `shape`/`data`/`metadata` 2, a complex pair or `tags`/`source` 3. The lexer always rejects an opening delimiter when 127 containers are open; a tighter configured `depth` returns `Limit` |
| `name_bytes` | Decoded dtype, codec, name, tag and device strings |
| `rank`, `tensor_bytes`, `selected_bytes` | The declared tensor |
| `entries` | One per document |
| `chunk_bytes` | Wire plus typed conversion staging |

The lexer checks consumed bytes and decoded token bounds before it grows token storage. A single
token outside the metadata can still be as large as `encoded_bytes`, by default the document: the
chunk bound alone does not bound parser memory.

### Reading

1. **Preflight.** Parse the whole extent without allocating tensor storage: validate format,
   version, descriptor, shape, metadata and limits, and count `data`. `dtype`, `codec` and
   `shape` may follow `data`.
2. **Resolve** the descriptor against the load context's explicit registry, and reject
   `requires_grad: true` on a dtype that cannot require gradients.
3. **Decode.** Re-read the same extent from the start position into bounded typed chunks of an
   unpublished builder, rechecking limits. Every member must equal the preflight, or the read
   fails with `Integrity`.
4. **Publish** the tensor only after the whole document, trailing content included, is valid,
   as a requires-grad leaf when `requires_grad` is true and the context restores it.

| Failure | Kind |
|---|---|
| Grammar, types, counts, ranges, tokens, duplicates, unknown members, `requires_grad` on a dtype that cannot require gradients | `MalformedData` |
| Unknown `version`, codec version | `UnsupportedVersion` |
| Unregistered custom dtype or codec | `UnsupportedCodec` |
| Limit exceeded | `Limit` |
| Document changed between passes | `Integrity` |
| Reader or tensor failure, including restoring `requires_grad` on a gradient-free catalog | `Io`, `Tensor` |

Version 1 never changes. A later version may add members, tokens, encodings or built-in dtype
spellings only under its own number. Every document accepted today, the fixtures included, stays
loadable.

## Binary v1

The container is **safetensors framing**, not a new format: the
[safetensors format](https://github.com/huggingface/safetensors#format) as implemented in
`safetensors/src/tensor.rs` at release **0.8.0** (dtype codes, 100,000,000-byte header maximum,
exact contiguous coverage, sorted-offset validation, space padding). There is no pickle, object
deserialization, path extraction or executable payload.

### Layout

| Offset | Bytes | Content |
|---|---|---|
| 0 | 8 | `N`, the header length, `u64` little endian |
| 8 | `N` | the header: one JSON object, UTF-8 |
| 8 + `N` | rest | every tensor's canonical little-endian bytes, back to back |

Header members:

| Member | Value |
|---|---|
| `__metadata__` | optional object whose values are all strings |
| any other name | tensor `{"dtype": CODE, "shape": [dims], "data_offsets": [begin, end]}` |

- Offsets are relative to the first payload byte, and `end - begin` equals
  `product(shape) * width`. `[]` is a scalar; a zero dimension gives an empty range.
- Sorted by offset, ranges start at 0 and cover the payload exactly: no gap, overlap, reversed
  range or trailing byte. Zero-length ranges may share an offset.
- The first header byte is `{`. Only ASCII spaces may follow the closing brace. Writers pad the
  header with spaces to a multiple of eight bytes, so the payload starts 8-aligned. There is no
  padding between tensor payloads.
- Errors: duplicate names, a repeated `__metadata__`, repeated members inside an object, unknown
  tensor members, non-string metadata values, unrecognized dtype codes. Names compare after JSON
  string decoding.
- `N` is bounded by `metadata_bytes` and, whatever the policy, by the 100,000,000-byte format
  maximum. Header size, entry count, rank, name length, overflowing products and every range are
  checked before any payload byte is read or any tensor allocated.
- This reader is stricter than upstream in two ways: it rejects unknown tensor members, and only
  spaces (not other JSON whitespace) may follow the closing brace.

### Dtypes

| Logical dtype | Code | Bytes | Wire bytes |
|---|---|---:|---|
| `bool` | `BOOL` | 1 | `0x00` or `0x01` only; any other byte is malformed |
| `u8` `i8` | `U8` `I8` | 1 | two's complement |
| `i16` `u16` | `I16` `U16` | 2 | little endian |
| `i32` `u32` | `I32` `U32` | 4 | little endian |
| `i64` `u64` | `I64` `U64` | 8 | little endian |
| `f16` `bf16` | `F16` `BF16` | 2 | bit pattern, little endian, payload bits preserved |
| `f32` `f64` | `F32` `F64` | 4, 8 | IEEE bit pattern, little endian; NaN payloads and signed zero preserved |
| `c64` | `C64` | 8 | `f32` real then `f32` imaginary |
| `i128` `u128` `c128` | none | 16 | little endian; `c128` is `f64` real then `f64` imaginary |
| custom | none | codec width | the registered codec's canonical bytes |

**Recognized but unsupported codes:** `F4`, `F6_E2M3`, `F6_E3M2`, `F8_E4M3`, `F8_E5M2`,
`F8_E8M0`, `F8_E4M3FNUZ`, `F8_E5M2FNUZ`
([safetensors 0.8.0](https://github.com/huggingface/safetensors/blob/v0.8.0/safetensors/src/tensor.rs)).

- Opening keeps them as `Encoding::UnsupportedSafetensors`: `EntryMetadata::dtype_name()` holds
  the code, `dtype_version()` is empty, and shape and byte range are kept. Ranges must still agree
  with shape and bit width; packed sub-byte entries must end on a byte boundary.
- Inspection reads no payload. Selecting such an entry, `load_all` included, fails with
  `UnsupportedCodec` naming the entry and code before any payload read or allocation. Supported
  entries in the same archive load normally.
- Unrecognized codes fail at open with `UnsupportedCodec`.
- `C64` needs a safetensors release that defines it (0.8.0 does).

`IoError` is `Send + Sync` and keeps a source with the same bounds. `IoErrorKind`,
`SafetensorsDtype`, `Encoding` and `ArchiveProfile` are non-exhaustive: matches need a fallback.

### Profiles

| Profile | Select with | Holds |
|---|---|---|
| Train Station v1 (default) | default `ArchiveOptions` | Native codes where they exist; every other type as an opaque `U8` entry described by a manifest |
| Portable | `ArchiveOptions::with_profile(ArchiveProfile::Portable)` | Native codes only, no profile marker or manifest |

**Portable.** `i128`, `u128`, `c128` and custom dtypes fail with `UnsupportedCodec` before the
first byte reaches the destination; no dtype code is invented. Portable archives exchange equal
dtype, shape and canonical bytes in both directions with Python `safetensors` 0.8.0. The
profile-independent `train_station.sha256` and `train_station.requires_grad` fields may still
appear; upstream readers accept them as ordinary string metadata.

**Train Station v1.** An extended entry is a physical `U8` tensor of shape `[wire_bytes]` holding
the codec bytes. **A generic safetensors reader sees it as opaque bytes**; only a reader of this
profile rebuilds the logical type. `__metadata__` always holds, even with no extended entry:

| Key | Value |
|---|---|
| `train_station.profile` | the string `"1"` |
| `train_station.manifest` | a JSON object string (below) |

```json
{"version":1,"entries":{
  "<entry name>":{
    "dtype":{"name":"i128","version":"1.0.0"},
    "shape":[2,3],
    "codec":{"name":"le-i128","version":"1.0.0","wire_width":16}}}}
```

- The manifest has exactly `version` (the integer 1) and `entries`. Each entry has exactly
  `dtype` (`name`, `version`), `shape` and `codec` (`name`, `version`, positive `wire_width` in
  bytes per element). Unknown or repeated members and repeated names are errors; whitespace is
  free.
- Each manifest entry names a physical `U8` tensor of shape `[product(shape) * wire_width]` whose
  range has that length. A manifest entry with no physical tensor, or whose logical dtype has a
  native code, is an error.
- Writers emit the manifest compact, entries in ascending byte order of name.
- Custom dtypes resolve against the explicit registry; unknown names, versions or widths are
  errors.

| Condition | Result |
|---|---|
| Profile other than `"1"`, manifest `version` other than 1 | `UnsupportedVersion` |
| Marker without manifest, manifest without marker, any other `train_station.` key | `MalformedData` |
| Neither marker nor manifest | Ordinary safetensors |

Stripped profile metadata is not detectable: plain `U8` looks the same. Applications that expect
Train Station data set `LoadContext::with_required_profile(ProfileRequirement::TrainStationV1)`.

**Application fields.** `ApplicationFields` are bounded string pairs written to `__metadata__` in
ascending key order. The `train_station.` prefix is reserved and rejected on insertion.

### Deterministic ordering

- Header: `__metadata__` first (keys ascending by byte order), then tensors in payload order.
- Payload: descending element width (8, 4, 2, 1 bytes), then ascending name by byte order;
  extended entries have width 1. Each entry starts at a multiple of its width from the 8-aligned
  payload start. File offsets never prove native pointer alignment of a loaded tensor.
- Input order does not change the bytes. The header is compact JSON with no insignificant
  whitespace.

### Gradient flags

`train_station.requires_grad` is an optional JSON array string listing the entries saved while
they required gradients ([Gradient tracking](#gradient-tracking)). It is independent of the
profile and, because safetensors rejects unknown members inside a tensor row, lives in
`__metadata__`.

```json
"__metadata__":{"train_station.requires_grad":"[\"bias\",\"weight\"]"}
```

- Writers emit it only when at least one entry requires gradients, names in ascending byte order,
  compact. Readers accept any order, whitespace and an empty array.
- Each element is a string naming an entry; names obey the `name_bytes` limit and their count the
  `entries` limit. A repeated name, a name with no tensor, a non-array value, a non-string
  element or invalid JSON is `MalformedData`.
- A listed built-in entry whose dtype cannot require gradients (`bool`, any integer) is
  `MalformedData` at open. A listed custom-dtype entry is checked against its registered dtype
  when it is selected, before any payload byte is read. The recognized but unsupported 8-bit and
  sub-byte float codes may be listed.
- `EntryMetadata::requires_grad()` reports the flag from the header alone. A load restores it
  on each selected entry unless the context opts out.
- Permanent examples, written by the independent Python writer, are in
  [`tests/fixtures/binary/v1-requires-grad/`](../crates/train-station/tests/fixtures/binary/v1-requires-grad/).

### Integrity digests

`train_station.sha256` is an optional JSON object string mapping entry names to the SHA-256 of
each entry's exact wire range, as 64 lowercase hex digits. Uppercase, another length, non-hex
bytes, or a digest for a name with no tensor is an error. It is independent of the profile; an
empty range digests as the empty string.

| | Behaviour |
|---|---|
| Writing | Off by default |
| Reading | Verifies the digest of every **selected** entry while decoding it (no second read); mismatch is `Integrity` |
| `require_digests(true)` | Also rejects a selected entry that declares no digest |
| Unselected entries | Structurally validated at open; digest not read or claimed verified. `load_all` verifies everything |
| Generic `Write` | Two traversals (hash, then write); no whole tensor buffered |
| Seekable file or `to_binary` | One traversal through a hashing tee, then the reserved 64-character fields are overwritten before publication |

A digest detects payload bytes that differ from the declaration. It does not authenticate the
archive: anyone who can rewrite the file can rewrite the digests. Without a digest, a
same-length payload corruption can go undetected. Digests do not make several entries a
consistent snapshot.

Digests use the crate's `Sha256` ([FIPS 180-4](https://doi.org/10.6028/NIST.FIPS.180-4)):
streaming `new`/`update`/`finalize` or one-shot `Sha256::digest`. Portable arithmetic is the
default; `Sha256::try_new_sha_ni` selects SHA-NI only when `sha` and `sse4.1` are detected on
x86-64 (otherwise `None`), and `Sha256::new_portable` forces the portable body.

### Reading

- `Archive::open` / `open_file` read only the length prefix and the bounded header, with the
  default limits; `open_with` / `open_file_with` check it against a `LoadContext`. Entry count,
  rank and decoded name length are checked before each is retained; header decoding scratch stays
  within the admitted header bytes. Metadata fields are not entries; their keys obey the name limit.
- Selection size is checked against the load context's policy before selection storage is
  reserved, `load_all` included.
- Each `load` reads exactly the selected ranges, in requested order, in one `LoadSession`.
  Duplicate or missing names, unregistered codecs, a missing required digest and any exceeded
  aggregate limit are rejected before the first payload byte is read, as is a `requires_grad`
  flag on a selected custom entry whose dtype cannot require gradients. The result is returned
  only when every tensor is complete, every digest holds and every restored flag is applied (all
  or nothing).
- A file that changes underneath stays memory safe: each load rechecks the extent measured at
  open (`Integrity` when it differs), and every decode must consume exactly its declared range.
  A same-length change is undetectable without a digest. There is no memory map.

| Limit | Binary scope |
|---|---|
| `encoded_bytes`, `metadata_bytes`, `entries` | Whole archive extent, encoded header bytes, all tensor rows including unselected ones |
| `name_bytes` | Decoded UTF-8 of every tensor name and metadata key, reserved and unselected included; schema keys excluded |
| `depth` | Header container depth: empty root 1, metadata without tensors 2, any tensor row 3 |
| `rank` | All physical and manifest shapes at open; selected logical shapes at load |
| `tensor_bytes`, `selected_bytes` | Each selected tensor's native extent, and their sum per load |
| `chunk_bytes` | Simultaneous wire and typed staging, tensors excluded; checked per load |

Opening checks the header against the opening context's limits; each load checks the cached
header facts, the profile requirement and the selection against its own context, never a
combination of the two. Open and load with the same context. Name length and depth are cached at
open and checked even for an empty selection. JSON text inside metadata strings adds no
header depth or names, though reserved manifest, digest and `requires_grad` strings get their own
checks at open.

| Failure | Kind |
|---|---|
| I/O error | `Io` |
| Header grammar, ranges, profile consistency, repeated names, selection errors, invalid `bool` byte, invalid `requires_grad` declaration | `MalformedData` |
| Unknown profile, manifest or codec version | `UnsupportedVersion` |
| Unrecognized code at open, unsupported dtype selected, unknown codec or width, unsupported type in Portable output | `UnsupportedCodec` |
| Policy bound exceeded | `Limit` |
| Digest mismatch or missing, changed or truncated source | `Integrity` |
| Tensor construction, restoring `requires_grad` on a gradient-free catalog | `Tensor` |
| Replacement refused before commit / unconfirmed after replacement | `FileCommit` / `Durability` |

### Writing

- `write_archive` plans the whole batch (names, dtypes, codecs, sizes, order, header, limits)
  before the writer receives a byte. A later failure (writer error, late codec error) can leave a
  partial archive in a generic writer.
- `save_archive`, `save_named`, `Tensor::save` and `Tensor::save_with` write an exclusive
  sibling temporary, optionally sync it with `Durability::Sync` (and, on Unix only, the parent
  directory after replacement; elsewhere the replacement is unconfirmed), then replace the
  destination. The temporary's name keeps only the
  first 32 characters of the destination name, so any name the platform accepts can be saved.
  A failure before replacement keeps the old file and removes the temporary.
  `Durability` means the replacement happened but was not confirmed durable. One replacement is
  not a transaction across files.
- The borrowed tensors are the snapshot: in-place writes elsewhere copy shared storage, so no
  entry changes during the write. Device tensors must be moved to the host first. Only logical
  row-major values are saved, never strides or capacity bytes.

### Checkpoints

An application owns a versioned manifest naming its tensors, dimensions and hyperparameters and
stores it under an `ApplicationFields` key, so one atomic file is the checkpoint and
`Archive::metadata()` returns it before any payload is read.

- **Inference export** holds parameters and normalization state. **Resume state** adds optimizer
  moments, counters and RNG state, and is defined only at completed update boundaries. Record
  which one a file is.
- Model construction re-establishes tied parameters; archives never infer aliasing.
- Load and validate the full set first (`Archive::load` is all or nothing), then copy into
  existing tensors with `Tensor::copy_` or replace them. The loader never mutates a model.
- Parameters saved as requires-grad leaves come back as new requires-grad leaves, ready for an
  optimizer; buffers and optimizer state saved as plain data come back plain.
- Not provided: sharding across files, background or distributed saving, memory mapping,
  automatic architecture reconstruction.

### Annotated example

Portable archive with one `F32` tensor `tensor` = `[1.0]` (59-byte header plus 5 spaces):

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
before it (N = 168). If the tensor requires gradients, either profile adds
`"train_station.requires_grad":"[\"tensor\"]"` to `__metadata__`.

### Upstream compatibility check

The `binary_oracle` test exchanges archives with Python `safetensors==0.8.0` in both directions,
covering all 14 native dtypes (vectors, scalars and zero-extent entries) and comparing exact
bytes, dtype and shape. Upstream also reads a Portable archive that carries
`train_station.requires_grad`. It uses the package's raw-byte `deserialize` and
`serialize_file`/`TensorSpec` API, so NumPy and PyTorch are not needed.

```sh
TS_REQUIRE_SAFETENSORS_ORACLE=1 \
  cargo test --profile examples -p train-station --features io --test binary_oracle \
  -- --nocapture --test-threads=1
```

`TS_SAFETENSORS_PYTHON` selects the interpreter (default `python3`, run with `-I`). With
`TS_REQUIRE_SAFETENSORS_ORACLE=1` a missing interpreter, missing package, other version or oracle
error fails the test; without it, a missing interpreter or package is reported as a skip. Verified
on Linux x86-64 (WSL2); other platforms are unverified.

### Not provided

Compression, quantization, sharding, memory mapping, sub-byte or 8-bit float dtypes, and
authenticity. Large archives load with the default limits, and selective loading reads only the
requested entries.
