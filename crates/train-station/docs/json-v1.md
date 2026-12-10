# Train Station tensor JSON, version 1

Status: frozen for version 1. A version-1 document written by any release must remain loadable
by every later reader; `tests/fixtures/v1/` holds hand-written permanent examples that do not
pass through this crate's writer.

A document is one UTF-8 JSON text (RFC 8259, I-JSON profile RFC 7493 for numbers) containing a
single object. It carries the logical values and shape of one Tensor, never storage layout,
aliasing, gradients, graph history, device identity or runtime-local numeric identifiers.
Generic JSON libraries can parse it; reconstructing a Tensor requires this schema. Third-party
parse/reserialize cycles are not promised bit-preserving.

## Root object

Exactly these members, in any order. Every name is compared after JSON string decoding, so
`"format"` is `"format"` and a repeat of the same decoded name is an error.

| Member | Required | Value |
|---|---|---|
| `format` | yes | the string `"train-station.tensor"` |
| `version` | yes | the integer `1` (any other integer: unsupported version) |
| `dtype` | yes | a built-in spelling string, or a custom descriptor object |
| `shape` | yes | array of nonnegative integers, each at most 2^53 - 1; `[]` is a scalar |
| `encoding` | yes | `"values"` (built-in dtypes) or `"hex"` (custom codecs) |
| `codec` | custom only | custom codec descriptor object |
| `data` | yes | flat array with exactly `product(shape)` element tokens, row-major logical order |
| `metadata` | no | metadata object |

Any other root member is rejected. Extensions belong in `metadata.application`. A document
that omits metadata is the minimal document; selecting metadata fields never removes a required
member. A `codec` member beside a built-in dtype, a missing `codec` beside a custom dtype, or
an `encoding` that does not match the dtype form is rejected.

## Dtypes and tokens

Built-in spellings are the registered dtype names, lowercase: `bool`, `i8`, `i16`, `i32`,
`i64`, `i128`, `u8`, `u16`, `u32`, `u64`, `u128`, `f32`, `f64`, `f16`, `bf16`, `c64`, `c128`.
They use `"encoding": "values"` and only the built-in little-endian wire codecs `le-<name>`
version `1.0.0`; a registry that binds another codec to a built-in dtype is rejected.

| Dtype | Element token |
|---|---|
| `bool` | `true` or `false` (never numbers) |
| `i8` `i16` `i32` `u8` `u16` `u32` | JSON integer within the dtype range; no fraction or exponent |
| `i64` `i128` `u64` `u128` | decimal string `-?(0\|[1-9][0-9]*)` (`-` only for signed; no `+`, no leading zeros, no `-0`) within range; never transits through a float |
| `f32` `f64` | a JSON number, or the bit string below |
| `f16` `bf16` | only the bit string below |
| `c64` `c128` | `[real, imaginary]`, each component an `f32`/`f64` token |

Bit string: `bits:` followed by exactly `2 * width` lowercase hexadecimal digits written as the
big-endian value of the IEEE bit pattern (`f32` 8 digits, `f64` 16, `f16` and `bf16` 4). Uppercase,
a missing prefix or any other length is malformed.

The writer emits, for `f32`/`f64`, the shortest decimal that round-trips at the declared width
for every finite value except negative zero, and a bit string for negative zero, infinities and
NaNs (payloads preserved); every `f16`/`bf16` value is a bit string. Emitted numbers contain no
`NaN`, `Infinity`, comments, trailing commas or locale text. The reader accepts for `f32`/`f64`
any JSON number or any bit string (finite values included). A decimal lexeme is rounded once,
to nearest-even, directly at the declared width (`str::parse::<f32>` / `<f64>`); it is never
rounded through binary64 first. A decimal that rounds to infinity is an error (use `bits:`);
one that underflows rounds to zero or the nearest subnormal. An integer token `-0` equals `0`
(JSON integer lexemes carry no sign of zero); write `-0.0` or a bit string for negative zero.
Integer tokens for `f32`/`f64` are rounded to nearest-even at that width.

## Custom dtypes

```json
{"format":"train-station.tensor","version":1,
 "dtype":{"name":"my-dtype","version":"1"},
 "shape":[2],"encoding":"hex",
 "codec":{"name":"my-codec","version":"1","wire_width":5},
 "data":["0100000000","02efcdab89"]}
```

`dtype.name`/`dtype.version` are the registered dtype identity; `codec.name`/`codec.version`/
`codec.wire_width` are the registered explicit codec identity and its positive wire width in
bytes. The dtype name must not equal a built-in spelling. Each element is one string of exactly
`2 * wire_width` lowercase hexadecimal digits, the codec's wire bytes in order. The file never
causes code to load: a name, version or width that does not match an explicit registration in
the load context is an unsupported-codec or unsupported-version error.

## Metadata

```json
"metadata":{"name":"weights","tags":["a","b"],
            "source":{"device":"cuda:0","tracking":true},
            "application":{"epoch":3,"id":"9007199254740993"}}
```

All members optional and individually validated: `name` string; `tags` array of strings;
`source.device` string and `source.tracking` boolean (descriptive hints; they never restore a
device, gradient graph or tracking); `application` any ordinary JSON value. Unknown members
inside `metadata` and duplicate decoded names (at any depth in `application` too) are errors.
Precision-critical application counters should be strings. Writers serialize application
objects with keys sorted. An absent `metadata` loads as empty metadata; tensor-only loaders
validate and discard it. A member whose object is empty is allowed on read; the writer omits
`metadata` when no selected field is present.

## Bounds

All limits are the checked `Limits`; reader and context limits intersect.

- `encoded_bytes`: the document extent, from the reader's start position to its end (the
  convention for nonzero starts: a document occupies `[position, end)`; bytes after the root
  object other than whitespace are an error). It bounds the preflight and the decode pass each,
  not their sum. The in-crate lexer checks consumed bytes and decoded token bounds before
  extending token storage. Tokens can still be as large as `encoded_bytes`; the conversion
  chunk bound alone does not bound parser memory.
- `rank`, `name_bytes` (decoded dtype, codec, name, tag and device strings), `tensor_bytes`,
  `selected_bytes`, `entries` (one per document), `chunk_bytes` (wire plus typed staging).
- `metadata_bytes` bounds the `metadata` member: decoded UTF-8 bytes of every key and string,
  plus 8 for each number lexeme (plus its length), boolean, null, array and object.
- `depth` counts open containers: the root object is 1, `shape`/`data`/`metadata` are 2, a
  complex pair or a `tags`/`source` member is 3. The lexer rejects an opening delimiter
  when 127 containers are already open, preserving the version-1 malformed-depth boundary.
  A tighter configured `depth` returns `Limit`.

Version 1 excludes a literal object member named `$serde_json::private::Number` where a
number or application value is expected. This exclusion comes from the original parser
representation and remains part of the frozen format; it is not a supported number spelling.
The current dependency-free lexer retains decimal lexemes directly for parsing at the declared
width and does not use that private representation.

## Reading algorithm and error policy

Pass one parses the entire extent without allocating tensor storage: it validates format,
version, descriptor, shape, metadata, limits and counts the `data` array; the dtype, codec and
shape members may follow `data`. The descriptor is then resolved against the load context's
explicit registry. Pass two re-reads the same extent from the start position and decodes tokens
into bounded typed chunks of an unpublished builder, revalidating limits and requiring every
member to equal the preflight; a difference reports `Integrity`. The tensor is published only
after the whole document, including trailing content, is valid. Error kinds: `MalformedData`
(grammar, types, counts, ranges, tokens, duplicates, unknown members), `UnsupportedVersion`,
`UnsupportedCodec`, `Limit`, `Integrity`, `Io`/`Tensor` sources.

## Evolution

Version 1 never changes. A future format change uses a new `version` number (readers reject
unknown versions rather than coerce them); it may add members, tokens or encodings only under
that version. New v1 readers must keep loading every document accepted today, including the
fixtures. Adding built-in dtypes means new spellings under a new version.
