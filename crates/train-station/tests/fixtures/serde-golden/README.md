# Serde-era compatibility corpus

The codecs and tests now live in the core under the optional `io` feature.
The frozen `support-ledger.019af6ee.json` retains its original paths and digest.

The corpus is frozen evidence and is not regenerated. The current tree has no writer for it:
`golden::golden_json_and_digests_match` (integration target `json`, `io` feature) only compares
against these bytes, and a mismatch is a regression to fix, never a reason to update them.

The Z1–Z4 sections below are historical evidence. Z5's current consumer and verification
handoff is at the end; do not run the archived serde writer commands on the current tree.

Z1 freezes bytes and failures before Z2–Z5 replace serde_json and sha2. Production code and
dependency declarations are unchanged. The ignored writer captured this corpus with the
pinned serde-era dependencies during integration verification. Its reviewed diff corrected
three source-derived offsets: `metadata-09` to 131, `metadata-10` to 123 and
`binary-unterminated` to 61. All serialization bytes and digests matched the initial proposal.

## Inputs and provenance

- `values/`: compact and pretty serde_json document serialization of every one of the 24
  permanent `../v1/*.json` inputs. Object keys are sorted, including the root.
- `tensors/`: the same inputs loaded with `TensorIo::read_json_with_metadata`, then written
  with both `JsonFormat` variants and `MetadataFields::ALL`. These preserve the public
  writer's header order, canonical payload tokens and selected metadata. In particular the
  F32 fixture's halfway-adjacent decimals become `16777216.0` and `16777218.0`.
- `generated.input.json`: a deterministic generated corpus of 32 nested records plus empty
  containers, null/bools, all U+0000–U+001F controls, every short escape, quote, backslash,
  literal/escaped slash, UTF-8, U+2028/U+2029 and an escaped surrogate pair. Its numeric table
  spans both sides of the i64/u64 boundaries, long mantissas, very large integers, exponent
  signs/case/leading zeros, underflow, `-0`, `-0.0` and `1E400`. The four `generated.*.json`
  outputs cover document serialization and the public metadata reader/writer in both formats.
- `errors.json`: 752 cases with their exact input (text or hex), registry selection, policy
  overrides, `IoErrorKind` spelling and reported offset. These include the JSON schema token,
  member, count and shape tables; every truncation of the C64, I64 and metadata permanent
  inputs; metadata type and duplicate cases; binary grammar/range controls; late invalid
  custom-codec/Bool payloads; escaped-equivalent names, surrogates, invalid UTF-8, leading
  zeros, bare minus, trailing commas, a depth bomb and 10,000-digit numbers under both
  metadata and encoded-byte limits. Limits not overridden use `LimitsSpec::default()`.
- `support-ledger.019af6ee.json`: exact bytes from
  `git show 019af6ee:docs/support-ledger/support-ledger.json`, not the later board's changing
  ledger. `sha256.txt` records its whole-file digest and those of all six committed binary
  archives in `../binary/v1/`, including their headers and padding.

Existing work credited: the JSON fixtures and their independent load/token controls landed
in `79bc9ba52`; binary fixtures, digest and archive controls landed in `268a72a21`.
`tests/json.rs::{permanent_fixtures_load_independently_of_the_writer,
every_builtin_emits_the_specified_tokens_and_reloads_bit_exactly}` and
`tests/binary_profile.rs::digest_declarations_are_structurally_validated_for_every_entry`
already exercise those contracts. Test organization was last changed by `97596786`.
The final-verification ledger is credited to `019af6ee`. The permanent input bytes are
unchanged between that revision and the Z1 base `457deb6b`; no pre-existing golden comparison
was found. V1 (`f81f9e8c`) and V2 (`457deb6b`) already enforce the binary header/load limits;
this row adds evidence without reimplementing those fixes.

## Location and number conventions

`IoError` exposes a kind and Display text, not a byte-offset accessor.
`json/read.rs::failure` preserves serde's `at line L column C` for ordinary grammar/data
errors; a `State::typed` fault or a later resolution/codec failure can omit location.
`offset` is null when no location is reported. Otherwise it is a byte count from the start
through the reported column (sum of preceding UTF-8 line lengths plus serde's one-based byte
column); zero denotes the start of an empty input, and EOF can equal the input length.
Binary header locations add the eight-byte length prefix. This records the observable
location, not a buffered reader's read-ahead position. A multiline UTF-8 duplicate case pins
the conversion. Error messages are not golden except for extracting that existing suffix.

Source takes precedence over a literal reading of the card's “lexemes”: the pinned
`serde_json` arbitrary-precision reader normalizes integer `-0` to `0` and exponents such as
`1E400` to `1e+400`. The corpus retains both the original input and canonical output; Z4 must
match the output, rather than silently promising original-lexeme preservation.

## Verification handoff

All three added tests are in `tests/golden/mod.rs`, package `train-station` with `io` enabled, integration
target `json`:

- `golden::write_serde_golden` (ignored, one-time writer).
- `golden::golden_json_and_digests_match` (ordinary comparison).
- `golden::golden_comparison_rejects_one_flipped_byte` (flips a committed golden byte in
  memory and requires the same comparison assertion to panic).

Run from the repository root, using the default `target/`. First certify the source-derived
expectations, review the writer's diff, and retain the writer's results in the Z1 commit:

```sh
cargo test \
  -p train-station --features io --test json golden::write_serde_golden -- --ignored --exact
git diff -- crates/train-station/tests/fixtures/serde-golden
cargo test \
  -p train-station --features io --test json --test json_codec --test json_io --test json_schema \
  --test json_metadata --test binary_profile golden -- --nocapture
```

Expected selected counts are one executed writer, then two executed ordinary golden tests
(the writer remains ignored). Also run the card's six targets without a filter to retain
their existing controls, and lint the affected integration target:

```sh
cargo test \
  -p train-station --features io --test json --test json_codec --test json_io --test json_schema \
  --test json_metadata --test binary_profile
cargo clippy \
  -p train-station --features io --test json -- -D warnings
```

Integration verification on base `7ba66dc1` passed the writer (one test), positive comparison
and injected-byte rejection (two tests), all six named targets (27 tests, one ignored writer),
strict Clippy and scoped rustfmt. Logs and source/artifact manifests are retained in the maintainers' Z1 integration record.
Matching V4b ledger evidence was reused after checking production inputs, runtime/controller
identity, host configuration and both generated files. There are no required edits outside
`crates/train-station/`.
The coordinator owns the board state and execution record. Z2 migrates this test's sha2
calls to the public `train_station::io::Sha256` API; Z4/Z5 must migrate the serde calls while
keeping these bytes. The `sha256` integration target also checks all seven recorded digests
with both forced portable and runtime-guarded SHA-NI compression when available.

## Z4 native codec author handoff

The native pull lexer and formatter replace the production serde reader/writer, including
the nested binary header decoder and embedded manifest/digest JSON. `JsonValue::read` and
`JsonValue::write` expose the same document codec for Z5 consumers. Tensor payloads are
streamed in both passes, retaining one token and bounded conversion chunks; the owned
application subtree is charged to its metadata budget. The writer preserves the frozen
field order, sorted application members, short/control escapes and two-space indentation.
Finite float formatting accounts for notation thresholds and decimal midpoint ties.

Current-source credit: Z3 (`31346485`) already supplied `src/json/value.rs` and its
`src/json/value_tests.rs` grammar, conversion and ordering tests. Z1 (`444c12c5`) supplied
this golden corpus and its three original tests. Z2 (`9ec9a2c0`) already routed the digest
checks through `Sha256`. These are current-branch commits; earlier board execution records
also identify coordinator preview commits.

New tests, all in package `train-station` with `io` enabled:

| Target | Test |
|---|---|
| `json` | `golden::owned_document_reader_and_writer_match_every_serde_value_golden` |
| `json` | `golden::owned_model_variants_and_number_boundaries_round_trip_through_both_formats` |
| `json` | `golden::owned_document_reader_rejects_duplicates_invalid_unicode_and_non_json_grammar` |
| `json` | `finite_float_spelling_matches_the_frozen_serializer_at_notation_boundaries` |
| `json_schema` | `limits::counting_reader_accepts_exact_limits_and_rejects_one_past_before_tensor_allocation` |
| `json_schema` | `limits::counting_reader_stops_oversized_metadata_tokens_without_reading_their_tail` |
| `json_schema` | `limits::counting_reader_bounds_escaped_names_by_decoded_utf8_bytes` |

The nine-limit test checks one exact policy and each policy lowered by one. Its reader
observes live tensor bytes at every byte read. The oversized-token test bounds bytes read
before rejection; escaped-name coverage counts decoded UTF-8 bytes. The float test compares
raw payload spelling against the still-pinned serializer for notation boundaries,
subnormal/range boundaries, positive/negative midpoint ties, and deterministic bit patterns.
The existing four private binary header limit tests keep their names and now use the lexer.

Run the card's commands on the combined verification tree, with the resource wrapper:

```sh
cargo test \
  -p train-station --features io --tests
cargo test \
  -p train-station --features io --test bridge \
  all_seventeen_builtins_preserve_exact_wire_bits -- --exact
cargo test \
  -p train-station --features io --test json \
  every_builtin_emits_the_specified_tokens_and_reloads_bit_exactly -- --exact
cargo clippy \
  -p train-station --features io --lib --tests -- -D warnings
```

There are still 18 integration targets. Record each target's executed counts, including
the new cases, and the unit-test count. Do not run the ignored baseline writer or update
the goldens to accept a mismatch. Existing `golden_json_and_digests_match` checks all 752
failure kinds/offsets and the recorded bytes/digests; the flipped-byte control stays active.

Unpinned diagnostic changes: typed mismatches use `invalid container type`, `expected a
string`, `expected a nonnegative integer`, and `expected a boolean` instead of serde's
value-specific type descriptions. Truncated hex escapes/literals can report `invalid
escape`/`expected ident` rather than serde's EOF wording. Token-buffer rejection uses
`decoded token exceeds policy` (mapped to the existing name/metadata messages where
applicable). Embedded profile budgets add `digest entry count exceeds policy` and
`manifest entry count exceeds policy`. Schema-specific errors, pinned policy messages,
error kinds and recorded line/column offsets remain compatibility obligations.

Source contradictions/stale text: the finding's public `serde_json::Value` re-export was
already replaced by Z3. `docs/json-v1.md` is frozen and therefore unchanged: its pinned
serde parser/one-oversized-token explanation describes the former implementation; the new
reader checks token growth before extending storage. Its effective recursion ceiling is
retained. The private-number object is no longer used to transport numbers; the format
already excludes literal use of that private protocol. No outside-path wiring is needed
for Z4. Consumer migrations, manifest dependency removal and lockfile regeneration remain
Z5 work.
The card's source list abbreviates the binary decoder: `src/binary/header/decode.rs` also
required replacement, and `src/binary/read/metadata.rs` now passes its limits to the embedded
JSON parsers. Both files are within this row's assigned crate.

Author verification: scoped rustfmt and `git diff --check`, plus source/fixture inspection.
No build, test, Clippy or timing command was run: the author session forbids them. All
runtime results and positive test counts remain for the coordinator's verification session.

## Z5 consumer migration author handoff

The remaining serde consumers were io integration tests, not validation's report model.
They now use `JsonValue::read` and `JsonValue::write` through `tests/json_support/mod.rs`.
The literal tokens, 24 permanent inputs, golden outputs, 752 error expectations and seven
digest records are unchanged. The later owned-codec maintenance writer `golden::write_golden`
has since been removed with its write mode, since the corpus is frozen and is not regenerated.
The original serde writer remains in Z1 history (`444c12c5`).

The broad float spelling control retains its boundary, midpoint and deterministic bit-pattern
inputs. Its new name is `finite_float_spelling_matches_independent_shortest_decimal_search`.
Instead of the removed serializer it uses a slow, independent reference: precision-limited
scientific formatting, nearest-even decimal rounding, and progressively increasing precision
until parsing returns the input bits. The reference then applies the frozen notation
thresholds. Production uses shortest `Debug` formatting and a decimal midpoint correction.
This reference has not been executed in the author session.

Validation's existing `worker::file_sha256` is now public within the unpublished harness,
so all integration targets reuse one streaming file hasher. It uses `Sha256::new` with a
64 KiB read buffer, retries interrupted reads and reports open/read errors as `Codec` with
the path. Every one of the seven former utility call sites now uses this helper or hashes
the already-owned bytes directly with `Sha256::digest`. The role receipt keeps its
`digest`, two spaces, `path` spelling. No timing default or SHA-NI promotion changes.

Current-source credit:

- Z2 `9ec9a2c0`: `src/sha256.rs`, `src/binary/digest.rs` and `tests/sha256.rs`, including
  `fips_vectors_match_with_both_bodies` and `one_million_a_matches_with_both_bodies`.
- Z3 `31346485` and Z4 `69242278`: `src/json/value.rs` owns the public document API;
  `golden::owned_document_reader_and_writer_match_every_serde_value_golden` already checks
  the replacement against the frozen serializer output.
- At final verification `019af6ee`, validation already had its own ordered report model in
  `src/report/codec.rs`, exercised by `src/report/tests.rs::all_record_kinds_roundtrip`.
  `src/support_ledger/{render,pretty}.rs` also uses that report model. Replacing it with io's
  sorted object model would change bytes. These consumers are intentionally preserved.
- Examples already used io's public API: `tests/persistence.rs` has
  `awkward_floats_round_trip_bit_exactly_through_every_path` and
  `only_selected_metadata_is_written_and_read_back`, originating in `776ab83d` and present
  at `019af6ee`. No example edits are necessary.

New test: package `train-station-validation`, integration target `v5`,
`file_digest_streams_known_vectors_and_observes_replaced_contents`. It hashes the empty,
`abc` and million-`a` independent vectors through the same path, including spaces in its
name, then requires a missing-file `Codec` failure. The renamed float test is in package
`train-station` with `io` enabled, target `json`.

Verification session commands:

```sh
cargo build -p train-station-validation --bins
cargo build -p train-station-validation --bins --features libtorch-reference
cargo test -p train-station-validation --lib
cargo test -p train-station-validation --features libtorch-reference \
  --test v5 --test training_certificates --test fusion --test fusion_single
cargo test --profile examples-test -p train-station-examples --test persistence --test checkpoint
cargo test -p train-station --features io --test json --test json_codec --test json_metadata \
  --test binary_profile --test sha256
cargo clippy -p train-station --features io --lib --tests -- -D warnings
cargo clippy -p train-station-validation --lib --bins --test v5 --test training_certificates \
  --test fusion --test fusion_single --features libtorch-reference -- -D warnings
cargo clippy -p train-station-examples --lib --bins --test persistence --test checkpoint -- -D warnings
cargo tree --workspace -e normal,dev,build --offline --locked
```

Apply V4's baseline-name scope to the validation lib run, and retain V4e–g's disposition
for half timing. Ignored timing and archived-artifact captures remain ignored; in particular
`training_certificates`' ignored capture is a compile check here, not an executed certificate
claim. Use the provisioned T0 native toolchain for `libtorch-reference`. The added digest
case also runs alone with `cargo test -p train-station-validation --test v5
file_digest_streams_known_vectors_and_observes_replaced_contents -- --exact`.

After building, run the controller with the resource wrapper and compare both ledger files:

```sh
target/debug/train-station-validate ledger --check
target/debug/train-station-validate ledger --output "$TMPDIR/Z5-ledger"
cmp docs/support-ledger/support-ledger.json "$TMPDIR/Z5-ledger/support-ledger.json"
cmp docs/support-ledger/README.md "$TMPDIR/Z5-ledger/README.md"
```

The live ledger has evolved since Z1, including V5 (`762e7cbc`); compare regenerated live
bytes to the committed live files, and compare Z1's historical ledger fixture to its frozen
digest. Do not replace the live ledger with the `019af6ee` fixture.

Author checks performed: source/history audit; `cargo generate-lockfile --offline`;
`cargo tree --workspace -e normal,dev,build --offline --locked` (only seven workspace
packages); changed-file rustfmt; `git diff --check`; source census finding no remaining
serde/sha2 Rust references or `sha256sum` process calls. No builds, tests, Clippy, native
validation, generated-ledger execution or timings were run, as required by the author
contract. Runtime byte identity and positive executed counts remain verifier obligations.

Stale card/finding statements: validation's 67-file/1,272-use serde migration was already
unnecessary at `019af6ee`; examples already use the public persistence API. The three
`serde_json::json!` description undercounts the remaining test macro invocations. Z3/Z4
already removed production serde use; Z5 removes the test use and manifest declarations.
The frozen `docs/json-v1.md` still describes the former pinned parser, as Z4 recorded.
No files outside the allowed paths need a Z5 repair. The coordinator alone records this
handoff under the card and updates board state. Z6 still owns dependency enforcement and
public zero-dependency claims.
