# O7 softmax execution qualification

Source audit at `1471250eb764169241438a08b0ea47870bc7d871`. No timing,
build or test execution was authorized in the author session. The verifier owns
executed correctness results; B1–B5 own performance selection.

## Existing direct path

S17.29 (`fa753d48`) already removed the three shape/stride vector copies from
`cpu.rs::run_softmax`. Shape, input strides and output strides are borrowed
across `KernelCall::run_ranked`, which joins before returning. There are zero
metadata copies or metadata allocations at those three sites.

For F32 unit-stride input and output axes, `softmax_row` calls
`canonical_maxsum::packed_max_sum` and `row::normalize::<false>` with the bound
ISA. The bodies are scalar, SSE2, AVX2+FMA or AVX-512F, subject to existing
eligibility. Statistics preserve the 64-lane, 1024-element canonical block tree.
Special maxima use the ordered scalar statistics fallback; nonfinite row maxima
use scalar normalization. Nonunit axes use scalar loads and normalization.
Empty outputs return before row traversal. A specialist name alone does not
describe these geometry- and value-dependent fallbacks.

S17.78 (`b689df5d`) already added packed seeded VJP arithmetic and whole-row team
scheduling in `vjp/{mod.rs,packed.rs}`. `drive` borrows shape and the three stride
slices across the joined adjoint launch. Nonunit seed/value/output strides use
the scalar canonical walk. The VJP trace's `softmax_vjp_cpu_scalar` name describes
its schedule registration, not necessarily its arithmetic body.

Arithmetic for F32 rows with finite, nonzero block maxima: statistics read each
input twice, normalization reads it once and writes once (16 bytes/element). The seeded VJP
reads seed and saved output in the dot and again in the final formula, then
writes once (20 bytes/element). These are issued element accesses, excluding
reduction scratch and block-combine arithmetic, not measured DRAM traffic.
Exceptional statistics can skip the sum pass or repeat a maximum scan.

The direct SIMD candidate is therefore already implemented; preserve it and
reuse its canonical row and VJP tests. Its performance hypothesis remains lower
completed forward/seeded-backward latency than scalar on packed large rows.
Falsifiers are a repeatable incumbent regression, tiny/tail losses, or no gain
after dispatch and completion. Compare `[1,7]`, `[1,8193]`, `[2048,17]` and
`[4096,1024]`, packed versus transposed axes, empty domains, nonfinite values,
scalar versus enabled ISA and worker budgets 1/4. Keep fusion disabled for this
experiment. S17 implementation/final-verification history is correctness
provenance, not a newly measured speedup on this tree.

Existing source-backed controls from those commits are
`row/tests.rs::packed_rows_preserve_seeded_canonical_trees_offsets_and_tails`,
`packed_rows_preserve_special_blocks_and_first_winner_bits`, and
`vjp/tests.rs::{f32_rows_match_the_canonical_tree,f32_specials_and_strided_rows_keep_canonical_bits}`.
The existing `norm_softmax_family` target supplies ATen probe comparisons in
`softmax::{rows_equal_aten_including_all_infinite_and_large_rows,seeded_gradients_equal_aten}`.
The new `softmax::row_execution_preserves_bits_across_layouts_and_cpu_features`
compares public forward and seeded backward across layouts/features/budgets.

## Separate fused candidate: retain one Add block

`producer.rs::Job::row` fills scratch with separately rounded Add values for
statistics. `write_row` fills it again when Add is unprojected, even for an extent
at most `canonical::BLOCK` (1024). A projected Add is produced once and read back
for normalization; a multi-block unprojected row is recomputed block by block.
There is no shape/stride vector copy in this joined producer: `Region` borrows
the plan's two broadcast mappings and output layouts are borrowed.

Candidate, **not selected**: for a nonempty unprojected row of extent at most
BLOCK, normalize directly from the still-initialized statistics block. Retain
the separately rounded Add, canonical tree, nonfinite bits, fresh outputs,
projection order and tracked source fallback. Do not reuse the final block of a
multi-block row as though it were the first. Scratch remains invocation-owned
until the joined row work completes; no persistent operand address is needed.

Arithmetic for dense inputs with finite, nonzero block maxima, excluding reduction
scratch/combine work:
the incumbent issues 40 bytes/element unprojected and 32 projected. One-block
reuse would issue 28 bytes/element unprojected: it removes two input reads, one
scratch write and one addition per element. Each gathered operand adds 8
bytes/element per fill (gather read/write); its second gather would also disappear.
`row_fusion.rs::configurations` correctly keeps two Add passes unprojected and
one projected for the incumbent. Only an adopted reuse path should change that
model to one pass and 28 bytes/element for its narrowed domain.

B1/B3 experiment: paired completed Add→Softmax calls at BLOCK−1/BLOCK/BLOCK+1,
with Add projected/unprojected, dense/broadcast/strided operands, finite and
nonfinite rows, scalar/enabled ISA and workers 1/4. Include Add→LogSoftmax because
it shares the producer. Controls are the immediate incumbent, multi-block and
projected paths, and direct softmax forward/seeded VJP. Freeze timed compilation,
allocation, publication and output-drop scope. Require strict bit equality and
the existing paired confidence-interval protocol against the immediate and
task-initial incumbents, plus matched LibTorch work. A repeatable control loss
or inconclusive completed-call benefit falsifies promotion. No speedup is
claimed and the incumbent remains selected pending those measurements.

`plan::tests::row_fusion_tests::softmax_single_block_reuse_matches_source` qualifies
the incumbent at the three block boundaries with projected/unprojected Add,
every bound configuration, finite and nonfinite rows, and both terminal ops.
It does not establish that reuse executes. Existing
`row_producers_match_every_output_and_bound_configuration` covers strided and
broadcast mappings, and `row_producers_preserve_special_bits_capture_and_tracked_fallback`
covers tracked source replay. These remain independent controls.

## Verification handoff

No production body or cost-model selection changes in O7. Run the card's
`cargo test -p train-station --test norm_softmax_family softmax::`
and `cargo test -p train-station --lib softmax_single_block_reuse_matches_source`.
Also run the existing
`--lib ops::softmax::row::tests::`, `--lib ops::softmax::vjp::tests::` and
`--lib plan::tests::row_fusion_tests::` controls, selecting each filter separately.
Lint the library/test sources with warnings denied and format the changed Rust
files. Repeat the affected correctness targets with `--no-default-features`
to cover the build without helper threads; timing remains with B1–B5.

The maintainers' performance logbook (entry O7, softmax row execution and one-block reuse)
records the direct S17 provenance and separate **not-run** one-block candidate,
controls, falsifier and B1/B3 owner above. The O7 finding's claims of
three metadata vector copies, ignored ISA and scalar-only output exponentials
are stale for the current F32 packed path; its unprojected fused recomputation
finding remains current.
