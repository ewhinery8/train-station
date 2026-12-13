#ifndef TRAIN_STATION_REFERENCE_H
#define TRAIN_STATION_REFERENCE_H

#include <stdint.h>

// C ABI of the LibTorch reference shim (libtrain_station_reference).
//
// A caller creates a ReferenceContext, prepares a ReferenceCase from a CaseDescriptor, runs it into
// a ReferenceResult with a RunDescriptor and reads the result with reference_export. Each of the
// three handles is owned by the caller and released by its own reference_destroy_* function.
//
// Every function except the destroy functions returns one REFERENCE_* status and takes an optional
// ErrorBuffer. No C++ exception crosses the boundary. The library keeps no pointer to a descriptor
// or to caller memory after the call returns: tensor storage and attributes are copied during
// reference_prepare and seeds during reference_run.

#ifdef __cplusplus
extern "C" {
#define TRAIN_STATION_NOEXCEPT noexcept
#else
#define TRAIN_STATION_NOEXCEPT
#endif

/// Version every descriptor must carry in `abi_version`; a different value is REFERENCE_INVALID.
#define REFERENCE_ABI_VERSION 6u

/// Status of a call. REFERENCE_OK is success.
#define REFERENCE_OK 0
/// The call was malformed: a required pointer is NULL, a header, shape or size is wrong, or an
/// ordinary C++ exception (`std::exception`) was thrown.
#define REFERENCE_INVALID 1
/// The request is well formed but the shim declines it: an unknown device or run mode, a recipe or
/// dtype the device does not support, or a case outside a mode's contract.
#define REFERENCE_UNSUPPORTED 2
/// LibTorch (`c10::Error`), an allocation failure or an unknown exception.
#define REFERENCE_EXCEPTION 3

/// `part` of reference_export: dtype `u32`, rank `u32`, then one `u64` per dimension, all little
/// endian. An undefined output exports eight zero bytes.
#define REFERENCE_PART_METADATA 1u
/// `part` of reference_export: the output's elements, row-major and contiguous, with lazy conjugate
/// and negative bits resolved. Timed results have no values.
#define REFERENCE_PART_VALUES 2u
/// Owned diagnostic packet at ordinal zero; only the observation run mode produces it.
#define REFERENCE_PART_TIMED_OBSERVATION 3u
/// Dtype codes of TensorDescriptor.dtype and of exported metadata.
#define REFERENCE_DTYPE_F32 1u
#define REFERENCE_DTYPE_BOOL 2u
#define REFERENCE_DTYPE_I64 3u
#define REFERENCE_DTYPE_F64 4u
#define REFERENCE_DTYPE_I8 5u
#define REFERENCE_DTYPE_U8 6u
#define REFERENCE_DTYPE_I16 7u
#define REFERENCE_DTYPE_U16 8u
#define REFERENCE_DTYPE_I32 9u
#define REFERENCE_DTYPE_U32 10u
#define REFERENCE_DTYPE_U64 11u
/// Reserved: LibTorch has no 128-bit integer scalar type. A descriptor naming these codes is
/// answered with REFERENCE_UNSUPPORTED; the exact oracle covers them.
#define REFERENCE_DTYPE_I128 12u
#define REFERENCE_DTYPE_U128 13u
#define REFERENCE_DTYPE_F16 14u
#define REFERENCE_DTYPE_BF16 15u
#define REFERENCE_DTYPE_C64 16u
#define REFERENCE_DTYPE_C128 17u
/// Device of ConfigurationDescriptor.device_kind; any other value is REFERENCE_UNSUPPORTED.
#define REFERENCE_DEVICE_CPU 1u
/// CUDA device zero; the optional CUDA reference supports F32 Add and Matmul.
#define REFERENCE_DEVICE_CUDA 2u
/// Value for ConfigurationDescriptor.math_mode; the shim does not read the field.
#define REFERENCE_MATH_STRICT 1u

/// Optional TensorDescriptor view_kind. Zero preserves the original strided-view import.
#define REFERENCE_VIEW_AS_STRIDED 0u
#define REFERENCE_VIEW_EXPAND 1u

/// Values of RunDescriptor.mode. An unlisted mode is REFERENCE_UNSUPPORTED. Each timed or prepared
/// mode below states its own seed contract; the untimed modes are the two next lines.
/// Untimed forward on clones of the prepared inputs. No seeds.
#define REFERENCE_RUN_FORWARD 1u
/// Untimed forward and backward. `seeds[0]` is the output gradient (`seed_count` is 1); the result
/// holds the output followed by one gradient slot per input, undefined for a non-differentiable
/// or unrequested input.
#define REFERENCE_RUN_VJP 2u
/// Forward on the prepared inputs without per-run clones or host copies.
/// Metadata export works; values export is rejected.
#define REFERENCE_RUN_FORWARD_TIMED 3u
/// Cache tracked leaves and a seed. Not a timed measurement.
#define REFERENCE_RUN_PREPARE_TRACKED 4u
/// `grad` cleared, forward, backward, fence. Leaves and the seed already exist.
#define REFERENCE_RUN_FORWARD_BACKWARD_TIMED 5u
/// Fresh recorded graph. Not a timed measurement.
#define REFERENCE_RUN_BACKWARD_PREPARE 6u
/// Backward and gradient fence on the graph from the last prepare.
#define REFERENCE_RUN_BACKWARD_TIMED 7u
/// One retained graph. Not a timed measurement.
#define REFERENCE_RUN_RETAINED_PREPARE 8u
/// Gradient clear, retained backward, and gradient fence.
#define REFERENCE_RUN_RETAINED_TIMED 9u
/// Untimed CPU recipe121 diagnostic of the prepared forward/backward timed runner.
/// No seeds pointer; seed_count is 0, or 1 to retain an exported alias until a second observation.
/// Packet v1: eight little-endian u32s (version, alias, inputs, leaf-before, live-before,
/// live-after-result, live-after-alias, leaf-after), then output and two input-gradient slots.
/// Each slot is dtype/rank u32, dimensions u64, byte-count u64, exact value bytes;
/// an undefined slot is dtype=rank=byte-count=0. Live masks use these three slot bits.
#define REFERENCE_RUN_TIMED_OBSERVATION 10u
/// CPU recipe121 mixed integer/floating backward, or recipe120 (remainder) backward with a half
/// operand; published handles retain backing until disposal, but prepared leaf-gradient slots are
/// cleared before returning. No seed pointer/count.
#define REFERENCE_RUN_MIXED_FLOOR_COMPLETED 11u
/// Untimed observation of mode11, with mode10's optional diagnostic exported alias.
#define REFERENCE_RUN_MIXED_FLOOR_OBSERVATION 12u
/// Untimed CPU recipe100 backward with pre-existing leaf gradients.
/// Three descriptors: result seed, dividend gradient, divisor gradient. Only requested slots
/// consume their initial gradient; exports are the result and both post-backward gradient slots.
/// Only independent contiguous whole-leaf operands are supported; shared/view inputs decline.
#define REFERENCE_RUN_DIV_TRUNC_ACCUMULATE 13u
/// CPU recipe100 prepared public backward, fencing output and requested leaf gradients.
/// Export ordinals are output=0, dividend=1, divisor=2 (undefined if unrequested).
/// Prepared gradient owners are cleared before returning; values export remains disabled.
/// Independent contiguous whole-leaf inputs only; no seed pointer/count.
#define REFERENCE_RUN_DIV_TRUNC_COMPLETED 14u
/// Untimed observation of mode14's publication and retirement sequence. seed_count=0/1
/// selects whether exported aliases survive result and leaf disposal; seeds must be null.
/// Packet v2 extends v1's header with live-after-leaf after leaf-after. It observes result
/// disposal, then prepared gradient clearing, then alias disposal; slots retain input order.
#define REFERENCE_RUN_DIV_TRUNC_OBSERVATION 15u
/// Additive shared-fixture preparation: exactly one explicit output cotangent descriptor.
/// Shape, dtype and device are validated against the actual prepared forward output.
#define REFERENCE_RUN_PREPARE_TRACKED_SEEDED 19u
#define REFERENCE_RUN_BACKWARD_PREPARE_SEEDED 20u
#define REFERENCE_RUN_RETAINED_PREPARE_SEEDED 21u
/// Untimed actual prepared invocations with host capture. Backward publications are output0
/// followed by one gradient slot per input, undefined when absent. No seeds on these calls.
#define REFERENCE_RUN_FORWARD_CAPTURE 22u
#define REFERENCE_RUN_FORWARD_BACKWARD_CAPTURE 23u
#define REFERENCE_RUN_BACKWARD_CAPTURE 24u
#define REFERENCE_RUN_RETAINED_CAPTURE 25u
/// Same work, fences and publication owners as22..25; metadata only and no host copy.
#define REFERENCE_RUN_FORWARD_COMPLETED 26u
#define REFERENCE_RUN_FORWARD_BACKWARD_COMPLETED 27u
#define REFERENCE_RUN_BACKWARD_COMPLETED 28u
#define REFERENCE_RUN_RETAINED_COMPLETED 29u
/// Cache tracked leaves/views for staged tracked forward, with no seed or numerical invocation.
#define REFERENCE_RUN_PREPARE_FORWARD_TRACKED 30u
/// Reset mutable workload state before a warm invocation; no numerical work or publication.
#define REFERENCE_RUN_STATEFUL_RESET 31u
/// Run the prepared numerical trajectory without collecting observation snapshots.
#define REFERENCE_RUN_STATEFUL_INVOKE 32u
/// Same numerical trajectory, retaining per-update snapshots for clock-disabled proof.
#define REFERENCE_RUN_STATEFUL_CAPTURE 33u
/// Pack the last captured invocation after its compute boundary. Never reruns its work.
#define REFERENCE_RUN_STATEFUL_OBSERVE 34u

/// Values of ErrorBuffer.kind. They match the validation wire tags. `0xffffffff` means the shim
/// noted no kind for the failure.
#define REFERENCE_KIND_UNSET 0xffffffffu
#define REFERENCE_KIND_SHAPE 0u
#define REFERENCE_KIND_DTYPE 1u
#define REFERENCE_KIND_DEVICE 2u
#define REFERENCE_KIND_LAYOUT 3u
#define REFERENCE_KIND_ALLOCATION 4u
#define REFERENCE_KIND_EXECUTION 5u
#define REFERENCE_KIND_GRADIENT 6u
#define REFERENCE_KIND_CATALOG 7u
#define REFERENCE_KIND_INDEX 8u

/// Caller-owned buffer that receives the message of a failed call. Pass NULL to ignore messages.
///
/// The caller sets `bytes` (may be NULL) and `capacity`; the shim never owns or frees `bytes`. Each
/// call that takes an ErrorBuffer first resets it to `written = 0`, `required = 0` and
/// `kind = REFERENCE_KIND_UNSET`, so a successful call leaves those values. On a failure that has a
/// message the shim sets `required` to the full message length in bytes and copies
/// `written = min(required, capacity)` bytes: a message longer than `capacity` is truncated
/// (`written < required`), and the text is not NUL terminated. With `bytes` NULL or `capacity` 0
/// nothing is copied and `written` is 0. Some REFERENCE_UNSUPPORTED declines have no message
/// (`required` stays 0).
///
/// `kind` is the REFERENCE_KIND_* of the failing call, read from a thread-local the shim set when
/// the failure was raised and cleared as the message is written. Read it from the same thread,
/// right after the failing call, and before any other shim call on that thread.
typedef struct ErrorBuffer {
    uint8_t* bytes;
    uint64_t capacity;
    uint64_t written;
    uint64_t required;
    uint32_t kind;
} ErrorBuffer;

/// Arguments of reference_create. `abi_version` must be REFERENCE_ABI_VERSION and `struct_size`
/// at least `sizeof(ConfigurationDescriptor)`; a larger size is accepted and the extra bytes are
/// ignored. Every descriptor below follows the same `abi_version` / `struct_size` rule for its type
/// (`RunDescriptor` needs only 12 bytes to be read, see reference_run).

typedef struct ConfigurationDescriptor {
    uint32_t abi_version;
    uint32_t struct_size;
    /// REFERENCE_DEVICE_CPU or REFERENCE_DEVICE_CUDA.
    uint32_t device_kind;
    /// LibTorch intra-op thread count (applied process-wide); must be at least 1.
    uint32_t thread_count;
    /// REFERENCE_MATH_STRICT; not read.
    uint32_t math_mode;
} ConfigurationDescriptor;

/// One input or seed tensor, described as a strided view of a caller-owned byte buffer. The shim
/// copies `storage` while it imports the descriptor and keeps no pointer into it.
/// The legacy prefix ending after base_shape remains valid and defaults to the strided recipe.
typedef struct TensorDescriptor {
  uint32_t abi_version;
  uint32_t struct_size;
  /// REFERENCE_DTYPE_*. An unknown code is REFERENCE_INVALID; the 128-bit codes are
  /// REFERENCE_UNSUPPORTED.
  uint32_t dtype;
  /// Number of dimensions, at most 16.
  uint32_t rank;
  /// `rank` dimension sizes. Required (may point to an empty array when `rank` is 0).
  int64_t const *shape;
  /// `rank` strides in bytes, each a multiple of the element width; may be negative. Required.
  int64_t const *byte_strides;
  /// Offset of the first element in the storage leaf, a multiple of the element width.
  uint64_t byte_offset;
  /// Bytes of the storage leaf; must equal the product of `base_shape` times the element width.
  /// May be NULL only when the leaf has no elements.
  uint8_t const *storage;
  uint64_t storage_bytes;
  /// Nonzero asks for a gradient of this input in reference_run's VJP modes.
  uint32_t requires_grad;
  /// Identical keys share one cloned storage buffer (views / aliases).
  uint32_t storage_key;
  /// Identical keys share one autograd leaf for VJP accumulation.
  uint32_t leaf_key;
  /// Rank of the storage leaf. Views default to `as_strided` on this shape.
  uint32_t base_rank;
  /// Row-major storage-leaf shape. Null only when `base_rank` is 0.
  int64_t const *base_shape;
  /// Optional tail: a recorded Expand recipe uses one sum_to adjoint, not staged as_strided sums.
  /// Omitted by legacy descriptors whose struct_size ends after base_shape.
  uint32_t view_kind;
} TensorDescriptor;

/// Arguments of reference_prepare: which recipe to run and its inputs. The shim copies `attributes`
/// and every input during the call.
typedef struct CaseDescriptor {
  uint32_t abi_version;
  uint32_t struct_size;
  /// Recipe number understood by the shim's recipe dispatcher.
  uint32_t recipe_id;
  /// Length of `inputs`; each record occupies its own struct_size bytes, including alignment.
  uint32_t input_count;
  TensorDescriptor const *inputs;
  /// Recipe-specific little-endian attribute bytes. May be NULL only when `attributes_bytes` is 0.
  uint8_t const *attributes;
  uint64_t attributes_bytes;
} CaseDescriptor;

/// Arguments of reference_run. Only the first 12 bytes (version, size, mode) are required to be
/// present; a mode that reads `seed_count` or `seeds` needs `struct_size` of at least
/// `sizeof(RunDescriptor)`, otherwise the call fails with REFERENCE_INVALID.
typedef struct RunDescriptor {
    uint32_t abi_version;
    uint32_t struct_size;
    /// REFERENCE_RUN_*.
    uint32_t mode;
    /// Length of `seeds`; each mode fixes the accepted count.
    uint32_t seed_count;
    /// Seed or initial-gradient tensors. Copied during the call. NULL when `seed_count` is 0.
    TensorDescriptor const* seeds;
} RunDescriptor;

/// Opaque handles. Each is created by one function, owned by the caller and released exactly once
/// by its reference_destroy_* function. Each handle holds its own reference to the configuration
/// state it came from.
/// Configuration (device and thread count) shared by the cases prepared from it.
typedef struct ReferenceContext ReferenceContext;
/// Imported inputs of one recipe, ready to run any number of times.
typedef struct ReferenceCase ReferenceCase;
/// Outputs (and gradients) of one run, read with reference_export.
typedef struct ReferenceResult ReferenceResult;

// Calls. Unless stated otherwise a function returns REFERENCE_OK on success and otherwise one of
// the other REFERENCE_* statuses with the failure described in `error`. A function that returns a
// handle through `output` sets `*output = NULL` before it does anything else (when `output` is not
// NULL), so `*output` is NULL after every failure. `error` may always be NULL.

/// Creates a context. `configuration` and `output` must not be NULL (REFERENCE_INVALID).
/// REFERENCE_UNSUPPORTED for a device other than the CPU, or for CUDA when LibTorch has no CUDA
/// support; `thread_count` of 0 is REFERENCE_INVALID. Selecting CUDA disables TF32 cuBLAS for the
/// process. On success the caller owns `*output` and releases it with reference_destroy_context.
int32_t reference_create(const ConfigurationDescriptor* configuration, ReferenceContext** output,
                         ErrorBuffer* error) TRAIN_STATION_NOEXCEPT;
/// Resolves the same compiled callable as reference_run, without input import, execution or clocks.
/// Attribute bytes remain borrowed for this call; no tensor values are read. Device capability
/// and unsupported recipe/opcode return REFERENCE_UNSUPPORTED. This certifies recipe admission,
/// not numerical domain correctness or completed work.
int32_t reference_admit_recipe(uint32_t recipe_id, uint8_t const* attributes,
                               uint64_t attributes_bytes, uint32_t cuda) TRAIN_STATION_NOEXCEPT;
/// Imports a case on `context`. `context`, `descriptor` and `output` must not be NULL, and
/// `descriptor->attributes` may be NULL only when `attributes_bytes` is 0. A malformed tensor
/// descriptor (rank, shape, strides, storage size) is REFERENCE_INVALID. A CUDA context accepts
/// only F32 inputs and the CUDA recipes, and answers REFERENCE_UNSUPPORTED otherwise. On success
/// the caller owns `*output` and releases it with reference_destroy_case.
int32_t reference_prepare(ReferenceContext* context, const CaseDescriptor* descriptor,
                          ReferenceCase** output, ErrorBuffer* error) TRAIN_STATION_NOEXCEPT;
/// Runs `prepared_case` once in `descriptor->mode`. `prepared_case`, `descriptor` and `output` must
/// not be NULL. The mode (see REFERENCE_RUN_*) fixes `seed_count` and whether values can be
/// exported; a mode or case outside its contract is REFERENCE_UNSUPPORTED or REFERENCE_INVALID. A
/// case can be run repeatedly; the prepare and timed modes keep their state in the case. On success
/// the caller owns `*output` and releases it with reference_destroy_result.
int32_t reference_run(ReferenceCase* prepared_case, const RunDescriptor* descriptor,
                      ReferenceResult** output, ErrorBuffer* error) TRAIN_STATION_NOEXCEPT;
/// Copies one part of output `ordinal` of `result` into `destination`. `result` and `required`
/// must not be NULL. Once the part is found, `*required` receives its size in bytes. With
/// `destination` NULL or `capacity` 0 nothing is copied and the call succeeds, so a caller can
/// size the buffer first; a nonzero `capacity` below `*required` is REFERENCE_INVALID, otherwise
/// exactly `*required` bytes are written. `ordinal` indexes the outputs in the order the mode
/// produces them; an out-of-range ordinal or an unknown `part` is REFERENCE_INVALID. For
/// REFERENCE_PART_TIMED_OBSERVATION only ordinal 0 of an observation result is valid. `result` is
/// not modified, so the same result can be exported any number of times.
int32_t reference_export(const ReferenceResult* result, uint32_t ordinal, uint32_t part,
                         uint8_t* destination, uint64_t capacity, uint64_t* required,
                         ErrorBuffer* error) TRAIN_STATION_NOEXCEPT;
/// Releases a result. NULL is allowed and does nothing. Passing a handle twice is undefined.
void reference_destroy_result(ReferenceResult* result) TRAIN_STATION_NOEXCEPT;
/// Releases a prepared case. NULL is allowed and does nothing. Passing a handle twice is undefined.
void reference_destroy_case(ReferenceCase* prepared_case) TRAIN_STATION_NOEXCEPT;
/// Releases a context. NULL is allowed and does nothing. Passing a handle twice is undefined.
void reference_destroy_context(ReferenceContext* context) TRAIN_STATION_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif
