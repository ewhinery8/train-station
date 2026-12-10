//! Pairs LibTorch 2.14 refuses beyond `libtorch_gaps::LIBTORCH_GAPS`, one table per probed family.
//!
//! Every row was observed by the family's `libtorch-reference` probe test, which also re-proves
//! that no other pair of the family is refused. The support-ledger parity rule consumes these
//! tables (S17.05).

use crate::contract::libtorch_gaps::libtorch_answers;

/// One pair LibTorch refuses beyond `LIBTORCH_GAPS`: the forward pass, the seeded backward pass,
/// or both. A refused forward pass implies a refused backward pass.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Refusal {
    pub(crate) operation: &'static str,
    pub(crate) dtype: &'static str,
    pub(crate) forward: bool,
    pub(crate) backward: bool,
}

const fn refused(operation: &'static str, dtype: &'static str) -> Refusal {
    Refusal {
        operation,
        dtype,
        forward: true,
        backward: true,
    }
}

const fn backward_refused(operation: &'static str, dtype: &'static str) -> Refusal {
    Refusal {
        operation,
        dtype,
        forward: false,
        backward: true,
    }
}

/// Elementwise refusals observed by the `libtorch_acceptance_elementwise` probe over the 66
/// operations and the 15 dtypes LibTorch represents (I128 and U128 have no scalar type). The
/// pairs `LIBTORCH_GAPS` already holds are not repeated, and a backward pass on an integer or Bool
/// operand is refused by rule (`can_require_grad`), so only the other backward refusals are listed.
/// Half `gelu` backward is absent on purpose: the shim's oneDNN path declines it on hosts with
/// `avx2_vnni_2` only, so it is a host-dependent answer, not a LibTorch refusal.
pub(crate) const ELEMENTWISE_REFUSALS: &[Refusal] = &[
    refused("abs", "bool"),
    refused("abs", "u16"),
    refused("abs", "u32"),
    refused("abs", "u64"),
    refused("neg", "bool"),
    refused("neg", "u16"),
    refused("neg", "u32"),
    refused("neg", "u64"),
    refused("sign", "u16"),
    refused("sign", "u32"),
    refused("sign", "u64"),
    refused("sign", "c64"),
    refused("sign", "c128"),
    refused("square", "u16"),
    refused("square", "u32"),
    refused("square", "u64"),
    refused("erf", "c64"),
    refused("erf", "c128"),
    refused("erfc", "c64"),
    refused("erfc", "c128"),
    refused("silu", "bool"),
    refused("silu", "i8"),
    refused("silu", "u8"),
    refused("silu", "i16"),
    refused("silu", "u16"),
    refused("silu", "i32"),
    refused("silu", "u32"),
    refused("silu", "i64"),
    refused("silu", "u64"),
    backward_refused("silu", "c64"),
    backward_refused("silu", "c128"),
    refused("gelu", "bool"),
    refused("gelu", "i8"),
    refused("gelu", "u8"),
    refused("gelu", "i16"),
    refused("gelu", "u16"),
    refused("gelu", "i32"),
    refused("gelu", "u32"),
    refused("gelu", "i64"),
    refused("gelu", "u64"),
    refused("gelu", "c64"),
    refused("gelu", "c128"),
    refused("relu", "bool"),
    refused("relu", "u16"),
    refused("relu", "u32"),
    refused("relu", "u64"),
    refused("relu", "c64"),
    refused("relu", "c128"),
    refused("leaky_relu", "bool"),
    refused("leaky_relu", "i8"),
    refused("leaky_relu", "u8"),
    refused("leaky_relu", "i16"),
    refused("leaky_relu", "u16"),
    refused("leaky_relu", "i32"),
    refused("leaky_relu", "u32"),
    refused("leaky_relu", "i64"),
    refused("leaky_relu", "u64"),
    refused("leaky_relu", "c64"),
    refused("leaky_relu", "c128"),
    refused("clamp", "u16"),
    refused("clamp", "u32"),
    refused("clamp", "u64"),
    refused("clamp", "c64"),
    refused("clamp", "c128"),
    refused("div_trunc", "c64"),
    refused("div_trunc", "c128"),
    refused("div_floor", "c64"),
    refused("div_floor", "c128"),
    refused("fmod", "c64"),
    refused("fmod", "c128"),
    refused("remainder", "c64"),
    refused("remainder", "c128"),
    refused("lt", "c64"),
    refused("lt", "c128"),
    refused("le", "c64"),
    refused("le", "c128"),
    refused("gt", "c64"),
    refused("gt", "c128"),
    refused("ge", "c64"),
    refused("ge", "c128"),
    refused("logical_and", "u16"),
    refused("logical_and", "u32"),
    refused("logical_and", "u64"),
    refused("logical_or", "u16"),
    refused("logical_or", "u32"),
    refused("logical_or", "u64"),
    refused("logical_not", "u16"),
    refused("logical_not", "u32"),
    refused("logical_not", "u64"),
    refused("bitwise_and", "f16"),
    refused("bitwise_and", "bf16"),
    refused("bitwise_and", "f32"),
    refused("bitwise_and", "f64"),
    refused("bitwise_and", "c64"),
    refused("bitwise_and", "c128"),
    refused("bitwise_or", "f16"),
    refused("bitwise_or", "bf16"),
    refused("bitwise_or", "f32"),
    refused("bitwise_or", "f64"),
    refused("bitwise_or", "c64"),
    refused("bitwise_or", "c128"),
    refused("bitwise_xor", "f16"),
    refused("bitwise_xor", "bf16"),
    refused("bitwise_xor", "f32"),
    refused("bitwise_xor", "f64"),
    refused("bitwise_xor", "c64"),
    refused("bitwise_xor", "c128"),
    refused("bitwise_not", "f16"),
    refused("bitwise_not", "bf16"),
    refused("bitwise_not", "f32"),
    refused("bitwise_not", "f64"),
    refused("bitwise_not", "c64"),
    refused("bitwise_not", "c128"),
    refused("shift_left", "f16"),
    refused("shift_left", "bf16"),
    refused("shift_left", "f32"),
    refused("shift_left", "f64"),
    refused("shift_left", "c64"),
    refused("shift_left", "c128"),
    refused("shift_right", "f16"),
    refused("shift_right", "bf16"),
    refused("shift_right", "f32"),
    refused("shift_right", "f64"),
    refused("shift_right", "c64"),
    refused("shift_right", "c128"),
    refused("pow", "bool"),
    refused("atan2", "c64"),
    refused("atan2", "c128"),
    refused("logaddexp", "bool"),
    refused("logaddexp", "i8"),
    refused("logaddexp", "u8"),
    refused("logaddexp", "i16"),
    refused("logaddexp", "u16"),
    refused("logaddexp", "i32"),
    refused("logaddexp", "u32"),
    refused("logaddexp", "i64"),
    refused("logaddexp", "u64"),
    refused("maximum", "c64"),
    refused("maximum", "c128"),
    refused("minimum", "c64"),
    refused("minimum", "c128"),
];

/// Reduction, scan, softmax, projection and fused refusals observed by the
/// `libtorch_acceptance_reductions` probe over its 31 operations and the 15 dtypes LibTorch
/// represents. Convolution observations originally covered F32 only; the S17.48 probe source
/// adds F64/F16/BF16 and the S17.50 source adds C64/C128, with runtime acceptance deferred.
/// Integer convolution uses ATen's `AT_DISPATCH_ALL_TYPES_AND2` slow path, so Bool and the wide
/// unsigned integers are refused and the five standard integers answer. Rules as for
/// `ELEMENTWISE_REFUSALS`; the integer `mean` pairs stay in
/// `LIBTORCH_GAPS`, and an operation whose output carries no gradient (`output_has_gradient`) has
/// no backward pass to observe (the shim answers an empty gradient set), so none is listed. Every other backward pass of a float
/// or complex operand was answered, so the table holds forward refusals only. The S17.36 overload
/// rows (`min_dim`, `max_dim`, `min_all`, `max_all`) restate the pinned v2.14.0 dispatch sets
/// (`TensorCompareKernel.cpp`, `ReduceAllOpsKernel.cpp`: all standard types, Half, BFloat16 and
/// Bool; no `uint16/32/64`, no complex); the probe source covers them and its execution is
/// deferred to final verification, which re-proves or corrects each row.
pub(crate) const REDUCTION_REFUSALS: &[Refusal] = &[
    refused("min", "u16"),
    refused("min", "u32"),
    refused("min", "u64"),
    refused("min", "c64"),
    refused("min", "c128"),
    refused("max", "u16"),
    refused("max", "u32"),
    refused("max", "u64"),
    refused("max", "c64"),
    refused("max", "c128"),
    refused("min_dim", "u16"),
    refused("min_dim", "u32"),
    refused("min_dim", "u64"),
    refused("min_dim", "c64"),
    refused("min_dim", "c128"),
    refused("max_dim", "u16"),
    refused("max_dim", "u32"),
    refused("max_dim", "u64"),
    refused("max_dim", "c64"),
    refused("max_dim", "c128"),
    refused("min_all", "u16"),
    refused("min_all", "u32"),
    refused("min_all", "u64"),
    refused("min_all", "c64"),
    refused("min_all", "c128"),
    refused("max_all", "u16"),
    refused("max_all", "u32"),
    refused("max_all", "u64"),
    refused("max_all", "c64"),
    refused("max_all", "c128"),
    refused("argmin", "bool"),
    refused("argmin", "u16"),
    refused("argmin", "u32"),
    refused("argmin", "u64"),
    refused("argmin", "c64"),
    refused("argmin", "c128"),
    refused("argmax", "bool"),
    refused("argmax", "u16"),
    refused("argmax", "u32"),
    refused("argmax", "u64"),
    refused("argmax", "c64"),
    refused("argmax", "c128"),
    refused("var", "bool"),
    refused("var", "i64"),
    refused("var", "i8"),
    refused("var", "u8"),
    refused("var", "i16"),
    refused("var", "u16"),
    refused("var", "i32"),
    refused("var", "u32"),
    refused("var", "u64"),
    refused("std", "bool"),
    refused("std", "i64"),
    refused("std", "i8"),
    refused("std", "u8"),
    refused("std", "i16"),
    refused("std", "u16"),
    refused("std", "i32"),
    refused("std", "u32"),
    refused("std", "u64"),
    refused("norm", "bool"),
    refused("norm", "i64"),
    refused("norm", "i8"),
    refused("norm", "u8"),
    refused("norm", "i16"),
    refused("norm", "u16"),
    refused("norm", "i32"),
    refused("norm", "u32"),
    refused("norm", "u64"),
    refused("softmax", "bool"),
    refused("softmax", "i64"),
    refused("softmax", "i8"),
    refused("softmax", "u8"),
    refused("softmax", "i16"),
    refused("softmax", "u16"),
    refused("softmax", "i32"),
    refused("softmax", "u32"),
    refused("softmax", "u64"),
    refused("softmax", "c64"),
    refused("softmax", "c128"),
    refused("log_softmax", "bool"),
    refused("log_softmax", "i64"),
    refused("log_softmax", "i8"),
    refused("log_softmax", "u8"),
    refused("log_softmax", "i16"),
    refused("log_softmax", "u16"),
    refused("log_softmax", "i32"),
    refused("log_softmax", "u32"),
    refused("log_softmax", "u64"),
    refused("log_softmax", "c64"),
    refused("log_softmax", "c128"),
    refused("matmul", "bool"),
    refused("matmul", "u16"),
    refused("matmul", "u32"),
    refused("matmul", "u64"),
    refused("bmm", "bool"),
    refused("bmm", "u16"),
    refused("bmm", "u32"),
    refused("bmm", "u64"),
    refused("linear", "bool"),
    refused("linear", "u16"),
    refused("linear", "u32"),
    refused("linear", "u64"),
    refused("layer_norm", "bool"),
    refused("layer_norm", "i64"),
    refused("layer_norm", "i8"),
    refused("layer_norm", "u8"),
    refused("layer_norm", "i16"),
    refused("layer_norm", "u16"),
    refused("layer_norm", "i32"),
    refused("layer_norm", "u32"),
    refused("layer_norm", "u64"),
    refused("layer_norm", "c64"),
    refused("layer_norm", "c128"),
    refused("rms_norm", "bool"),
    refused("rms_norm", "i64"),
    refused("rms_norm", "i8"),
    refused("rms_norm", "u8"),
    refused("rms_norm", "i16"),
    refused("rms_norm", "u16"),
    refused("rms_norm", "i32"),
    refused("rms_norm", "u32"),
    refused("rms_norm", "u64"),
    refused("cross_entropy", "bool"),
    refused("cross_entropy", "i64"),
    refused("cross_entropy", "i8"),
    refused("cross_entropy", "u8"),
    refused("cross_entropy", "i16"),
    refused("cross_entropy", "u16"),
    refused("cross_entropy", "i32"),
    refused("cross_entropy", "u32"),
    refused("cross_entropy", "u64"),
    refused("cross_entropy", "c64"),
    refused("cross_entropy", "c128"),
    refused("scaled_dot_product_attention", "bool"),
    refused("scaled_dot_product_attention", "i64"),
    refused("scaled_dot_product_attention", "i8"),
    refused("scaled_dot_product_attention", "u8"),
    refused("scaled_dot_product_attention", "i16"),
    refused("scaled_dot_product_attention", "u16"),
    refused("scaled_dot_product_attention", "i32"),
    refused("scaled_dot_product_attention", "u32"),
    refused("scaled_dot_product_attention", "u64"),
    refused("scaled_dot_product_attention", "c64"),
    refused("scaled_dot_product_attention", "c128"),
    refused("conv1d", "bool"),
    refused("conv1d", "u16"),
    refused("conv1d", "u32"),
    refused("conv1d", "u64"),
    refused("conv2d", "bool"),
    refused("conv2d", "u16"),
    refused("conv2d", "u32"),
    refused("conv2d", "u64"),
];

/// Structural, indexing, construction, cast and copy refusals observed by the
/// `libtorch_acceptance_structural` probe over its 43 operations (`copy`, joins, views, indexing,
/// masks, `where_cond`, `fill`, typed `arange`, the fixed-dtype constructors and 15 cast targets)
/// and the 15 dtypes LibTorch represents. S17.64 extends the probe source to 45 operations with
/// typed `ones`/`full`. S17.65 adds five allocation/like overloads in the probe source;
/// execution of both extensions is deferred to final verification and is not an observed claim.
/// Rules as for `ELEMENTWISE_REFUSALS`. The only forward
/// refusals beyond `LIBTORCH_GAPS` name an index dtype: `<operation>_index_dtype` rows read the dtype
/// of the index operand of `gather`, `index_select`, `scatter` and `scatter_add` over an F32 value
/// (ATen accepts int32 and int64 alone: `ScatterGatherChecks.h`, `TensorAdvancedIndexing.cpp`; the
/// shim restates that check before ATen runs). Every value dtype answers every structural,
/// construction and cast probe except the `masked_*` pairs `LIBTORCH_GAPS` holds (`u16`, `u32`,
/// `u64`), and no backward pass of a float or complex operand is refused. Construction probes
/// also cover the exact typed linspace, uniform and normal overloads: linspace refuses Bool
/// and wide unsigned outputs, and both samplers refuse Bool and integer outputs. Complex
/// outputs answer all three constructors and must not be recorded as refusals.
pub(crate) const STRUCTURAL_REFUSALS: &[Refusal] = &[
    refused("gather_index_dtype", "bool"),
    refused("gather_index_dtype", "i8"),
    refused("gather_index_dtype", "u8"),
    refused("gather_index_dtype", "i16"),
    refused("gather_index_dtype", "u16"),
    refused("gather_index_dtype", "u32"),
    refused("gather_index_dtype", "u64"),
    refused("gather_index_dtype", "f16"),
    refused("gather_index_dtype", "bf16"),
    refused("gather_index_dtype", "f32"),
    refused("gather_index_dtype", "f64"),
    refused("gather_index_dtype", "c64"),
    refused("gather_index_dtype", "c128"),
    refused("index_select_index_dtype", "bool"),
    refused("index_select_index_dtype", "i8"),
    refused("index_select_index_dtype", "u8"),
    refused("index_select_index_dtype", "i16"),
    refused("index_select_index_dtype", "u16"),
    refused("index_select_index_dtype", "u32"),
    refused("index_select_index_dtype", "u64"),
    refused("index_select_index_dtype", "f16"),
    refused("index_select_index_dtype", "bf16"),
    refused("index_select_index_dtype", "f32"),
    refused("index_select_index_dtype", "f64"),
    refused("index_select_index_dtype", "c64"),
    refused("index_select_index_dtype", "c128"),
    refused("scatter_index_dtype", "bool"),
    refused("scatter_index_dtype", "i8"),
    refused("scatter_index_dtype", "u8"),
    refused("scatter_index_dtype", "i16"),
    refused("scatter_index_dtype", "u16"),
    refused("scatter_index_dtype", "u32"),
    refused("scatter_index_dtype", "u64"),
    refused("scatter_index_dtype", "f16"),
    refused("scatter_index_dtype", "bf16"),
    refused("scatter_index_dtype", "f32"),
    refused("scatter_index_dtype", "f64"),
    refused("scatter_index_dtype", "c64"),
    refused("scatter_index_dtype", "c128"),
    refused("scatter_add_index_dtype", "bool"),
    refused("scatter_add_index_dtype", "i8"),
    refused("scatter_add_index_dtype", "u8"),
    refused("scatter_add_index_dtype", "i16"),
    refused("scatter_add_index_dtype", "u16"),
    refused("scatter_add_index_dtype", "u32"),
    refused("scatter_add_index_dtype", "u64"),
    refused("scatter_add_index_dtype", "f16"),
    refused("scatter_add_index_dtype", "bf16"),
    refused("scatter_add_index_dtype", "f32"),
    refused("scatter_add_index_dtype", "f64"),
    refused("scatter_add_index_dtype", "c64"),
    refused("scatter_add_index_dtype", "c128"),
    refused("arange", "bool"),
    refused("arange", "u16"),
    refused("arange", "u32"),
    refused("arange", "u64"),
    refused("arange", "c64"),
    refused("arange", "c128"),
    refused("linspace", "bool"),
    refused("linspace", "u16"),
    refused("linspace", "u32"),
    refused("linspace", "u64"),
    refused("uniform", "bool"),
    refused("uniform", "i8"),
    refused("uniform", "u8"),
    refused("uniform", "i16"),
    refused("uniform", "u16"),
    refused("uniform", "i32"),
    refused("uniform", "u32"),
    refused("uniform", "i64"),
    refused("uniform", "u64"),
    refused("normal", "bool"),
    refused("normal", "i8"),
    refused("normal", "u8"),
    refused("normal", "i16"),
    refused("normal", "u16"),
    refused("normal", "i32"),
    refused("normal", "u32"),
    refused("normal", "i64"),
    refused("normal", "u64"),
    refused("randint", "c64"),
    refused("randint", "c128"),
    refused("randperm", "bool"),
    refused("randperm", "u16"),
    refused("randperm", "u32"),
    refused("randperm", "u64"),
    refused("randperm", "c64"),
    refused("randperm", "c128"),
];

/// Whether the output of `operation` can carry a gradient: the index and mask reductions answer
/// `i64` and `bool`, which PyTorch's autograd never differentiates, and a constructor has no
/// operand to differentiate with respect to.
pub(crate) fn output_has_gradient(operation: &str) -> bool {
    !matches!(
        operation,
        "argmin"
            | "argmax"
            | "all"
            | "any"
            | "empty"
            | "empty_like"
            | "zeros_like"
            | "ones_like"
            | "full_like"
            | "ones"
            | "full"
            | "arange"
            | "linspace"
            | "uniform"
            | "normal"
            | "randint"
            | "randperm"
    )
}

/// Whether PyTorch lets a tensor of `dtype` require a gradient ("Only Tensors of floating point
/// and complex dtype can require gradients"); every other dtype refuses a backward pass.
pub(crate) fn can_require_grad(dtype: &str) -> bool {
    matches!(dtype, "f16" | "bf16" | "f32" | "f64" | "c64" | "c128")
}

/// Whether LibTorch 2.14 refuses `operation` on `dtype`, in the forward pass or, when `backward`,
/// in the seeded backward pass. I128 and U128 have no LibTorch scalar type, so every pair of them
/// is refused. A refused forward pass implies a refused backward pass, and a dtype that cannot
/// require a gradient refuses backward by rule.
pub(crate) fn libtorch_refuses(operation: &str, dtype: &str, backward: bool) -> bool {
    if matches!(
        operation,
        "add_scalar"
            | "sub_scalar"
            | "mul_scalar"
            | "div_scalar"
            | "remainder_scalar"
            | "fmod_scalar"
    ) {
        // This aggregate cell includes the floating Scalar class. Class-specific callers
        // also account for the integer dispatch domain through `libtorch_scalar_refuses`.
        return crate::contract::libtorch_scalar_refuses(
            operation,
            (dtype, train_station::ScalarRhs::F64(0)),
            backward,
        );
    }

    let same_pair = |refusal: &&Refusal| refusal.operation == operation && refusal.dtype == dtype;
    let tables = [
        ELEMENTWISE_REFUSALS,
        REDUCTION_REFUSALS,
        STRUCTURAL_REFUSALS,
    ];

    if !libtorch_answers(operation, dtype)
        || tables
            .iter()
            .flat_map(|table| table.iter())
            .filter(same_pair)
            .any(|refusal| refusal.forward)
    {
        return true;
    }

    backward
        && (!can_require_grad(dtype)
            || tables
                .iter()
                .flat_map(|table| table.iter())
                .filter(same_pair)
                .any(|refusal| refusal.backward))
}
