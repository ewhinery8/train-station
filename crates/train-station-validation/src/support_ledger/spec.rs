//! Hand-written, independently reviewed specification of the release composition matrix.
//!
//! Nothing here is derived from the shipping ledger or the catalog. The generator
//! checks this specification against both, so a primitive that the specification
//! requires and the implementation lacks is reported, never silently dropped.

use crate::support_ledger::grid::Mode;

pub use crate::support_ledger::spec_rows::COMPOSITION_ROWS;

/// One required cell of a primitive. Every cell is on the CPU device.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Need {
    pub dtype: &'static str,
    pub mode: Mode,
}

/// Where the evidence for a primitive lives.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PrimitiveKind {
    /// A registered catalog operation: must be registered and have ledger cells.
    Operation,
    /// A view or composite recorded only in the ledger (no catalog operation).
    LedgerOnly,
    /// A public Tensor API that is not an operation: evidence files must exist.
    Api,
}

impl PrimitiveKind {
    /// The stable name of the kind.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Operation => "operation",
            Self::LedgerOnly => "ledger_only",
            Self::Api => "api",
        }
    }
}

/// A building block named by a composition row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Primitive {
    pub name: &'static str,
    pub kind: PrimitiveKind,
    pub required: bool,
    pub needs: &'static [Need],
    pub evidence: &'static [&'static str],
    pub note: &'static str,
}

/// One row of the required composition matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompositionRow {
    pub number: u8,
    pub name: &'static str,
    pub steps: &'static str,
    pub primitives: &'static [Primitive],
    pub recipes: &'static [&'static str],
    pub tests: &'static [&'static str],
}

/// Required versus optional tier of a dtype.
#[derive(Clone, Copy, Debug)]
pub struct DtypeTier {
    pub name: &'static str,
    pub required: bool,
    pub steps: &'static str,
}

/// Dtype grouping outside the required F32/Bool/I64 composition workflow.
/// Per-operation CPU parity still applies; coverage is generated from the grid.
#[derive(Clone, Copy, Debug)]
pub struct OptionalTier {
    pub name: &'static str,
    pub dtypes: &'static [&'static str],
    pub steps: &'static str,
    pub statement: &'static str,
}

/// A device and its tier.
#[derive(Clone, Copy, Debug)]
pub struct DeviceTier {
    pub name: &'static str,
    pub required: bool,
    pub statement: &'static str,
}

pub(super) const fn need(dtype: &'static str, mode: Mode) -> Need {
    Need { dtype, mode }
}

pub(super) const F32_FORWARD: Need = need("f32", Mode::Forward);
pub(super) const F32_VJP: Need = need("f32", Mode::Vjp);
pub(super) const I64_FORWARD: Need = need("i64", Mode::Forward);
pub(super) const BOOL_FORWARD: Need = need("bool", Mode::Forward);

/// F32 forward and VJP.
pub(super) const FG: &[Need] = &[F32_FORWARD, F32_VJP];
/// F32 forward only.
pub(super) const F32_ONLY: &[Need] = &[F32_FORWARD];
/// I64 forward only.
pub(super) const I64_ONLY: &[Need] = &[I64_FORWARD];
/// Bool forward only.
pub(super) const BOOL_ONLY: &[Need] = &[BOOL_FORWARD];
/// F32 forward, F32 VJP and exact I64 forward (an indexed or structural op).
pub(super) const FGI: &[Need] = &[F32_FORWARD, F32_VJP, I64_FORWARD];
/// F32 and I64 forward (comparisons used by masks).
pub(super) const FI: &[Need] = &[F32_FORWARD, I64_FORWARD];

pub(super) const fn op(name: &'static str, needs: &'static [Need]) -> Primitive {
    Primitive {
        name,
        kind: PrimitiveKind::Operation,
        required: true,
        needs,
        evidence: &[],
        note: "",
    }
}

/// A required operation whose extra evidence lives outside the shipping ledger.
pub(super) const fn op_noted(
    name: &'static str,
    needs: &'static [Need],
    (evidence, note): (&'static [&'static str], &'static str),
) -> Primitive {
    Primitive {
        name,
        kind: PrimitiveKind::Operation,
        required: true,
        needs,
        evidence,
        note,
    }
}

pub(super) const fn alternative(
    name: &'static str,
    needs: &'static [Need],
    note: &'static str,
) -> Primitive {
    Primitive {
        name,
        kind: PrimitiveKind::Operation,
        required: false,
        needs,
        evidence: &[],
        note,
    }
}

pub(super) const fn view(name: &'static str, needs: &'static [Need]) -> Primitive {
    Primitive {
        name,
        kind: PrimitiveKind::LedgerOnly,
        required: true,
        needs,
        evidence: &[],
        note: "view recorded only in the ledger",
    }
}

pub(super) const fn api(
    name: &'static str,
    evidence: &'static [&'static str],
    note: &'static str,
) -> Primitive {
    Primitive {
        name,
        kind: PrimitiveKind::Api,
        required: true,
        needs: &[],
        evidence,
        note,
    }
}

/// Join matrices own forward, seeded VJP and transpose ISA/team obligations; the dedicated
/// LibTorch integration test remains additional evidence. Runtime acceptance is deferred.
pub(super) const COMPOSE_VIEWS_TEST: &[&str] =
    &["crates/train-station-validation/tests/compose_views.rs"];
pub(super) const CONCATENATE_NOTE: &str = "F32 and typed join source includes exact output/VJP oracles, transpose tails and ISA/team invariance (compose_matrix, cases/join_typed, oracle/invariance/copy_tiles); implementation is lint-checked, runtime acceptance and published ledger generation are deferred; tests/compose_views.rs is additional LibTorch evidence";

pub(super) const SHAPE_API: &[&str] = &[
    "crates/train-station-examples/tests/blocks.rs",
    "crates/train-station-examples/tests/attention_embedding.rs",
];
pub(super) const GRAD_API: &[&str] = &[
    "crates/train-station-examples/tests/gradtrack.rs",
    "crates/train-station-examples/tests/training.rs",
];

/// Every catalog dtype with its tier. A catalog dtype missing here is reported.
pub const DTYPE_TIERS: &[DtypeTier] = &[
    DtypeTier {
        name: "f32",
        required: true,
        steps: "dense training dtype",
    },
    DtypeTier {
        name: "bool",
        required: true,
        steps: "39, masks",
    },
    DtypeTier {
        name: "i64",
        required: true,
        steps: "39, exact indices",
    },
    DtypeTier {
        name: "f64",
        required: false,
        steps: "38",
    },
    DtypeTier {
        name: "f16",
        required: false,
        steps: "40",
    },
    DtypeTier {
        name: "bf16",
        required: false,
        steps: "40",
    },
    DtypeTier {
        name: "c64",
        required: false,
        steps: "41",
    },
    DtypeTier {
        name: "c128",
        required: false,
        steps: "41",
    },
    DtypeTier {
        name: "i8",
        required: false,
        steps: "39",
    },
    DtypeTier {
        name: "u8",
        required: false,
        steps: "39",
    },
    DtypeTier {
        name: "i16",
        required: false,
        steps: "39",
    },
    DtypeTier {
        name: "u16",
        required: false,
        steps: "39",
    },
    DtypeTier {
        name: "i32",
        required: false,
        steps: "39",
    },
    DtypeTier {
        name: "u32",
        required: false,
        steps: "39",
    },
    DtypeTier {
        name: "u64",
        required: false,
        steps: "39",
    },
    DtypeTier {
        name: "i128",
        required: false,
        steps: "39",
    },
    DtypeTier {
        name: "u128",
        required: false,
        steps: "39",
    },
];

/// Devices known to the release contract. `cuda` is not in the core catalog.
pub const DEVICE_TIERS: &[DeviceTier] = &[
    DeviceTier {
        name: "cpu",
        required: true,
        statement: "Host execution; the validated release tier.",
    },
    DeviceTier {
        name: "cuda",
        required: false,
        statement: "Optional core cuda feature (steps 58/74): F32 equal-shape contiguous \
                    add/mul and live-strided rank-2 matmul, with their supported seeded VJPs; \
                    historical runtime evidence is scoped to one Linux x86-64/WSL2 RTX 5080 \
                    Laptop GPU, not every target or current build. All six ledger cells remain \
                    hardware-deferred. Optional generation/graph replay accepts only nonempty \
                    strict linear add/mul chains of one to eight nodes over at most four \
                    equal-shape contiguous F32 operands of one context; tracked calls use the \
                    ordinary composition. Broadcast add/mul, batched/vector matmul, other \
                    operations and non-F32 kernels are unsupported; no silent CPU fallback. \
                    Multi-GPU peer evidence is \
                    hardware-deferred (hardware-validation backlog item HW-13: peer copies, \
                    device loss and machine code; \
                    CUDA convolution and non-F32 dtypes are future domains). \
                    This is not complete GPU training support and no cell here is a pass.",
    },
];

/// Operations that the optional CUDA provider registers in `crates/train-station/src/cuda/kernels.rs`
/// F32 only. A test pins this list to that source, so a provider change fails here.
pub const CUDA_OPERATIONS: &[&str] = &["add", "mul", "matmul"];

/// Operation and dtype pairs whose autograd-recording call is refused where the registry still
/// declares a derivative rule: LibTorch 2.14 does not support automatic differentiation for the
/// complex `silu` output, and the library refuses it with `ErrorKind::Gradient` before any work
/// (a test runs the real call per entry). The forward cell is validated; the VJP cell is shown as
/// unsupported rather than declared.
/// S17.21 retains this probe-backed exception (`libtorch_acceptance_elementwise` and
/// `contract::libtorch_refusals::ELEMENTWISE_REFUSALS`) beside the 54 supported unary B cells.
pub const NO_VJP_CELLS: &[(&str, &[&str])] = &[("silu", &["c64", "c128"])];

/// Registered operations that are one representation of another family, not a PyTorch operation:
/// the F32/F64 copies and casts are covered by the `copy_host` and `cast` families, so the
/// per-operation parity rule skips them.
pub const NO_ATEN_COUNTERPART: &[&str] =
    &["copy_f32", "copy_f64", "cast_f32_to_f64", "cast_f64_to_f32"];

/// Operations whose registry dtype set is not their output dtype set. A constructor takes no
/// tensor input, so its domain is `Any` and the output dtype is an attribute; a heterogeneous
/// operation (`cross_entropy`, `scaled_dot_product_attention`) declares the dtype of every
/// operand, so the set also holds an operand dtype that is never a primary output.
/// Each entry lists the output dtypes the
/// operation produces, which the catalog cannot say. A catalog dtype outside the list is
/// refused at the call or is only an operand, so its cell is unsupported rather than declared
/// (a test runs the real call per dtype).
/// Eager constants and S17.65 allocation/like helpers are absent here: no registry input domain.
/// Their ledger-only families cover all 17 explicit output dtypes, forward only; like outputs
/// are contiguous under the S17.00e layout DIV, and empty payloads are checked after overwrite.
pub const OUTPUT_DOMAINS: &[(&str, &[&str])] = &[
    (
        "arange",
        &[
            "f32", "i64", "f64", "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128", "u128",
            "f16", "bf16",
        ],
    ),
    // F64 scalar parameters retain their precision; typed constructors select the output dtype.
    (
        "linspace",
        &[
            "f32", "f64", "f16", "bf16", "i8", "u8", "i16", "i32", "i64", "c64", "c128",
        ],
    ),
    ("uniform", &["f32", "f64", "f16", "bf16", "c64", "c128"]),
    ("normal", &["f32", "f64", "f16", "bf16", "c64", "c128"]),
    // `randint_with` samples Bool, every built-in integer and the four real floats; the default
    // `randint` keeps I64. Bounds keep I64 precision and must be exact in the output dtype.
    // Complex outputs are refused with a dtype error.
    (
        "randint",
        &[
            "bool", "i64", "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128", "u128", "f32",
            "f64", "f16", "bf16",
        ],
    ),
    // `randperm_with` writes the dtypes ATen `randperm` dispatches, including real floats.
    // The default `randperm` keeps I64. Bool, the wide unsigned integers and complex are refused.
    (
        "randperm",
        &["i64", "i32", "i8", "u8", "i16", "f32", "f64", "f16", "bf16"],
    ),
    // Class-index losses preserve real floating logits; half statistics remain F32 and F64
    // statistics remain F64. The I64 catalog dtype is the target operand, not an output.
    ("cross_entropy", &["f32", "f64", "f16", "bf16"]),
    // Attention composes typed contractions and safe softmax for F64/F16/BF16; Bool is
    // only a mask operand. Half intermediates and saved probabilities remain F32.
    // S17.55 adds dropout_p and enable_gqa on that composed path. dropout_p 0 with
    // grouped query off keeps the packed F32 kernel. Positive dropout replays this
    // repository's uniform recipe, not LibTorch's generator.
    (
        "scaled_dot_product_attention",
        &["f32", "f64", "f16", "bf16"],
    ),
];

/// Dtype groupings under D1's per-operation CPU rule. Coverage lists come from the grid.
pub const OPTIONAL_TIERS: &[OptionalTier] = &[
    OptionalTier {
        name: "f64",
        dtypes: &["f64"],
        steps: "38",
        statement: "D1 requires the PyTorch 2.14 CPU F64 set per shipped operation, including \
                    defined VJPs. The coverage lists below come from the grid; a supported \
                    cell is an obligation, not an executed pass or a complete training claim.",
    },
    OptionalTier {
        name: "half",
        dtypes: &["f16", "bf16"],
        steps: "40",
        statement: "D1 requires the PyTorch 2.14 CPU F16/BF16 set per shipped operation, including \
                    defined VJPs. The coverage lists below come from the grid. Mixed precision \
                    uses explicit casts and dtype options; no autocast or gradient scaler exists. \
                    A supported cell is an obligation, not an executed pass.",
    },
    OptionalTier {
        name: "complex",
        dtypes: &["c64", "c128"],
        steps: "41",
        statement: "D1 requires the PyTorch 2.14 CPU C64/C128 set per shipped operation, including \
                    defined VJPs. The coverage lists below come from the grid; a supported \
                    cell is an obligation, not an executed pass or a complete training claim.",
    },
    OptionalTier {
        name: "wide_integers",
        dtypes: &[
            "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128", "u128",
        ],
        steps: "39",
        statement: "D1 requires the PyTorch 2.14 CPU integer set per shipped operation; wider \
                    workspace integers remain supersets. Coverage comes from the grid, \
                    not a fixed step-39 subset; integers carry no VJP. A supported cell \
                    is an obligation, not an executed pass.",
    },
];

/// Operations that exist only to support another operation and have no ledger family of
/// their own: `(registered name, operation whose rows cover it)`.
pub const INTERNAL_OPERATIONS: &[(&str, &str)] = &[
    // The `dtype=` argument operations of S17.33. Their obligations are the ledger-only
    // `<operation>_with_dtype` families, so the default-dtype cells of the covering operation
    // keep their evidence and status.
    ("sum_dtype", "sum_dims"),
    ("mean_dtype", "mean"),
    ("product_dtype", "product"),
    ("cumsum_dtype", "cumsum"),
    ("cumprod_dtype", "cumprod"),
    ("norm_dtype", "norm"),
    ("softmax_dtype", "softmax"),
    ("log_softmax_dtype", "log_softmax"),
    ("attention_safe_softmax", "scaled_dot_product_attention"),
    ("attention_mask_scores", "scaled_dot_product_attention"),
    ("attention_value_product", "scaled_dot_product_attention"),
    ("complex_adjoint", "mul"),
    ("pow_tangents", "pow"),
    ("pow_complex_adjoint", "pow"),
    ("fmod_cotangent", "fmod"),
    // All four ISA registrations publish the same split normalizer used by tracked
    // log-softmax; the public family and compact-output core tests cover this owner.
    ("log_softmax_statistics", "log_softmax"),
    (
        "scaled_dot_product_attention_empty",
        "scaled_dot_product_attention",
    ),
    ("conv1d_adjoint", "conv1d"),
    ("conv2d_adjoint", "conv2d"),
];

/// Ledger family names that differ from the registered operation's name.
pub const FAMILY_ALIASES: &[(&str, &str)] = &[("copy", "copy_f32"), ("copy_public", "copy_host")];
