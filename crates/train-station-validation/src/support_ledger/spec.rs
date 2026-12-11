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
    pub primitives: &'static [Primitive],
    pub recipes: &'static [&'static str],
    pub tests: &'static [&'static str],
}

/// A catalog dtype. `required` marks the dtypes the composition rows need (F32 with Bool masks
/// and I64 indices); every dtype follows the same per-operation CPU rule.
#[derive(Clone, Copy, Debug)]
pub struct DtypeTier {
    pub name: &'static str,
    pub required: bool,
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

/// Join cases own forward, seeded VJP and transposed ISA/thread checks; the dedicated LibTorch
/// integration test is additional evidence.
pub(super) const COMPOSE_VIEWS_TEST: &[&str] =
    &["crates/train-station-validation/tests/compose_views.rs"];
pub(super) const CONCATENATE_NOTE: &str = "F32 and typed join cases check exact outputs and VJPs, transposed tails and ISA/thread invariance; tests/compose_views.rs adds a LibTorch comparison";

pub(super) const SHAPE_API: &[&str] = &[
    "crates/train-station-examples/tests/blocks.rs",
    "crates/train-station-examples/tests/attention_embedding.rs",
];
pub(super) const GRAD_API: &[&str] = &[
    "crates/train-station-examples/tests/gradtrack.rs",
    "crates/train-station-examples/tests/training.rs",
];

/// Every catalog dtype with its tier, in display order: floating, complex, Bool, then integers.
/// A catalog dtype missing here stops generation.
pub const DTYPE_TIERS: &[DtypeTier] = &[
    DtypeTier {
        name: "f32",
        required: true,
    },
    DtypeTier {
        name: "f64",
        required: false,
    },
    DtypeTier {
        name: "f16",
        required: false,
    },
    DtypeTier {
        name: "bf16",
        required: false,
    },
    DtypeTier {
        name: "c64",
        required: false,
    },
    DtypeTier {
        name: "c128",
        required: false,
    },
    DtypeTier {
        name: "bool",
        required: true,
    },
    DtypeTier {
        name: "i8",
        required: false,
    },
    DtypeTier {
        name: "i16",
        required: false,
    },
    DtypeTier {
        name: "i32",
        required: false,
    },
    DtypeTier {
        name: "i64",
        required: true,
    },
    DtypeTier {
        name: "u8",
        required: false,
    },
    DtypeTier {
        name: "u16",
        required: false,
    },
    DtypeTier {
        name: "u32",
        required: false,
    },
    DtypeTier {
        name: "u64",
        required: false,
    },
    DtypeTier {
        name: "i128",
        required: false,
    },
    DtypeTier {
        name: "u128",
        required: false,
    },
];

/// Devices known to the release contract. `cuda` is not in the core catalog.
pub const DEVICE_TIERS: &[DeviceTier] = &[
    DeviceTier {
        name: "cpu",
        required: true,
        statement: "Host execution: every operation in this ledger.",
    },
    DeviceTier {
        name: "cuda",
        required: false,
        statement: "The optional `cuda` feature runs F32 `add` and `mul` (equal shapes, \
                    contiguous) and rank-2 `matmul` with gradients, and fuses short `add`/`mul` \
                    chains. It is tested on one RTX 5080 Laptop GPU (Linux/WSL2) and the ledger \
                    records no GPU runs, so its cells are marked H. Other operations, dtypes and \
                    layouts are refused on the GPU, never moved to the CPU; multi-GPU work is not \
                    covered.",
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
/// This probe-backed exception (`libtorch_acceptance_elementwise` and
/// `contract::libtorch_refusals::ELEMENTWISE_REFUSALS`) sits beside the 54 supported unary B cells.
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
/// Eager constants and allocation/like helpers are absent here: no registry input domain.
/// Their ledger-only families cover all 17 explicit output dtypes, forward only; like outputs
/// are contiguous under the layout divergence, and empty payloads are checked after overwrite.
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
    // The composed path supports dropout_p and enable_gqa. dropout_p 0 with
    // grouped query off keeps the packed F32 kernel. Positive dropout replays this
    // repository's uniform recipe, not LibTorch's generator.
    (
        "scaled_dot_product_attention",
        &["f32", "f64", "f16", "bf16"],
    ),
];

/// Operations that exist only to support another operation and have no ledger family of
/// their own: `(registered name, operation whose rows cover it)`.
pub const INTERNAL_OPERATIONS: &[(&str, &str)] = &[
    // The `dtype=` argument operations. Their obligations are the ledger-only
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
