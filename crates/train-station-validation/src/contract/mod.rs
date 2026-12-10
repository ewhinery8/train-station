//! Versioned operation contracts, cases, and catalog assembly.

mod arange_typed;
mod catalog;
mod compose;
pub(crate) mod construction;
pub use catalog::{
    EmptyLikeValidation, EmptyValidation, FullLikeValidation, OnesLikeValidation,
    ZerosLikeValidation,
};
mod conv;
mod fused_training;
mod gather_mask;
mod graph_probe;
mod int;
mod int_arith;
mod int_extrema;
mod int_promote;
mod int_reduce;
pub(crate) mod libtorch_gaps;
mod scalar_rhs;
// The tables are read by the probe tests until the ledger rule (S17.05) consumes them.
#[cfg_attr(not(all(test, feature = "libtorch-reference")), allow(dead_code))]
pub(crate) mod libtorch_refusals;
mod operation;
mod predicates;
mod scatter;
mod training_primitives;
mod view_probe;

pub(crate) use arange_typed::is_typed_arange;
pub use arange_typed::{ArangeTypedValidation, RangeKind, RangePlacement, TypedArange};
pub use catalog::{
    AbsF64Validation, AbsValidation, AcosF64Validation, AcosValidation, AcoshF64Validation,
    AcoshValidation, AddF64Validation, AddValidation, AddcdivValidation, AddcmulValidation,
    AllValidation, AnyValidation, ArgMaxValidation, ArgMinValidation, AsinF64Validation,
    AsinValidation, AsinhF64Validation, AsinhValidation, Atan2F64Validation, Atan2Validation,
    AtanF64Validation, AtanValidation, AtanhF64Validation, AtanhValidation, BmmF64Validation,
    BmmIntValidation, BmmValidation, CastF32ToF64Validation, CastF64ToF32Validation,
    ClampF64Validation, ClampValidation, CopyF64Validation, CopyValidation, CosF64Validation,
    CosValidation, CoshF64Validation, CoshValidation, CumProdBf16Validation, CumProdF16Validation,
    CumProdF64Validation, CumProdIntValidation, CumProdValidation, CumSumBf16Validation,
    CumSumF16Validation, CumSumF64Validation, CumSumIntValidation, CumSumValidation,
    DivF64Validation, DivFloorValidation, DivValidation, ErfF64Validation, ErfValidation,
    ErfcF64Validation, ErfcValidation, Exp2F64Validation, Exp2Validation, ExpF64Validation,
    ExpValidation, Expm1F64Validation, Expm1Validation, FillTypedValidation, FillValidation,
    FmodValidation, FullTypedValidation, GeluF64Validation, GeluValidation, LeakyReluF64Validation,
    LeakyReluValidation, LerpValidation, LinearF64Validation, LinearIntValidation,
    LinearValidation, Log1pF64Validation, Log1pValidation, Log2F64Validation, Log2Validation,
    Log10F64Validation, Log10Validation, LogAddExpF64Validation, LogAddExpValidation,
    LogF64Validation, LogSoftmaxF64Validation, LogSoftmaxValidation, LogSumExpAttributes,
    LogSumExpF64Validation, LogSumExpValidation, LogValidation, MatmulF64Validation,
    MatmulIntValidation, MatmulValidation, MaxValidation, MaximumF64Validation, MaximumValidation,
    MeanValidation, MinValidation, MinimumF64Validation, MinimumValidation, MulF64Validation,
    MulValidation, NegF64Validation, NegValidation, NormF64Validation, NormValidation,
    OnesTypedValidation, PowF64Validation, PowScalarF64Validation, PowScalarValidation,
    PowValidation, ProductValidation, ReciprocalF64Validation, ReciprocalValidation,
    ReluF64Validation, ReluValidation, RemainderValidation, RsqrtF64Validation, RsqrtValidation,
    SigmoidF64Validation, SigmoidValidation, SignF64Validation, SignValidation, SiluF64Validation,
    SiluValidation, SinF64Validation, SinValidation, SinhF64Validation, SinhValidation,
    SoftmaxF64Validation, SoftmaxValidation, SqrtF64Validation, SqrtValidation,
    SquareF64Validation, SquareValidation, StdF64Validation, StdValidation, SubF64Validation,
    SubValidation, SumDimsValidation, SumF64Validation, SumValidation, TanF64Validation,
    TanValidation, TanhF64Validation, TanhValidation, TypedConstant, ValidationCatalog,
    VarF64Validation, VarValidation, WhereCondValidation,
};
pub use catalog::{MaxAllValidation, MaxDimValidation, MinAllValidation, MinDimValidation};
pub use compose::{
    CompactValidation, ConcatenateValidation, IndexValidation, IndexWords, SelectValidation,
    SelectWords, SetIndexValidation, StackValidation, UnfoldValidation, UnfoldWords,
};
pub use construction::{
    ArangeValidation, ConstructionWords, LinspaceValidation, NormalValidation, RandintValidation,
    RandpermValidation, UniformValidation,
};
pub use conv::{Conv1dValidation, Conv2dValidation, ConvWords};
pub use fused_training::{
    AttentionF64Validation, AttentionValidation, AttentionWords, CrossEntropyF64Validation,
    CrossEntropyValidation, CrossEntropyWords, LayerNormF64Validation, LayerNormValidation,
    NormalizationWords, RmsNormF64Validation, RmsNormValidation,
};
pub use gather_mask::{
    GatherValidation, IndexSelectValidation, MaskedFillValidation, MaskedSelectValidation,
};
pub use graph_probe::{GraphProbeValidation, GraphWords};
pub(crate) use graph_probe::{
    PreparedFunctional, PreparedPractical, leaf_lifecycle, validate_functional_recipe,
};
pub use int::{
    CastIntValidation, CastWords, ClampIntValidation, ContiguousHostValidation, CopyHostValidation,
    PromoteIntValidation,
};
pub use int_arith::{
    AbsIntValidation, AddIntValidation, BitwiseAndIntValidation, BitwiseNotIntValidation,
    BitwiseOrIntValidation, BitwiseXorIntValidation, CausalMaskValidation, DivFloorIntValidation,
    DivIntValidation, DivTruncIntValidation, DivTruncValidation, EqIntValidation,
    FmodIntValidation, GeIntValidation, GtIntValidation, IsFiniteIntValidation, IsInfIntValidation,
    IsNanIntValidation, LeIntValidation, LtIntValidation, MaskOutput, MaximumIntValidation,
    MinimumIntValidation, MulIntValidation, NeIntValidation, NegIntValidation, PowIntValidation,
    PowScalarIntValidation, ReciprocalIntValidation, ReluIntValidation, RemainderIntValidation,
    ShiftLeftIntValidation, ShiftRightIntValidation, SignIntValidation, SquareIntValidation,
    SubIntValidation,
};
pub use int_extrema::{
    ArgMaxIntValidation, ArgMinIntValidation, MaxIntValidation, MinIntValidation,
};
pub use int_promote::{
    AcosIntValidation, AcoshIntValidation, AsinIntValidation, AsinhIntValidation,
    Atan2IntValidation, AtanIntValidation, AtanhIntValidation, CosIntValidation, CoshIntValidation,
    ErfIntValidation, ErfcIntValidation, Exp2IntValidation, ExpIntValidation, Expm1IntValidation,
    Log1pIntValidation, Log2IntValidation, Log10IntValidation, LogAddExpIntValidation,
    LogIntValidation, RsqrtIntValidation, SigmoidIntValidation, SinIntValidation,
    SinhIntValidation, SqrtIntValidation, TanIntValidation, TanhIntValidation,
};
pub use int_reduce::{
    LogSumExpIntValidation, MeanIntValidation, ProductIntValidation, SumDimsIntValidation,
    SumIntValidation,
};
pub use operation::{OperationContract, ValidationOperation};
pub(crate) use operation::{arity, operation_error, single_output};
pub use predicates::{
    EqValidation, GeValidation, GtValidation, IsFiniteValidation, IsInfValidation, IsNanValidation,
    LeValidation, LogicalAndValidation, LogicalNotValidation, LogicalOrValidation, LtValidation,
    NeValidation,
};
pub(crate) use scalar_rhs::libtorch_scalar_refuses;
pub use scalar_rhs::{
    AddScalarValidation, DivScalarValidation, FmodScalarValidation, MulScalarValidation,
    RemainderScalarValidation, SubScalarValidation,
};
pub use scatter::{MaskedScatterValidation, ScatterAddValidation, ScatterValidation};
pub(crate) use training_primitives::PreparedTrainingPrimitives;
pub use training_primitives::{
    AttentionPrimitives, CrossEntropyPrimitives, LayerNormPrimitives, RmsNormPrimitives,
};
pub use view_probe::{ViewProbeValidation, ViewWords};

use operation::{CPU, F32};
