//! Catalog installer and F32 seed adapters. Bool comparisons and logicals live in `predicates`.

mod activations;
mod allocation;
pub use allocation::{
    EmptyLikeValidation, EmptyValidation, FullLikeValidation, OnesLikeValidation,
    ZerosLikeValidation,
};
mod arithmetic;
mod f64;
mod linear_algebra;
mod mutation;
mod pointwise;
mod reductions;
mod registry;
mod scan;
mod softmax;
mod unary;

pub use activations::{
    ClampValidation, GeluValidation, LeakyReluValidation, SoftmaxValidation, WhereCondValidation,
};
pub use arithmetic::{
    AddValidation, DivValidation, FmodValidation, MulValidation, PowScalarValidation,
    PowValidation, RemainderValidation, SquareValidation, SubValidation,
};
pub use f64::{
    AbsF64Validation, AcosF64Validation, AcoshF64Validation, AddF64Validation, AsinF64Validation,
    AsinhF64Validation, Atan2F64Validation, AtanF64Validation, AtanhF64Validation,
    CastF32ToF64Validation, CastF64ToF32Validation, ClampF64Validation, CopyF64Validation,
    CosF64Validation, CoshF64Validation, DivF64Validation, ErfF64Validation, ErfcF64Validation,
    Exp2F64Validation, ExpF64Validation, Expm1F64Validation, GeluF64Validation,
    LeakyReluF64Validation, Log1pF64Validation, Log2F64Validation, Log10F64Validation,
    LogAddExpF64Validation, LogF64Validation, LogSumExpF64Validation, MatmulF64Validation,
    MaximumF64Validation, MinimumF64Validation, MulF64Validation, NegF64Validation,
    NormF64Validation, PowF64Validation, PowScalarF64Validation, ReciprocalF64Validation,
    ReluF64Validation, RsqrtF64Validation, SigmoidF64Validation, SignF64Validation,
    SiluF64Validation, SinF64Validation, SinhF64Validation, SqrtF64Validation, SquareF64Validation,
    StdF64Validation, SubF64Validation, SumF64Validation, TanF64Validation, TanhF64Validation,
    VarF64Validation,
};
pub use linear_algebra::{
    BmmF64Validation, BmmIntValidation, BmmValidation, LinearF64Validation, LinearIntValidation,
    LinearValidation, MatmulIntValidation, MatmulValidation,
};
pub use mutation::{
    AddcdivValidation, AddcmulValidation, CopyValidation, FillTypedValidation, FillValidation,
    FullTypedValidation, LerpValidation, OnesTypedValidation, TypedConstant,
};
pub use pointwise::{
    Atan2Validation, DivFloorValidation, LogAddExpValidation, MaximumValidation, MinimumValidation,
};
pub use reductions::{
    AllValidation, AnyValidation, ArgMaxValidation, ArgMinValidation, CumProdValidation,
    CumSumValidation, LogSoftmaxValidation, LogSumExpAttributes, LogSumExpValidation,
    MaxAllValidation, MaxDimValidation, MaxValidation, MeanValidation, MinAllValidation,
    MinDimValidation, MinValidation, NormValidation, ProductValidation, StdValidation,
    SumDimsValidation, SumValidation, VarValidation,
};
pub use registry::ValidationCatalog;
pub use scan::{
    CumProdBf16Validation, CumProdF16Validation, CumProdF64Validation, CumProdIntValidation,
    CumSumBf16Validation, CumSumF16Validation, CumSumF64Validation, CumSumIntValidation,
};
pub use softmax::{LogSoftmaxF64Validation, SoftmaxF64Validation};
pub use unary::{
    AbsValidation, AcosValidation, AcoshValidation, AsinValidation, AsinhValidation,
    AtanValidation, AtanhValidation, CosValidation, CoshValidation, ErfValidation, ErfcValidation,
    Exp2Validation, ExpValidation, Expm1Validation, Log1pValidation, Log2Validation,
    Log10Validation, LogValidation, NegValidation, ReciprocalValidation, ReluValidation,
    RsqrtValidation, SigmoidValidation, SignValidation, SiluValidation, SinValidation,
    SinhValidation, SqrtValidation, TanValidation, TanhValidation,
};
