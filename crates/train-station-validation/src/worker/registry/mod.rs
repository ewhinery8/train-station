//! Checked typed candidate adapters. Catalog metadata is not executable coverage.

mod candidate_attributes;
use crate::correctness::IterAxisValidation;
pub use candidate_attributes::CandidateAttributes;
use train_station::Tensor;

use crate::contract::{
    AbsF64Validation, AbsValidation, AcosF64Validation, AcosValidation, AcoshF64Validation,
    AcoshValidation, AddF64Validation, AddValidation, AddcdivValidation, AddcmulValidation,
    AllValidation, AnyValidation, ArgMaxValidation, ArgMinValidation, AsinF64Validation,
    AsinValidation, AsinhF64Validation, AsinhValidation, Atan2F64Validation, Atan2Validation,
    AtanF64Validation, AtanValidation, AtanhF64Validation, AtanhValidation, BmmF64Validation,
    BmmValidation, CastF32ToF64Validation, CastF64ToF32Validation, CastIntValidation,
    ClampF64Validation, ClampValidation, CompactValidation, ConcatenateValidation,
    ContiguousHostValidation, CopyF64Validation, CopyValidation, CosF64Validation, CosValidation,
    CoshF64Validation, CoshValidation, CumProdValidation, CumSumValidation, DivF64Validation,
    DivFloorValidation, DivValidation, EqValidation, ErfF64Validation, ErfValidation,
    ErfcF64Validation, ErfcValidation, Exp2F64Validation, Exp2Validation, ExpF64Validation,
    ExpValidation, Expm1F64Validation, Expm1Validation, FillValidation, FmodValidation,
    GatherValidation, GeValidation, GeluF64Validation, GeluValidation, GraphProbeValidation,
    GtValidation, IndexSelectValidation, IndexValidation, IsFiniteValidation, IsInfValidation,
    IsNanValidation, LeValidation, LeakyReluF64Validation, LeakyReluValidation, LerpValidation,
    LinearF64Validation, LinearValidation, Log1pF64Validation, Log1pValidation, Log2F64Validation,
    Log2Validation, Log10F64Validation, Log10Validation, LogAddExpF64Validation,
    LogAddExpValidation, LogF64Validation, LogSoftmaxValidation, LogSumExpValidation,
    LogValidation, LogicalAndValidation, LogicalNotValidation, LogicalOrValidation, LtValidation,
    MaskedFillValidation, MaskedScatterValidation, MaskedSelectValidation, MatmulF64Validation,
    MatmulValidation, MaxValidation, MaximumValidation, MeanValidation, MinValidation,
    MinimumValidation, MulF64Validation, MulValidation, NeValidation, NegF64Validation,
    NegValidation, NormValidation, PowF64Validation, PowScalarF64Validation, PowScalarValidation,
    PowValidation, ProductValidation, PromoteIntValidation, ReciprocalF64Validation,
    ReciprocalValidation, ReluF64Validation, ReluValidation, RemainderValidation,
    RsqrtF64Validation, RsqrtValidation, ScatterAddValidation, ScatterValidation, SelectValidation,
    SetIndexValidation, SigmoidF64Validation, SigmoidValidation, SignF64Validation, SignValidation,
    SiluF64Validation, SiluValidation, SinF64Validation, SinValidation, SinhF64Validation,
    SinhValidation, SoftmaxValidation, SqrtF64Validation, SqrtValidation, SquareF64Validation,
    SquareValidation, StackValidation, StdValidation, SubF64Validation, SubValidation,
    SumDimsValidation, SumF64Validation, SumValidation, TanF64Validation, TanValidation,
    TanhF64Validation, TanhValidation, UnfoldValidation, ValidationOperation, VarValidation,
    ViewProbeValidation, WhereCondValidation,
};
use crate::{OperationContract, ValidationError, ValidationErrorKind};

fn invoke_typed<V: ValidationOperation>(
    attributes: &[u8],
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, ValidationError>
where
    V::Attributes: CandidateAttributes,
{
    let decoded = V::Attributes::decode(attributes)?;
    V::candidate(&decoded, inputs)
}

type CandidateFn = fn(&[u8], &[Tensor]) -> Result<Vec<Tensor>, ValidationError>;

struct CandidateEntry {
    contract: OperationContract,
    invoke: CandidateFn,
    decode: fn(&[u8]) -> Result<(), ValidationError>,
}

/// Name, version, attributes, and imported inputs for one candidate call.
pub struct CandidateCall<'a> {
    pub name: &'a str,
    pub version: &'a str,
    pub attributes: &'a [u8],
    pub inputs: &'a [Tensor],
}

/// Installed typed candidate callables, distinct from V1 metadata catalog rows.
pub struct CandidateRegistry {
    entries: Vec<CandidateEntry>,
}

impl CandidateRegistry {
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn install<V: ValidationOperation>(&mut self) -> Result<(), ValidationError>
    where
        V::Attributes: CandidateAttributes,
    {
        let contract = V::contract();

        if self.entries.iter().any(|entry| {
            entry.contract.name() == contract.name()
                && entry.contract.semantic_version() == contract.semantic_version()
        }) {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "duplicate typed candidate adapter",
            ));
        }

        self.entries.push(CandidateEntry {
            contract,
            invoke: invoke_typed::<V>,
            decode: |bytes| V::Attributes::decode(bytes).map(|_| ()),
        });

        Ok(())
    }

    pub fn seed() -> Result<Self, ValidationError> {
        let mut registry = Self::new();
        registry.install::<AddValidation>()?;
        registry.install::<AddcmulValidation>()?;
        registry.install::<AddcdivValidation>()?;
        registry.install::<LerpValidation>()?;
        registry.install::<MulValidation>()?;
        registry.install::<SubValidation>()?;
        registry.install::<DivValidation>()?;
        registry.install::<PowValidation>()?;
        registry.install::<PowScalarValidation>()?;
        registry.install::<FmodValidation>()?;
        registry.install::<RemainderValidation>()?;
        registry.install::<DivFloorValidation>()?;
        registry.install::<ExpValidation>()?;
        registry.install::<Exp2Validation>()?;
        registry.install::<Expm1Validation>()?;
        registry.install::<LogValidation>()?;
        registry.install::<Log2Validation>()?;
        registry.install::<Log10Validation>()?;
        registry.install::<Log1pValidation>()?;
        registry.install::<SqrtValidation>()?;
        registry.install::<RsqrtValidation>()?;
        registry.install::<ReciprocalValidation>()?;
        registry.install::<AbsValidation>()?;
        registry.install::<NegValidation>()?;
        registry.install::<SignValidation>()?;
        registry.install::<SinValidation>()?;
        registry.install::<CosValidation>()?;
        registry.install::<TanValidation>()?;
        registry.install::<AsinValidation>()?;
        registry.install::<AcosValidation>()?;
        registry.install::<AtanValidation>()?;
        registry.install::<Atan2Validation>()?;
        registry.install::<SinhValidation>()?;
        registry.install::<CoshValidation>()?;
        registry.install::<TanhValidation>()?;
        registry.install::<AsinhValidation>()?;
        registry.install::<AcoshValidation>()?;
        registry.install::<AtanhValidation>()?;
        registry.install::<ErfValidation>()?;
        registry.install::<ErfcValidation>()?;
        registry.install::<ReluValidation>()?;
        registry.install::<LeakyReluValidation>()?;
        registry.install::<SigmoidValidation>()?;
        registry.install::<SiluValidation>()?;
        registry.install::<GeluValidation>()?;
        registry.install::<ClampValidation>()?;
        registry.install::<SoftmaxValidation>()?;
        registry.install::<WhereCondValidation>()?;
        registry.install::<SquareValidation>()?;
        registry.install::<SumValidation>()?;
        registry.install::<SumDimsValidation>()?;
        registry.install::<ProductValidation>()?;
        registry.install::<MeanValidation>()?;
        registry.install::<NormValidation>()?;
        registry.install::<crate::contract::NormF64Validation>()?;
        registry.install::<crate::contract::LogSumExpF64Validation>()?;
        registry.install::<crate::contract::SoftmaxF64Validation>()?;
        registry.install::<crate::contract::LogSoftmaxF64Validation>()?;
        registry.install::<VarValidation>()?;
        registry.install::<crate::contract::VarF64Validation>()?;
        registry.install::<crate::contract::StdF64Validation>()?;
        registry.install::<StdValidation>()?;
        registry.install::<LogSumExpValidation>()?;
        registry.install::<LogSoftmaxValidation>()?;
        registry.install::<CumSumValidation>()?;
        registry.install::<CumProdValidation>()?;
        registry.install::<crate::contract::CumSumF64Validation>()?;
        registry.install::<crate::contract::CumSumF16Validation>()?;
        registry.install::<crate::contract::CumSumBf16Validation>()?;
        registry.install::<crate::contract::CumProdF64Validation>()?;
        registry.install::<crate::contract::CumProdF16Validation>()?;
        registry.install::<crate::contract::CumProdBf16Validation>()?;
        registry.install::<crate::contract::CumSumIntValidation>()?;
        registry.install::<crate::contract::CumProdIntValidation>()?;
        registry.install::<MinValidation>()?;
        registry.install::<MaxValidation>()?;
        registry.install::<ArgMinValidation>()?;
        registry.install::<ArgMaxValidation>()?;
        registry.install::<crate::contract::MinIntValidation>()?;
        registry.install::<crate::contract::MaxIntValidation>()?;
        registry.install::<crate::contract::ArgMinIntValidation>()?;
        registry.install::<crate::contract::ArgMaxIntValidation>()?;
        registry.install::<crate::contract::MinDimValidation>()?;
        registry.install::<crate::contract::MaxDimValidation>()?;
        registry.install::<crate::contract::MinAllValidation>()?;
        registry.install::<crate::contract::MaxAllValidation>()?;
        registry.install::<AnyValidation>()?;
        registry.install::<AllValidation>()?;
        registry.install::<MatmulValidation>()?;
        registry.install::<BmmValidation>()?;
        registry.install::<LinearValidation>()?;
        registry.install::<crate::contract::MatmulIntValidation>()?;
        registry.install::<crate::contract::BmmIntValidation>()?;
        registry.install::<crate::contract::LinearIntValidation>()?;
        registry.install::<crate::contract::AttentionPrimitives>()?;
        registry.install::<crate::contract::LayerNormPrimitives>()?;
        registry.install::<crate::contract::RmsNormPrimitives>()?;
        registry.install::<crate::contract::CrossEntropyPrimitives>()?;
        registry.install::<crate::contract::AttentionValidation>()?;
        registry.install::<crate::contract::AttentionF64Validation>()?;
        registry.install::<crate::contract::LayerNormValidation>()?;
        registry.install::<crate::contract::LayerNormF64Validation>()?;
        registry.install::<crate::contract::RmsNormF64Validation>()?;
        registry.install::<crate::contract::RmsNormValidation>()?;
        registry.install::<crate::contract::CrossEntropyValidation>()?;
        registry.install::<crate::contract::CrossEntropyF64Validation>()?;
        registry.install::<crate::contract::Conv1dValidation>()?;
        registry.install::<crate::contract::Conv2dValidation>()?;
        registry.install::<CopyValidation>()?;
        registry.install::<FillValidation>()?;
        registry.install::<crate::contract::EmptyValidation>()?;
        registry.install::<crate::contract::EmptyLikeValidation>()?;
        registry.install::<crate::contract::ZerosLikeValidation>()?;
        registry.install::<crate::contract::OnesLikeValidation>()?;
        registry.install::<crate::contract::FullLikeValidation>()?;
        registry.install::<crate::contract::OnesTypedValidation>()?;
        registry.install::<crate::contract::FullTypedValidation>()?;
        registry.install::<crate::contract::FillTypedValidation>()?;
        registry.install::<EqValidation>()?;
        registry.install::<NeValidation>()?;
        registry.install::<LtValidation>()?;
        registry.install::<LeValidation>()?;
        registry.install::<GtValidation>()?;
        registry.install::<GeValidation>()?;
        registry.install::<LogicalAndValidation>()?;
        registry.install::<LogicalOrValidation>()?;
        registry.install::<LogicalNotValidation>()?;
        registry.install::<LogAddExpValidation>()?;
        registry.install::<MaximumValidation>()?;
        registry.install::<MinimumValidation>()?;
        registry.install::<IsFiniteValidation>()?;
        registry.install::<IsNanValidation>()?;
        registry.install::<IsInfValidation>()?;
        registry.install::<StackValidation>()?;
        registry.install::<ConcatenateValidation>()?;
        registry.install::<SelectValidation>()?;
        registry.install::<IterAxisValidation>()?;
        registry.install::<UnfoldValidation>()?;
        registry.install::<CompactValidation>()?;
        registry.install::<IndexValidation>()?;
        registry.install::<SetIndexValidation>()?;
        registry.install::<GatherValidation>()?;
        registry.install::<IndexSelectValidation>()?;
        registry.install::<MaskedSelectValidation>()?;
        registry.install::<MaskedFillValidation>()?;
        registry.install::<ScatterValidation>()?;
        registry.install::<ScatterAddValidation>()?;
        registry.install::<MaskedScatterValidation>()?;
        registry.install::<ViewProbeValidation>()?;
        registry.install::<crate::contract::MaximumF64Validation>()?;
        registry.install::<crate::contract::MinimumF64Validation>()?;
        registry.install::<crate::contract::MaximumIntValidation>()?;
        registry.install::<crate::contract::MinimumIntValidation>()?;
        registry.install::<AddF64Validation>()?;
        registry.install::<SubF64Validation>()?;
        registry.install::<MulF64Validation>()?;
        registry.install::<DivF64Validation>()?;
        registry.install::<PowF64Validation>()?;
        registry.install::<Atan2F64Validation>()?;
        registry.install::<LogAddExpF64Validation>()?;
        registry.install::<PowScalarF64Validation>()?;
        registry.install::<SquareF64Validation>()?;
        registry.install::<AbsF64Validation>()?;
        registry.install::<NegF64Validation>()?;
        registry.install::<SignF64Validation>()?;
        registry.install::<ExpF64Validation>()?;
        registry.install::<Exp2F64Validation>()?;
        registry.install::<Expm1F64Validation>()?;
        registry.install::<LogF64Validation>()?;
        registry.install::<Log2F64Validation>()?;
        registry.install::<Log10F64Validation>()?;
        registry.install::<Log1pF64Validation>()?;
        registry.install::<SqrtF64Validation>()?;
        registry.install::<RsqrtF64Validation>()?;
        registry.install::<ReciprocalF64Validation>()?;
        registry.install::<SinF64Validation>()?;
        registry.install::<CosF64Validation>()?;
        registry.install::<TanF64Validation>()?;
        registry.install::<AsinF64Validation>()?;
        registry.install::<AcosF64Validation>()?;
        registry.install::<AtanF64Validation>()?;
        registry.install::<SinhF64Validation>()?;
        registry.install::<CoshF64Validation>()?;
        registry.install::<TanhF64Validation>()?;
        registry.install::<AsinhF64Validation>()?;
        registry.install::<AcoshF64Validation>()?;
        registry.install::<AtanhF64Validation>()?;
        registry.install::<ErfF64Validation>()?;
        registry.install::<GeluF64Validation>()?;
        registry.install::<LeakyReluF64Validation>()?;
        registry.install::<ClampF64Validation>()?;
        registry.install::<ErfcF64Validation>()?;
        registry.install::<SigmoidF64Validation>()?;
        registry.install::<SiluF64Validation>()?;
        registry.install::<ReluF64Validation>()?;
        registry.install::<SumF64Validation>()?;
        registry.install::<MatmulF64Validation>()?;
        registry.install::<BmmF64Validation>()?;
        registry.install::<LinearF64Validation>()?;
        registry.install::<CopyF64Validation>()?;
        registry.install::<CastF32ToF64Validation>()?;
        registry.install::<CastF64ToF32Validation>()?;
        registry.install::<crate::contract::SumIntValidation>()?;
        registry.install::<crate::contract::SumDimsIntValidation>()?;
        registry.install::<crate::contract::ProductIntValidation>()?;
        registry.install::<crate::contract::MeanIntValidation>()?;
        registry.install::<crate::contract::AddScalarValidation>()?;
        registry.install::<crate::contract::SubScalarValidation>()?;
        registry.install::<crate::contract::MulScalarValidation>()?;
        registry.install::<crate::contract::DivScalarValidation>()?;
        registry.install::<crate::contract::RemainderScalarValidation>()?;
        registry.install::<crate::contract::FmodScalarValidation>()?;
        registry.install::<crate::contract::LogSumExpIntValidation>()?;
        registry.install::<CastIntValidation>()?;
        registry.install::<PromoteIntValidation>()?;
        registry.install::<ContiguousHostValidation>()?;
        registry.install::<crate::contract::CopyHostValidation>()?;
        registry.install::<crate::contract::AddIntValidation>()?;
        registry.install::<crate::contract::SubIntValidation>()?;
        registry.install::<crate::contract::MulIntValidation>()?;
        registry.install::<crate::contract::PowIntValidation>()?;
        registry.install::<crate::contract::PowScalarIntValidation>()?;
        registry.install::<crate::contract::EqIntValidation>()?;
        registry.install::<crate::contract::NeIntValidation>()?;
        registry.install::<crate::contract::LtIntValidation>()?;
        registry.install::<crate::contract::LeIntValidation>()?;
        registry.install::<crate::contract::GtIntValidation>()?;
        registry.install::<crate::contract::GeIntValidation>()?;
        registry.install::<crate::contract::IsNanIntValidation>()?;
        registry.install::<crate::contract::IsInfIntValidation>()?;
        registry.install::<crate::contract::IsFiniteIntValidation>()?;
        registry.install::<crate::contract::CausalMaskValidation>()?;
        registry.install::<crate::contract::DivIntValidation>()?;
        registry.install::<crate::contract::DivTruncIntValidation>()?;
        registry.install::<crate::contract::DivFloorIntValidation>()?;
        registry.install::<crate::contract::DivTruncValidation>()?;
        registry.install::<crate::contract::FmodIntValidation>()?;
        registry.install::<crate::contract::RemainderIntValidation>()?;
        registry.install::<crate::contract::BitwiseAndIntValidation>()?;
        registry.install::<crate::contract::BitwiseOrIntValidation>()?;
        registry.install::<crate::contract::BitwiseXorIntValidation>()?;
        registry.install::<crate::contract::BitwiseNotIntValidation>()?;
        registry.install::<crate::contract::AbsIntValidation>()?;
        registry.install::<crate::contract::NegIntValidation>()?;
        registry.install::<crate::contract::SignIntValidation>()?;
        registry.install::<crate::contract::SquareIntValidation>()?;
        registry.install::<crate::contract::ReluIntValidation>()?;
        registry.install::<crate::contract::ReciprocalIntValidation>()?;
        registry.install::<crate::contract::SqrtIntValidation>()?;
        registry.install::<crate::contract::RsqrtIntValidation>()?;
        registry.install::<crate::contract::ExpIntValidation>()?;
        registry.install::<crate::contract::Exp2IntValidation>()?;
        registry.install::<crate::contract::Expm1IntValidation>()?;
        registry.install::<crate::contract::LogIntValidation>()?;
        registry.install::<crate::contract::Log2IntValidation>()?;
        registry.install::<crate::contract::Log10IntValidation>()?;
        registry.install::<crate::contract::Log1pIntValidation>()?;
        registry.install::<crate::contract::SinIntValidation>()?;
        registry.install::<crate::contract::CosIntValidation>()?;
        registry.install::<crate::contract::TanIntValidation>()?;
        registry.install::<crate::contract::AsinIntValidation>()?;
        registry.install::<crate::contract::AcosIntValidation>()?;
        registry.install::<crate::contract::AtanIntValidation>()?;
        registry.install::<crate::contract::SinhIntValidation>()?;
        registry.install::<crate::contract::CoshIntValidation>()?;
        registry.install::<crate::contract::TanhIntValidation>()?;
        registry.install::<crate::contract::AsinhIntValidation>()?;
        registry.install::<crate::contract::AcoshIntValidation>()?;
        registry.install::<crate::contract::AtanhIntValidation>()?;
        registry.install::<crate::contract::ErfIntValidation>()?;
        registry.install::<crate::contract::ErfcIntValidation>()?;
        registry.install::<crate::contract::SigmoidIntValidation>()?;
        registry.install::<crate::contract::Atan2IntValidation>()?;
        registry.install::<crate::contract::LogAddExpIntValidation>()?;
        registry.install::<crate::contract::ClampIntValidation>()?;
        registry.install::<crate::contract::ShiftLeftIntValidation>()?;
        registry.install::<crate::contract::ShiftRightIntValidation>()?;
        registry.install::<GraphProbeValidation>()?;
        registry.install::<crate::contract::ArangeValidation>()?;
        registry.install::<crate::contract::ArangeTypedValidation>()?;
        registry.install::<crate::contract::LinspaceValidation>()?;
        registry.install::<crate::contract::UniformValidation>()?;
        registry.install::<crate::contract::NormalValidation>()?;
        registry.install::<crate::contract::RandintValidation>()?;
        registry.install::<crate::contract::RandpermValidation>()?;

        Ok(registry)
    }

    pub fn invoke(&self, call: CandidateCall<'_>) -> Result<Vec<Tensor>, ValidationError> {
        let entry = self
            .entries
            .iter()
            .find(|entry| {
                entry.contract.name() == call.name
                    && entry.contract.semantic_version() == call.version
            })
            .ok_or_else(|| {
                ValidationError::new(
                    ValidationErrorKind::Setup,
                    "no typed candidate adapter for operation",
                )
            })?;

        (entry.invoke)(call.attributes, call.inputs)
    }

    #[inline]
    pub fn contracts(&self) -> impl Iterator<Item = OperationContract> + '_ {
        self.entries.iter().map(|entry| entry.contract)
    }

    /// Resolve the installed callable and its actual attribute decoder without invoking it.
    pub(crate) fn admit(
        &self,
        operation: (&str, &str),
        attributes: &[u8],
    ) -> Result<OperationContract, ValidationError> {
        let entry = self
            .entries
            .iter()
            .find(|entry| {
                entry.contract.name() == operation.0
                    && entry.contract.semantic_version() == operation.1
            })
            .ok_or_else(|| ValidationError::setup("no typed candidate adapter for admission"))?;

        (entry.decode)(attributes)?;
        Ok(entry.contract)
    }
}

impl Default for CandidateRegistry {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
