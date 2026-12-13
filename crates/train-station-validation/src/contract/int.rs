//! Integer family contracts: `cast` between any two built-in dtypes, dtype promotion, and
//! `contiguous` of a Bool or integer view.

use train_station::operation::{FailureBehavior, Numerics};
use train_station::ops::ClampBounds;
use train_station::{
    BOOL_DTYPE, CastMode, CastOptions, Dtype, ErrorKind, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE,
    I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE,
    U64_DTYPE, U128_DTYPE,
};

use crate::ValidationError;
use crate::contract::CPU;
use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::fixture::FixtureDtype;

pub(super) const NUMERIC: &[&str] = &[
    "f16", "bf16", "f32", "bool", "i64", "f64", "i8", "u8", "i16", "u16", "i32", "u32", "u64",
    "i128", "u128", "c64", "c128",
];
const INTEGERS: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

/// Target dtype code (a fixture dtype code of `train_station_reference.h`) and mode word of a cast.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CastWords {
    pub target: u32,
    pub mode: u32,
}

impl CastWords {
    /// Decodes the eight attribute bytes the reference recipe reads: two little-endian words.
    pub fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let bytes: [u8; 8] = bytes.try_into().map_err(|_| {
            ValidationError::setup("cast attributes are a target code and a mode word")
        })?;
        Ok(Self {
            target: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            mode: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        })
    }

    fn dtype(self) -> Result<&'static Dtype, ValidationError> {
        let name = FixtureDtype::coded(self.target)
            .ok_or_else(|| ValidationError::setup("cast target is not a fixture dtype"))?
            .name;
        Ok(match name {
            "f16" => &train_station::F16_DTYPE,
            "bf16" => &train_station::BF16_DTYPE,
            "f32" => &F32_DTYPE,
            "bool" => &BOOL_DTYPE,
            "i64" => &I64_DTYPE,
            "f64" => &F64_DTYPE,
            "c64" => &train_station::C64_DTYPE,
            "c128" => &train_station::C128_DTYPE,
            "i8" => &I8_DTYPE,
            "u8" => &U8_DTYPE,
            "i16" => &I16_DTYPE,
            "u16" => &U16_DTYPE,
            "i32" => &I32_DTYPE,
            "u32" => &U32_DTYPE,
            "u64" => &U64_DTYPE,
            "i128" => &I128_DTYPE,
            _ => &U128_DTYPE,
        })
    }

    fn mode(self) -> Result<CastMode, ValidationError> {
        match self.mode {
            0 => Ok(CastMode::Exact),
            1 => Ok(CastMode::Truncate),
            2 => Ok(CastMode::Saturate),
            _ => Err(ValidationError::setup(
                "cast mode is 0 (exact), 1 (truncate) or 2 (saturate)",
            )),
        }
    }
}

/// `cast` between any two built-in dtypes, in one of three modes.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CastIntValidation;

impl ValidationOperation for CastIntValidation {
    type Attributes = CastWords;

    fn contract() -> OperationContract {
        OperationContract::new("cast", "1.0.0")
            .reference("torch.Tensor.to@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(NUMERIC)
            .devices(CPU)
            .derivative_order(0)
            .failure(FailureBehavior::ContentFallible)
            .numerics(Numerics::STRICT)
    }

    fn candidate(words: &CastWords, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(ValidationError::setup("cast requires one input"));
        };
        single_output(input.cast_with(
            words.dtype()?,
            CastOptions {
                mode: words.mode()?,
            },
        ))
    }
}

/// Dtype promotion of two operands, observed through the catalog: the output is the fixture
/// code of the promoted dtype in each operand order (one `u8` per order), or a `Dtype` error
/// where no rule exists.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PromoteIntValidation;

impl ValidationOperation for PromoteIntValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("promote", "1.0.0")
            .shape_grammar("pair")
            .output_arity(1)
            .dtypes(NUMERIC)
            .devices(CPU)
            .derivative_order(0)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(_attributes: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [left, right] = inputs else {
            return Err(ValidationError::setup("promote requires two operands"));
        };

        let runtime = train_station::default_runtime().map_err(crate::contract::operation_error)?;
        let catalog = runtime.catalog();
        let (left, right) = (left.dtype().identity(), right.dtype().identity());

        let codes = match (
            catalog.promoted_dtype(left, right),
            catalog.promoted_dtype(right, left),
        ) {
            (Some(forward), Some(backward)) => [forward, backward].map(|identity| {
                FixtureDtype::named(identity.name).map_or(0, |dtype| dtype.code as u8)
            }),
            _ => {
                return Err(crate::contract::operation_error(TensorError::new(
                    ErrorKind::Dtype,
                    "no promotion rule is installed for these dtypes",
                )));
            }
        };

        single_output(Tensor::from_slice(&codes))
    }
}

/// `contiguous` of a Bool or integer view: the logical content of the second operand in a fresh
/// packed tensor. The reference recipe is `clone` of that operand, as for the F64 contract.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ContiguousHostValidation;

impl ValidationOperation for ContiguousHostValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("contiguous_host", "1.0.0")
            .reference("torch.Tensor.contiguous.native@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(INTEGERS)
            .devices(CPU)
            .derivative_order(0)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(_attributes: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let [_, source] = inputs else {
            return Err(ValidationError::setup(
                "contiguous_host requires a destination and a source",
            ));
        };
        single_output(source.contiguous())
    }
}

/// `contiguous` of a half or complex view as the registered host copy (`copy_host`): the logical
/// content of the last operand in a fresh packed tensor, with a seeded derivative through the
/// source. The half rows pass an unused destination first; the complex rows pass the source
/// alone. The public snapshot `copy_` is covered by `copy_public`; this contract calls
/// the materializer; its name is the registry operation whose F16, BF16, C64 and C128 cells
/// these rows settle.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CopyHostValidation;

impl ValidationOperation for CopyHostValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("copy_host", "1.0.0")
            .reference("torch.Tensor.contiguous.native@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(&["f16", "bf16", "c64", "c128"])
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(_attributes: &(), inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let source = inputs
            .last()
            .ok_or_else(|| ValidationError::setup("copy_host requires a source"))?;
        single_output(source.contiguous())
    }
}

/// Scalar `clamp` on every integer dtype and Bool with signed-64-bit whole-number bounds.
/// Bool promotes to I64; integers keep their dtype and refuse out-of-range bounds.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ClampIntValidation;

impl ValidationOperation for ClampIntValidation {
    type Attributes = ClampBounds;

    fn contract() -> OperationContract {
        OperationContract::new("clamp_int", "1.0.0")
            .reference("torch.clamp@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(&[
                "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
            ])
            .devices(CPU)
            .derivative_order(0)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        attributes: &ClampBounds,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [input] = inputs else {
            return Err(ValidationError::setup("clamp_int requires one input"));
        };

        // The attribute carries doubles; a whole bound is the integer Scalar these rows exercise.
        single_output(
            attributes
                .whole_bounds_as_integers()
                .and_then(|bounds| bounds.apply(input)),
        )
    }
}
