//! Copy and fill candidate adapters.
use std::hash::Hash;

use train_station::operation::{FailureBehavior, Numerics};
use train_station::ops::Fill;
use train_station::{Dtype, Tensor, TensorOptions};

use crate::contract::{
    CPU, ConstructionWords, OperationContract, RangeKind, ValidationOperation, single_output,
};
use crate::correctness::construction::ConstantScenario;
use crate::{ValidationError, ValidationErrorKind};
/// Snapshot `copy_`: broadcast the source into the destination shape and truncate-cast.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CopyValidation;

impl ValidationOperation for CopyValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("copy", "1.0.0")
            .reference("torch.Tensor.copy_.native@2.14.0")
            .shape_grammar("source_broadcast_to_destination")
            .output_arity(1)
            .dtypes(&[
                "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
                "f16", "bf16", "f32", "f64", "c64", "c128",
            ])
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentFallible)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [dest, source] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "copy requires dest and source",
            ));
        };

        let mut packed = dest.detach();
        packed
            .copy_(source)
            .map_err(crate::contract::operation_error)?;

        Ok(vec![packed])
    }
}

/// Seed `fill_` contract. Scalar attribute is the fill value.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FillValidation;

impl ValidationOperation for FillValidation {
    type Attributes = f32;

    fn contract() -> OperationContract {
        OperationContract::new("fill", "1.0.0")
            .reference("torch.Tensor.fill_.native@2.14.0")
            .shape_grammar("same_shape")
            .output_arity(1)
            .dtypes(crate::correctness::construction::constant_contract("fill").dtype_names())
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [dest] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "fill requires one input",
            ));
        };
        dest.apply(Fill::new(*attributes))
            .map(|tensor| vec![tensor])
            .map_err(crate::contract::operation_error)
    }
}

/// Validated typed constant attributes: count, fixture dtype code and specimen.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TypedConstant {
    count: usize,
    dtype: &'static Dtype,
    specimen: u64,
}

impl std::hash::Hash for TypedConstant {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.count.hash(state);
        self.dtype.identity().hash(state);
        self.specimen.hash(state);
    }
}

impl TypedConstant {
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let ConstructionWords(
            [
                count,
                code,
                specimen,
                reserved_first,
                reserved_second,
                reserved_third,
            ],
        ) = ConstructionWords::decode(bytes)?;

        let code =
            u32::try_from(code).map_err(|_| ValidationError::setup("typed constant dtype code"))?;

        let dtype = match code {
            2 => &train_station::BOOL_DTYPE,
            16 => &train_station::C64_DTYPE,
            17 => &train_station::C128_DTYPE,
            _ => RangeKind::from_code(code)
                .ok_or_else(|| ValidationError::setup("typed constant dtype code"))?
                .dtype(),
        };

        if !matches!(count, 0 | 1 | 17)
            || specimen > 2
            || [reserved_first, reserved_second, reserved_third] != [0; 3]
        {
            return Err(ValidationError::setup(
                "typed constant count, specimen or reserved words",
            ));
        }

        Ok(Self {
            count: count as usize,
            dtype,
            specimen,
        })
    }

    fn scenario(self, family: &'static str) -> Result<ConstantScenario, ValidationError> {
        if family == "ones" && self.specimen != 0 {
            return Err(ValidationError::setup("typed ones requires specimen zero"));
        }

        Ok(ConstantScenario {
            family,
            dtype: self.dtype.name(),
            count: self.count,
            specimen: self.specimen,
            gradient: false,
        })
    }

    fn candidate(
        self,
        family: &'static str,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let scenario = self.scenario(family)?;
        let options = TensorOptions::new(self.dtype);

        let result = match (family, inputs) {
            ("ones", []) => Tensor::ones_with(&[self.count], options),
            ("full", []) => Tensor::full_with(&[self.count], scenario.scalar(), options),
            ("fill", [destination])
                if destination.dtype() == self.dtype && destination.shape() == [self.count] =>
            {
                let mut output = destination
                    .apply(Fill::with_value(scenario.scalar()))
                    .map_err(crate::contract::operation_error)?;
                output.fill_(scenario.scalar()).map(|()| output)
            }
            _ => {
                return Err(ValidationError::setup(
                    "typed constant inputs differ from attributes",
                ));
            }
        }
        .map_err(crate::contract::operation_error)?;

        if result.dtype() != self.dtype {
            return Err(ValidationError::setup(
                "typed constant output dtype mismatch",
            ));
        }

        Ok(vec![result])
    }
}

macro_rules! typed_constant_adapter {
    ($adapter:ident, $family:literal) => {
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
        pub struct $adapter;

        impl ValidationOperation for $adapter {
            type Attributes = TypedConstant;

            fn contract() -> OperationContract {
                crate::correctness::construction::constant_contract($family)
            }

            fn candidate(
                attributes: &TypedConstant,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                attributes.candidate($family, inputs)
            }
        }
    };
}

typed_constant_adapter!(OnesTypedValidation, "ones");
typed_constant_adapter!(FullTypedValidation, "full");
typed_constant_adapter!(FillTypedValidation, "fill");

/// Seed `addcmul` contract with an integer value scalar.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AddcmulValidation;

impl ValidationOperation for AddcmulValidation {
    type Attributes = train_station::ops::AddcmulScalar;

    fn contract() -> OperationContract {
        OperationContract::new("addcmul", "1.0.0")
            .reference("torch.addcmul.native@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(&["f32"])
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [left, first, second] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "addcmul requires self, t1 and t2",
            ));
        };
        single_output(left.addcmul_scaled(first, second, *attributes))
    }
}

/// Seed `addcdiv` contract. The value is the default integer scalar `1`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AddcdivValidation;

impl ValidationOperation for AddcdivValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("addcdiv", "1.0.0")
            .reference("torch.addcdiv.native@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(&["f32"])
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [left, first, second] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "addcdiv requires self, t1 and t2",
            ));
        };
        single_output(left.addcdiv(first, second))
    }
}

/// Seed `lerp` contract. The weight is the boundary scalar `0.5`.
/// Complex special fixtures retain the declared scalar zero signs; their native SIMD
/// zero-sign conflict is a required, independently checked workspace divergence.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LerpValidation;

impl ValidationOperation for LerpValidation {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("lerp", "1.0.0")
            .reference("torch.lerp.Scalar@2.14.0")
            .shape_grammar("numpy_broadcast")
            .output_arity(1)
            .dtypes(&["f32"])
            .devices(CPU)
            .derivative_order(1)
            .failure(FailureBehavior::ContentTotal)
            .numerics(Numerics::STRICT)
    }

    fn candidate(
        _attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        let [start, end] = inputs else {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "lerp requires start and end",
            ));
        };
        single_output(start.lerp(end, 0.5f64))
    }
}

#[cfg(test)]
mod tests;
