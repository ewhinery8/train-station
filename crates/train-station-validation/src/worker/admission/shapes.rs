//! Shape and cotangent compatibility from immutable admission metadata.

use super::{StageMetadata, TensorMetadata, invalid};
use crate::ValidationError;
use crate::worker::RecipeId;

pub(super) fn validate(
    recipe: RecipeId,
    stage: &StageMetadata,
    outer: Option<&super::SeedMetadata>,
) -> Result<(), ValidationError> {
    operation_shape(recipe, stage)?;
    seed_shape(recipe, stage, outer)
}

fn operation_shape(recipe: RecipeId, stage: &StageMetadata) -> Result<(), ValidationError> {
    let inputs = &stage.inputs.tensors;

    if matches!(recipe, RecipeId::Matmul | RecipeId::Bmm | RecipeId::Linear) {
        if inputs.len() < 2 || inputs[0].shape.is_empty() || inputs[1].shape.is_empty() {
            return Err(invalid("contraction requires ranked operands"));
        }

        let left = &inputs[0].shape;
        let right = &inputs[1].shape;
        let inner = if recipe == RecipeId::Linear || right.len() == 1 {
            right[right.len() - 1]
        } else {
            right[right.len() - 2]
        };

        if left[left.len() - 1] != inner {
            return Err(invalid("admission contraction dimensions differ"));
        }
    }

    if matches!(
        recipe,
        RecipeId::Add | RecipeId::Mul | RecipeId::Sub | RecipeId::Div
    ) && inputs.len() == 2
    {
        broadcast(&inputs[0], &inputs[1])?;
    }

    Ok(())
}

fn broadcast(left: &TensorMetadata, right: &TensorMetadata) -> Result<(), ValidationError> {
    for (&left, &right) in left.shape.iter().rev().zip(right.shape.iter().rev()) {
        if left != right && left != 1 && right != 1 {
            return Err(invalid("admission broadcast dimensions differ"));
        }
    }
    Ok(())
}

fn seed_shape(
    recipe: RecipeId,
    stage: &StageMetadata,
    outer: Option<&super::SeedMetadata>,
) -> Result<(), ValidationError> {
    if stage.seed.is_none() && outer.is_none() {
        return Ok(());
    }
    if stage.seed.is_some() && outer.is_some() {
        return Err(invalid("two cotangent owners"));
    }

    let inputs = &stage.inputs.tensors;
    let Some(first) = inputs.first() else {
        return Err(invalid("cotangent has no primal metadata"));
    };
    let expected = output_shape(recipe, inputs)?;
    let dtype = match (recipe, first.dtype.as_str()) {
        (RecipeId::Abs | RecipeId::Norm, "c64") | (RecipeId::CastToF32, _) => "f32",
        (RecipeId::Abs | RecipeId::Norm, "c128") | (RecipeId::CastToF64, _) => "f64",
        (_, name) => name,
    };

    if let Some(seed) = &stage.seed {
        let tensor = &seed.tensors[0];
        if tensor.dtype != dtype
            || tensor.device != first.device
            || expected
                .as_ref()
                .is_some_and(|shape| *shape != tensor.shape)
        {
            return Err(invalid(
                "cotangent shape, dtype or device differs from output",
            ));
        }
    }

    if let Some(seed) = outer {
        let count = seed
            .shape
            .iter()
            .try_fold(1usize, |count, extent| count.checked_mul(*extent))
            .ok_or_else(|| invalid("cotangent size overflow"))?;
        let width = crate::fixture::width_of_name(dtype);

        if count.checked_mul(width) != Some(seed.byte_count)
            || expected.as_ref().is_some_and(|shape| *shape != seed.shape)
        {
            return Err(invalid(
                "explicit cotangent geometry or width differs from output",
            ));
        }
    }

    Ok(())
}

fn output_shape(
    recipe: RecipeId,
    inputs: &[TensorMetadata],
) -> Result<Option<Vec<usize>>, ValidationError> {
    let first = &inputs[0];
    Ok(match recipe {
        RecipeId::Add
        | RecipeId::Sub
        | RecipeId::Mul
        | RecipeId::Div
        | RecipeId::Pow
        | RecipeId::Fmod
        | RecipeId::Atan2
        | RecipeId::LogAddExp
        | RecipeId::Maximum
        | RecipeId::Minimum
        | RecipeId::Remainder
        | RecipeId::DivFloor
            if inputs.len() == 2 =>
        {
            Some(broadcast_shape(&inputs[0].shape, &inputs[1].shape)?)
        }
        RecipeId::Matmul | RecipeId::Bmm | RecipeId::Linear => {
            Some(contraction_shape(recipe, inputs)?)
        }
        RecipeId::Sum | RecipeId::MinAll | RecipeId::MaxAll => Some(vec![]),
        RecipeId::Copy
        | RecipeId::Square
        | RecipeId::PowScalar
        | RecipeId::Exp
        | RecipeId::Exp2
        | RecipeId::Expm1
        | RecipeId::Log
        | RecipeId::Log2
        | RecipeId::Log10
        | RecipeId::Log1p
        | RecipeId::Sqrt
        | RecipeId::Rsqrt
        | RecipeId::Reciprocal
        | RecipeId::Abs
        | RecipeId::Neg
        | RecipeId::Sin
        | RecipeId::Cos
        | RecipeId::Tan
        | RecipeId::Asin
        | RecipeId::Acos
        | RecipeId::Atan
        | RecipeId::Sinh
        | RecipeId::Cosh
        | RecipeId::Tanh
        | RecipeId::Asinh
        | RecipeId::Acosh
        | RecipeId::Atanh
        | RecipeId::Erf
        | RecipeId::Erfc
        | RecipeId::Relu
        | RecipeId::LeakyRelu
        | RecipeId::Sigmoid
        | RecipeId::Silu
        | RecipeId::Gelu
        | RecipeId::Clamp
        | RecipeId::Softmax
        | RecipeId::LogSoftmax
        | RecipeId::CumSum
        | RecipeId::CumProd => Some(first.shape.clone()),
        _ => None,
    })
}

pub(super) fn broadcast_shape(
    left: &[usize],
    right: &[usize],
) -> Result<Vec<usize>, ValidationError> {
    let mut shape = vec![1; left.len().max(right.len())];

    for (index, extent) in shape.iter_mut().rev().enumerate() {
        let left = left.iter().rev().nth(index).copied().unwrap_or(1);
        let right = right.iter().rev().nth(index).copied().unwrap_or(1);

        if left != right && left != 1 && right != 1 {
            return Err(invalid("broadcast dimensions differ"));
        }

        *extent = if left == 1 { right } else { left };
    }

    Ok(shape)
}

fn contraction_shape(
    recipe: RecipeId,
    inputs: &[TensorMetadata],
) -> Result<Vec<usize>, ValidationError> {
    if inputs.len() < 2 {
        return Err(invalid("contraction operands absent"));
    }

    let left = &inputs[0].shape;
    let right = &inputs[1].shape;

    if left.is_empty() || right.is_empty() {
        return Err(invalid("contraction rank zero"));
    }

    if recipe == RecipeId::Linear {
        if right.len() > 2 {
            return Err(invalid("Linear weight rank differs"));
        }

        let mut result = left[..left.len() - 1].to_vec();
        if right.len() == 2 {
            result.push(right[0]);
        }

        return Ok(result);
    }

    if recipe == RecipeId::Bmm && (left.len() != 3 || right.len() != 3 || left[0] != right[0]) {
        return Err(invalid("Bmm batch geometry differs"));
    }

    let mut result = broadcast_shape(
        &left[..left.len().saturating_sub(2)],
        &right[..right.len().saturating_sub(2)],
    )?;

    if left.len() > 1 {
        result.push(left[left.len() - 2]);
    }
    if right.len() > 1 {
        result.push(right[right.len() - 1]);
    }

    Ok(result)
}
