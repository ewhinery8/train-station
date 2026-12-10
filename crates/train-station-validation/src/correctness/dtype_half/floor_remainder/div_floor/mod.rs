//! Independent F32/F64 `div_floor` fixtures, forward and seeded VJP. PyTorch v2.14.0
//! `torch.div(a, b, rounding_mode="floor")` (`torch.floor_divide`) is the c10 `div_floor_floating`
//! sequence in the common dtype, the quotient that `remainder`'s divisor cotangent already
//! consumes: `a / b` for a zero divisor, otherwise the quotient rebuilt from the rounded
//! remainder, the sign correction, a zero quotient signed like `a / b` and the floor with its 0.5
//! adjustment. It is never `floor(a / b)` computed in one rounding.
//!
//! Backward (`tools/autograd/derivatives.yaml`, `div.Tensor_mode`): both inputs use
//! `div_tensor_{self,other}_backward`, which return `zeros_like(grad)` in the input's dtype
//! whenever a rounding mode is given. The native state is therefore a **present zero** for every
//! requested input, never an absent edge, whatever the seed (NaN and infinity included); a
//! broadcast input receives a zero of its own shape. The workspace `div_trunc` differs: its
//! derivative is detached, so no gradient edge exists. The probe observes the native state and
//! these fixtures state the expectation; the capability (d04c) implements the observed state.
//!
//! The operand rows are those of the floor `remainder` oracle, so both operations are judged on
//! the same sign, tie, IEEE, promotion, broadcast, zero-divisor and layout cells.

use super::{Ieee, Spec, elementwise, encode_all, floor_quotient, overflows, specs};
use crate::Fixture;
use crate::correctness::dtype_half::equality::{Operand, encoding, is_float};
use crate::correctness::dtype_half::fmod::{
    Cotangent, SIGNED_SEED, SPECIAL_SEED, Vjp, gradient_slots, is_plain,
};
use crate::correctness::oracle::broadcast_shape;
use crate::worker::EncodedTensor;

pub use super::super::fmod::matches_cotangent;
pub use super::matches;

/// One exact fixture with its independent, native and incumbent expectations.
#[derive(Clone, Debug)]
pub struct Scenario {
    pub name: String,
    /// The common dtype of the result: `f32` or `f64`.
    pub dtype: &'static str,
    pub fixture: Fixture,
    /// The floor quotient of the operands converted to the common dtype.
    pub expected: EncodedTensor,
    /// Whether a finite pair has a quotient that overflows the dtype. ATen's `fmod` vector lane
    /// answers NaN there for `remainder` (the recorded exception); the native floor quotient was
    /// observed to equal the independent one on every such row, so none is exempt.
    pub wide_quotient: bool,
    /// The truncating quotient of the same operands, the `div_trunc` incumbent: the control that
    /// is never the floor result.
    pub truncating: EncodedTensor,
    /// Seeded VJPs; empty for a fixture with a view operand.
    pub vjps: Vec<Vjp>,
}

impl Scenario {
    /// The operand slots that can request a gradient, as a bit mask (dividend 1, divisor 2).
    pub fn gradient_slots(&self) -> u8 {
        gradient_slots(&self.fixture)
    }
}

/// The zero gradient of an operand: positive zeros of the operand's own dtype and shape.
fn present_zero(operand: &Operand) -> Cotangent {
    let zeros = vec![0.0; operand.shape.iter().product()];
    let bytes: Vec<u8> = zeros
        .into_iter()
        .flat_map(|zero| encoding(operand.dtype, zero))
        .collect();
    let expected = EncodedTensor::new(operand.shape.iter().map(|&dim| dim as u64).collect(), bytes);

    Cotangent {
        dtype: operand.dtype,
        native: Some(expected.clone()),
        expected,
    }
}

/// Independent rounded-division VJPs: positive zeros of each floating operand's own shape and
/// dtype, regardless of the signed or nonfinite result seed. View derivatives belong to their
/// storage-leaf fixtures and are not inferred from a logical operand shape here.
pub(in crate::correctness) fn zero_vjps(fixture: &Fixture, dtype: &'static str) -> Vec<Vjp> {
    if !is_plain(fixture) {
        return Vec::new();
    }

    let operands: Vec<_> = fixture
        .tensors()
        .iter()
        .map(|tensor| {
            let base = fixture
                .bases()
                .iter()
                .find(|base| base.id() == tensor.base_id())
                .unwrap();
            let dtype = crate::fixture::FixtureDtype::named(base.dtype())
                .unwrap()
                .name;
            Operand::new(dtype, tensor.shape(), &[0.0])
        })
        .collect();

    let shapes: Vec<_> = operands
        .iter()
        .map(|operand| operand.shape.clone())
        .collect();
    let shape = broadcast_shape(&shapes);

    [
        ("signed", SIGNED_SEED.as_slice()),
        ("special", SPECIAL_SEED.as_slice()),
    ]
    .into_iter()
    .map(|(seed_name, pattern)| {
        let seed = Operand::new(dtype, &shape, pattern);

        Vjp {
            seed_name,
            seed: EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), seed.bytes),
            dividend: is_float(operands[0].dtype).then(|| present_zero(&operands[0])),
            divisor: is_float(operands[1].dtype).then(|| present_zero(&operands[1])),
        }
    })
    .collect()
}

fn scenario_of<T: Ieee>(spec: &Spec, dtype: &'static str) -> Scenario {
    let shapes = spec.shapes();
    let values = spec.values(dtype);
    let result_shape = broadcast_shape(&shapes);
    let expected = elementwise::<T>(&shapes, &values, floor_quotient);
    let truncating = elementwise::<T>(&shapes, &values, |dividend, divisor| {
        (dividend / divisor).trunc()
    });
    let tensor_of = |results: &[T]| {
        EncodedTensor::new(
            result_shape.iter().map(|&dim| dim as u64).collect(),
            encode_all(dtype, results),
        )
    };

    Scenario {
        name: spec.name.replacen("floor_remainder_", "div_floor_", 1),
        dtype,
        fixture: spec.fixture.clone(),
        expected: tensor_of(&expected),
        wide_quotient: overflows::<T>(&shapes, &values),
        truncating: tensor_of(&truncating),
        vjps: zero_vjps(&spec.fixture, dtype),
    }
}

fn scenario(spec: &Spec) -> Scenario {
    match spec.dtype() {
        "f32" => scenario_of::<f32>(spec, "f32"),
        _ => scenario_of::<f64>(spec, "f64"),
    }
}

/// Every `div_floor` fixture with its expectations: the floor `remainder` grid, then the
/// rank-nine, empty and quotient-class extent rows, whose expectation is the floor
/// quotient and whose gradient is the present zero of each requested operand.
pub fn scenarios() -> Vec<Scenario> {
    specs()
        .iter()
        .chain(super::trunc_extent_rows::specs().iter())
        .map(scenario)
        .collect()
}

#[cfg(test)]
mod tests;
