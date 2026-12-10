//! Elementwise acceptance: unary, binary, comparison, predicate, logical, bitwise and shift
//! operations on 15 dtypes (I128 and U128 have no LibTorch scalar type).

use super::{Backward, Probe, observe_all};
use crate::contract::libtorch_gaps::{LIBTORCH_GAPS, libtorch_answers};
use crate::contract::libtorch_refusals::{ELEMENTWISE_REFUSALS, can_require_grad};
use crate::worker::RecipeId;

/// Keep native staged arithmetic separate from the mathematical midpoint certificate.
#[test]
fn libtorch_gelu_erf_subnormal_boundary_observations() {
    use crate::worker::ffi::tests::probe_support::{packed, run_shaped_in};
    use crate::worker::ffi::{ConfigurationDescriptor, NativeContext};

    let bits = [0u32, 1, 2, 3, 4, 0x007f_ffff, 0x0080_0000, 0x00ff_ffff];
    let words: Vec<_> = bits
        .into_iter()
        .flat_map(|bits| [bits, bits | 0x8000_0000])
        .collect();
    let inputs = [packed(
        "f32",
        &words.iter().copied().map(i128::from).collect::<Vec<_>>(),
    )];
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let (code, shape, values) = run_shaped_in(&context, (RecipeId::Gelu, &inputs, &[0])).unwrap();
    assert_eq!(code, inputs[0].code);
    assert_eq!(shape, inputs[0].shape);

    let actual: Vec<_> = values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| u32::from_le_bytes(*bytes))
        .collect();
    let expected: Vec<_> = words
        .iter()
        .map(|&bits| {
            let staged = f32::from_bits(bits) * 0.5;
            if staged == 0.0 { 0 } else { staged.to_bits() }
        })
        .collect();

    assert_eq!(actual, expected);

    // Native rounds x/2 before its lost quadratic correction. The independent
    // mathematical certificate deliberately rejects +0 at positive minimum x.
    assert_eq!(actual[2], 0);

    let truth = crate::correctness::oracle::evaluate_forward(
        "gelu",
        &[vec![f32::from_bits(1)]],
        &[vec![1]],
        &[0],
    )
    .unwrap();
    assert_eq!((truth.values[0] as f32).to_bits(), 1);
}

fn unary(name: &'static str, recipe: RecipeId) -> Probe {
    with_attributes(name, recipe, &[])
}

fn binary(name: &'static str, recipe: RecipeId) -> Probe {
    Probe::elementwise(name, recipe, 2)
}

/// A unary operation whose recipe reads attribute bytes.
fn with_attributes(name: &'static str, recipe: RecipeId, attributes: &[u8]) -> Probe {
    Probe::elementwise(name, recipe, 1).attributes(attributes)
}

fn probes() -> Vec<Probe> {
    let one = 1.0f32.to_le_bytes();
    let bounds: Vec<u8> = [0.0f32, 1.0]
        .iter()
        .flat_map(|bound| bound.to_le_bytes())
        .collect();

    vec![
        unary("sqrt", RecipeId::Sqrt),
        unary("rsqrt", RecipeId::Rsqrt),
        unary("reciprocal", RecipeId::Reciprocal),
        unary("abs", RecipeId::Abs),
        unary("neg", RecipeId::Neg),
        unary("sign", RecipeId::Sign),
        unary("square", RecipeId::Square),
        unary("exp", RecipeId::Exp),
        unary("exp2", RecipeId::Exp2),
        unary("expm1", RecipeId::Expm1),
        unary("log", RecipeId::Log),
        unary("log2", RecipeId::Log2),
        unary("log10", RecipeId::Log10),
        unary("log1p", RecipeId::Log1p),
        unary("sin", RecipeId::Sin),
        unary("cos", RecipeId::Cos),
        unary("tan", RecipeId::Tan),
        unary("asin", RecipeId::Asin),
        unary("acos", RecipeId::Acos),
        unary("atan", RecipeId::Atan),
        unary("sinh", RecipeId::Sinh),
        unary("cosh", RecipeId::Cosh),
        unary("tanh", RecipeId::Tanh),
        unary("asinh", RecipeId::Asinh),
        unary("acosh", RecipeId::Acosh),
        unary("atanh", RecipeId::Atanh),
        unary("erf", RecipeId::Erf),
        unary("erfc", RecipeId::Erfc),
        unary("sigmoid", RecipeId::Sigmoid),
        unary("silu", RecipeId::Silu),
        unary("gelu", RecipeId::Gelu),
        unary("relu", RecipeId::Relu),
        with_attributes("leaky_relu", RecipeId::LeakyRelu, &one),
        with_attributes("clamp", RecipeId::Clamp, &bounds),
        binary("add", RecipeId::Add),
        binary("sub", RecipeId::Sub),
        binary("mul", RecipeId::Mul),
        binary("div", RecipeId::Div),
        binary("div_trunc", RecipeId::DivTrunc),
        binary("div_floor", RecipeId::DivFloor),
        binary("fmod", RecipeId::Fmod),
        binary("remainder", RecipeId::Remainder),
        binary("eq", RecipeId::Eq),
        binary("ne", RecipeId::Ne),
        binary("lt", RecipeId::Lt),
        binary("le", RecipeId::Le),
        binary("gt", RecipeId::Gt),
        binary("ge", RecipeId::Ge),
        unary("isnan", RecipeId::IsNan),
        unary("isinf", RecipeId::IsInf),
        unary("isfinite", RecipeId::IsFinite),
        binary("logical_and", RecipeId::LogicalAnd),
        binary("logical_or", RecipeId::LogicalOr),
        unary("logical_not", RecipeId::LogicalNot),
        binary("bitwise_and", RecipeId::BitwiseAnd),
        binary("bitwise_or", RecipeId::BitwiseOr),
        binary("bitwise_xor", RecipeId::BitwiseXor),
        unary("bitwise_not", RecipeId::BitwiseNot),
        binary("shift_left", RecipeId::ShiftLeft),
        binary("shift_right", RecipeId::ShiftRight),
        binary("pow", RecipeId::Pow),
        with_attributes("pow_scalar", RecipeId::PowScalar, &one),
        binary("atan2", RecipeId::Atan2),
        binary("logaddexp", RecipeId::LogAddExp),
        binary("maximum", RecipeId::Maximum),
        binary("minimum", RecipeId::Minimum),
    ]
}

/// The probe's pairs and the tables agree: LibTorch refuses exactly the `LIBTORCH_GAPS` and
/// `ELEMENTWISE_REFUSALS` forward pairs, refuses the backward pass of every other answered pair on
/// a dtype that cannot require a gradient, and of the listed backward pairs, and nothing else.
#[test]
fn libtorch_acceptance_elementwise() {
    let probes = probes();
    let observations = observe_all(&probes);

    assert_eq!(
        observations.len(),
        probes.len() * 15,
        "66 operations on 15 dtypes"
    );

    let listed = |operation: &str, dtype: &str| {
        ELEMENTWISE_REFUSALS
            .iter()
            .find(|entry| entry.operation == operation && entry.dtype == dtype)
    };

    for entry in &observations {
        let (operation, dtype) = (entry.operation, entry.dtype);
        let forward = !libtorch_answers(operation, dtype)
            || listed(operation, dtype).is_some_and(|row| row.forward);
        assert_eq!(
            entry.forward_refused, forward,
            "forward {operation} on {dtype}"
        );

        if forward || entry.backward == Backward::HostDependent {
            continue;
        }

        let backward =
            !can_require_grad(dtype) || listed(operation, dtype).is_some_and(|row| row.backward);
        assert_eq!(
            entry.backward == Backward::Refused,
            backward,
            "backward {operation} on {dtype}"
        );
    }

    // Neither table holds a pair the probe did not observe (a stale row).
    let observed = |operation: &str, dtype: &str| {
        observations
            .iter()
            .any(|entry| entry.operation == operation && entry.dtype == dtype)
    };

    for entry in ELEMENTWISE_REFUSALS {
        assert!(observed(entry.operation, entry.dtype), "{entry:?}");
        assert!(
            libtorch_answers(entry.operation, entry.dtype),
            "{entry:?} repeats a gap"
        );
    }

    let names: std::collections::BTreeSet<&str> = probes.iter().map(|probe| probe.name).collect();
    for gap in LIBTORCH_GAPS
        .iter()
        .filter(|gap| names.contains(gap.operation))
    {
        assert!(
            observations
                .iter()
                .any(|entry| entry.operation == gap.operation
                    && entry.dtype == gap.dtype
                    && entry.forward_refused),
            "{gap:?} is stale"
        );
        assert!(
            listed(gap.operation, gap.dtype).is_none(),
            "{gap:?} is listed twice"
        );
    }
}
