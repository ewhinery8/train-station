//! The F32 float underscore methods: b's `add_` family, c's unary wrappers, ternary updates
//! and scalar assignments. Each method runs the same lifecycle checks
//! against the out-of-place method of the same name, which supplies the value and the
//! derivative.
use train_station::GeluApproximation;

use crate::common::*;

type Apply = fn(&mut Tensor, &Tensor) -> Result<(), TensorError>;
type Reference = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;

struct Case {
    name: &'static str,
    x: [f32; 3],
    /// Present for binary and ternary methods; unary rows ignore the operand.
    other: Option<[f32; 3]>,
    apply: Apply,
    reference: Reference,
}

const DOMAIN: [f32; 3] = [0.3, 0.6, 0.9];
const MIXED: [f32; 3] = [-0.9, 0.4, 0.7];
const ABOVE_ONE: [f32; 3] = [1.5, 2.0, 2.5];
const WIDE: [f32; 3] = [3.5, -4.25, 7.0];
const OPERAND: [f32; 3] = [0.5, 1.25, 2.0];

macro_rules! unary {
    ($name:literal, $x:expr, $inplace:ident, $outofplace:ident $(, $arg:expr)*) => {
        Case {
            name: $name,
            x: $x,
            other: None,
            apply: |target, _| target.$inplace($($arg),*),
            reference: |source, _| source.$outofplace($($arg),*),
        }
    };
}

macro_rules! binary {
    ($name:literal, $x:expr, $inplace:ident, $outofplace:ident) => {
        Case {
            name: $name,
            x: $x,
            other: Some(OPERAND),
            apply: |target, other| target.$inplace(other),
            reference: |source, other| source.$outofplace(other),
        }
    };
}

fn cases() -> Vec<Case> {
    vec![
        // b: float-capable arithmetic (the bitwise and shift forms are integer only).
        binary!("add_", DOMAIN, add_, add),
        binary!("sub_", DOMAIN, sub_, sub),
        binary!("mul_", DOMAIN, mul_, mul),
        binary!("div_", DOMAIN, div_, div),
        binary!("div_trunc_", WIDE, div_trunc_, div_trunc),
        binary!("remainder_", WIDE, remainder_, remainder),
        binary!("pow_", DOMAIN, pow_, pow),
        binary!("atan2_", MIXED, atan2_, atan2),
        // Outside the R03.01h count of 54.
        binary!("div_floor_", WIDE, div_floor_, div_floor),
        binary!("fmod_", WIDE, fmod_, fmod),
        unary!("clamp_min_", MIXED, clamp_min_, clamp_min, 0.0f32),
        unary!("clamp_max_", MIXED, clamp_max_, clamp_max, 0.5f32),
        unary!("square_", MIXED, square_, square),
        // c: unary wrappers and options.
        unary!("abs_", MIXED, abs_, abs),
        unary!("neg_", MIXED, neg_, neg),
        unary!("sign_", MIXED, sign_, sign),
        unary!("exp_", DOMAIN, exp_, exp),
        unary!("exp2_", DOMAIN, exp2_, exp2),
        unary!("expm1_", DOMAIN, expm1_, expm1),
        unary!("log_", DOMAIN, log_, log),
        unary!("log2_", DOMAIN, log2_, log2),
        unary!("log10_", DOMAIN, log10_, log10),
        unary!("log1p_", DOMAIN, log1p_, log1p),
        unary!("sqrt_", DOMAIN, sqrt_, sqrt),
        unary!("rsqrt_", DOMAIN, rsqrt_, rsqrt),
        unary!("reciprocal_", DOMAIN, reciprocal_, reciprocal),
        unary!("sin_", DOMAIN, sin_, sin),
        unary!("cos_", DOMAIN, cos_, cos),
        unary!("tan_", DOMAIN, tan_, tan),
        unary!("asin_", DOMAIN, asin_, asin),
        unary!("acos_", DOMAIN, acos_, acos),
        unary!("atan_", DOMAIN, atan_, atan),
        unary!("sinh_", DOMAIN, sinh_, sinh),
        unary!("cosh_", DOMAIN, cosh_, cosh),
        unary!("tanh_", DOMAIN, tanh_, tanh),
        unary!("asinh_", DOMAIN, asinh_, asinh),
        unary!("acosh_", ABOVE_ONE, acosh_, acosh),
        unary!("atanh_", DOMAIN, atanh_, atanh),
        unary!("erf_", DOMAIN, erf_, erf),
        unary!("erfc_", DOMAIN, erfc_, erfc),
        unary!("relu_", MIXED, relu_, relu),
        unary!("sigmoid_", MIXED, sigmoid_, sigmoid),
        unary!("silu_", MIXED, silu_, silu),
        unary!("leaky_relu_", MIXED, leaky_relu_, leaky_relu, 0.1f32),
        unary!("gelu_", MIXED, gelu_, gelu, GeluApproximation::Erf),
        unary!("clamp_", DOMAIN, clamp_, clamp, 0.4f32, 0.7f32),
        Case {
            name: "addcmul_",
            x: MIXED,
            other: Some(OPERAND),
            apply: |target, other| target.addcmul_(other, other),
            reference: |source, other| source.addcmul(other, other),
        },
        Case {
            name: "addcmul_scaled_",
            x: MIXED,
            other: Some(OPERAND),
            apply: |target, other| target.addcmul_scaled_(other, other, -0.75f64),
            reference: |source, other| source.addcmul_scaled(other, other, -0.75f64),
        },
        Case {
            name: "addcdiv_",
            x: MIXED,
            other: Some(OPERAND),
            apply: |target, other| target.addcdiv_(other, other),
            reference: |source, other| source.addcdiv(other, other),
        },
        Case {
            name: "addcdiv_scaled_",
            x: MIXED,
            other: Some(OPERAND),
            apply: |target, other| target.addcdiv_scaled_(other, other, -0.75f64),
            reference: |source, other| source.addcdiv_scaled(other, other, -0.75f64),
        },
        Case {
            name: "lerp_",
            x: MIXED,
            other: Some(OPERAND),
            apply: |target, other| target.lerp_(other, 0.25f64),
            reference: |source, other| source.lerp(other, 0.25f64),
        },
        Case {
            name: "lerp_tensor_",
            x: MIXED,
            other: Some(OPERAND),
            apply: |target, other| target.lerp_tensor_(other, other),
            reference: |source, other| source.lerp_tensor(other, other),
        },
    ]
}

fn operand(case: &Case) -> Tensor {
    plain(&case.other.unwrap_or(OPERAND))
}

/// An operand too large to broadcast into a `[3]` target.
fn oversized() -> Tensor {
    Tensor::from_iter((0..6).map(|at| 0.5 + at as f32 * 0.25), &[2, 3]).unwrap()
}

/// Value and snapshot: the update equals the out-of-place result bit for bit, and an alias
/// taken before the call keeps the old bytes.
fn check_value_and_snapshot(case: &Case) {
    let mut target = plain(&case.x);
    let alias = target.clone();
    let other = operand(case);
    let want = (case.reference)(&plain(&case.x), &other).unwrap();

    (case.apply)(&mut target, &other).unwrap();

    assert_eq!(bits(&target), bits(&want), "{} value", case.name);
    assert_eq!(bits(&alias), bits(&plain(&case.x)), "{} alias", case.name);
    assert_eq!(target.shape(), [3], "{} shape", case.name);
}

/// Version: a leaf refuses the update while recording and nothing changes; under `no_grad`
/// the update advances the generation, keeps the written leaf's gradient and stales clones.
fn check_leaf_generation(case: &Case) {
    let other = operand(case);

    let mut refused = leaf(&case.x);
    assert_eq!(
        kind((case.apply)(&mut refused, &other)),
        ErrorKind::Gradient,
        "{} leaf refusal",
        case.name
    );
    assert_eq!(bits(&refused), bits(&plain(&case.x)), "{}", case.name);
    refused.zero_grad().unwrap();

    let mut weight = leaf(&case.x);
    let stale = weight.clone();
    let snapshot = weight.detach();
    weight.sum().unwrap().backward().unwrap();
    let ones = vec![1.0f32.to_bits(); 3];
    assert_eq!(gradient_bits(&weight), Some(ones.clone()), "{}", case.name);

    let want = (case.reference)(&plain(&case.x), &other).unwrap();
    {
        let _guard = no_grad();
        (case.apply)(&mut weight, &other).unwrap();
    }

    assert_eq!(bits(&weight), bits(&want), "{} leaf value", case.name);
    assert_eq!(
        gradient_bits(&weight),
        Some(ones),
        "{} keeps the gradient",
        case.name
    );
    assert!(stale.grad().is_none(), "{} old clone is stale", case.name);
    assert_eq!(
        kind(stale.zero_grad()),
        ErrorKind::Gradient,
        "{}",
        case.name
    );
    assert_eq!(bits(&snapshot), bits(&plain(&case.x)), "{}", case.name);
}

/// Demand: updating a tracked nonleaf records the update, so the gradient of every tracked
/// input equals the out-of-place chain's, bit for bit.
fn check_nonleaf_demand(case: &Case) {
    let ones = plain(&[1.0; 3]);

    let run = |inplace: bool| {
        let weight = leaf(&case.x);
        let other = leaf(&case.other.unwrap_or(OPERAND));
        let mut middle = weight.mul(&ones).unwrap();
        let alias = middle.clone();

        let result = if inplace {
            (case.apply)(&mut middle, &other).unwrap();
            middle
        } else {
            (case.reference)(&middle, &other).unwrap()
        };
        let old = bits(&alias);
        result.sum().unwrap().backward().unwrap();

        (
            bits(&result),
            old,
            gradient_bits(&weight),
            gradient_bits(&other),
        )
    };

    let (value, old, weight_gradient, other_gradient) = run(true);
    let (want, _, want_weight, want_other) = run(false);

    assert_eq!(value, want, "{} nonleaf value", case.name);
    assert_eq!(old, bits(&plain(&case.x)), "{} nonleaf alias", case.name);
    assert_eq!(weight_gradient, want_weight, "{} input gradient", case.name);
    if case.other.is_some() {
        assert_eq!(other_gradient, want_other, "{} operand gradient", case.name);
        assert!(other_gradient.is_some(), "{}", case.name);
    } else {
        // A unary update never reaches its unused operand.
        assert_eq!(other_gradient, None, "{}", case.name);
    }
}

/// Failure state: a binary update cannot expand its target, and the refusal keeps the
/// handle, its history and its leaf generation.
fn check_expansion_failure(case: &Case) {
    let big = oversized();

    let mut target = plain(&case.x);
    let alias = target.clone();
    assert_eq!(
        kind((case.apply)(&mut target, &big)),
        ErrorKind::Shape,
        "{} expansion",
        case.name
    );
    assert_eq!(bits(&target), bits(&alias), "{}", case.name);
    assert_eq!(target.shape(), [3], "{}", case.name);

    // A refused leaf update under no_grad keeps the generation: the clone is not stale.
    let mut weight = leaf(&case.x);
    let clone = weight.clone();
    weight.sum().unwrap().backward().unwrap();
    {
        let _guard = no_grad();
        assert_eq!(
            kind((case.apply)(&mut weight, &big)),
            ErrorKind::Shape,
            "{}",
            case.name
        );
    }
    assert_eq!(bits(&weight), bits(&plain(&case.x)), "{}", case.name);
    assert!(clone.grad().is_some(), "{} generation kept", case.name);
    clone.zero_grad().unwrap();

    // A refused nonleaf update keeps the old history.
    let source = leaf(&case.x);
    let mut middle = source.mul(&plain(&[1.0; 3])).unwrap();
    assert_eq!(
        kind((case.apply)(&mut middle, &big)),
        ErrorKind::Shape,
        "{}",
        case.name
    );
    middle.sum().unwrap().backward().unwrap();
    assert_eq!(
        gradient_bits(&source),
        Some(vec![1.0f32.to_bits(); 3]),
        "{} history",
        case.name
    );
}

#[test]
fn every_float_update_equals_its_out_of_place_value_and_leaves_aliases_alone() {
    for case in cases() {
        check_value_and_snapshot(&case);
    }
}

#[test]
fn every_float_update_refuses_a_leaf_then_bumps_its_generation_under_no_grad() {
    for case in cases() {
        check_leaf_generation(&case);
    }
}

#[test]
fn every_float_update_of_a_nonleaf_differentiates_like_the_out_of_place_chain() {
    for case in cases() {
        check_nonleaf_demand(&case);
    }
}

#[test]
fn every_binary_float_update_refuses_expansion_and_keeps_all_state() {
    for case in cases().iter().filter(|case| case.other.is_some()) {
        check_expansion_failure(case);
    }
}

#[test]
fn the_census_rows_are_all_present() {
    let names: Vec<_> = cases().iter().map(|case| case.name).collect();
    // Eight census b forms, 33 census c forms, five other forms and six ternary forms.
    assert_eq!(names.len(), 52);
}

macro_rules! scalar_assignment {
    ($name:literal, $operator:tt, $scalar:expr, $reference:ident) => {
        Case {
            name: $name,
            x: MIXED,
            other: None,
            apply: |target, _| {
                *target $operator $scalar;
                Ok(())
            },
            reference: |source, _| source.$reference(0.75f64),
        }
    };
}

fn scalar_assignments() -> Vec<Case> {
    vec![
        scalar_assignment!("+= f32", +=, 0.75f32, add_scalar),
        scalar_assignment!("+= f64", +=, 0.75f64, add_scalar),
        scalar_assignment!("-= f32", -=, 0.75f32, sub_scalar),
        scalar_assignment!("-= f64", -=, 0.75f64, sub_scalar),
        scalar_assignment!("*= f32", *=, 0.75f32, mul_scalar),
        scalar_assignment!("*= f64", *=, 0.75f64, mul_scalar),
        scalar_assignment!("/= f32", /=, 0.75f32, div_scalar),
        scalar_assignment!("/= f64", /=, 0.75f64, div_scalar),
        scalar_assignment!("%= f32", %=, 0.75f32, remainder_scalar),
        scalar_assignment!("%= f64", %=, 0.75f64, remainder_scalar),
    ]
}

#[test]
fn scalar_rhs_assignments_preserve_snapshots_and_nonleaf_gradients() {
    for case in scalar_assignments() {
        check_value_and_snapshot(&case);
        check_nonleaf_demand(&case);
    }
}

#[test]
fn scalar_rhs_assignments_panic_transactionally_on_leaves_and_advance_under_no_grad() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    for case in scalar_assignments() {
        let other = operand(&case);
        let mut target = leaf(&case.x);
        let alias = target.clone();
        let snapshot = target.detach();
        target.sum().unwrap().backward().unwrap();
        let old_gradient = gradient_bits(&target);

        let failure = catch_unwind(AssertUnwindSafe(|| {
            (case.apply)(&mut target, &other).unwrap();
        }));
        let panic = failure.expect_err(case.name);
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap();

        assert!(message.contains("leaf"), "{}: {message}", case.name);
        assert_eq!(bits(&target), bits(&snapshot), "{} refusal", case.name);
        assert_eq!(
            gradient_bits(&target),
            old_gradient,
            "{} gradient",
            case.name
        );
        assert_eq!(
            gradient_bits(&alias),
            old_gradient,
            "{} generation",
            case.name
        );

        let expected = (case.reference)(&snapshot, &other).unwrap();
        {
            let _guard = no_grad();
            (case.apply)(&mut target, &other).unwrap();
        }
        assert_eq!(bits(&target), bits(&expected), "{} value", case.name);
        assert_eq!(
            gradient_bits(&target),
            old_gradient,
            "{} keeps gradient",
            case.name
        );
        assert!(alias.grad().is_none(), "{} stale alias", case.name);
        assert_eq!(
            kind(alias.zero_grad()),
            ErrorKind::Gradient,
            "{}",
            case.name
        );
        assert_eq!(
            bits(&snapshot),
            bits(&plain(&case.x)),
            "{} snapshot",
            case.name
        );
    }
}
