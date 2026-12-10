//! R03.03c15: the cross-family unary gaps no single c row pinned, over all 34 c-family
//! operations (`abs`, `neg`, `sign`, `square`, the exponential, logarithm, root, trigonometric,
//! inverse and hyperbolic, error-function and activation operations, and `clamp`).
//!
//! * The unsigned 16, 32 and 64-bit integers follow the native probe `r03-03c15-probe.cpp`
//!   (LibTorch 2.14): 25 operations convert them to F32 functionally and refuse the in-place form;
//!   `abs`, `neg`, `sign`, `square`, `relu`, `silu`, `leaky_relu` and `gelu` refuse them.
//!   Scalar `clamp` preserves all integer dtypes as a superset of the native domain.
//!   The 128-bit integers have no LibTorch dtype and are refused by every operation that does not
//!   convert them in the load (the promoted math families are supersets, rounded to F32);
//!   `clamp` accepts both forms; the other in-place forms are refused. A refused call leaves
//!   its target whole.
//! * The in-place gradient state holds on F64, F16 and BF16 as on F32: a tracked leaf is refused
//!   with `Gradient` and left unchanged, `no_grad` accepts the update and equals the functional
//!   form, and an update of a live tracked value gives the functional form's gradient bit for bit.
//!
//! Exceptional signed seeds and rounded-save chains stay with the family binaries
//! (`unary_sign_exp_log`, `unary_root_trig_wide`, `unary_inverse_hyper_wide`,
//! `unary_erf_sigmoid_relu_wide`, `unary_gelu_leaky_clamp_wide`, `unary_complex*`).
#![allow(clippy::min_ident_chars)]

use train_station::{
    BF16_DTYPE, BackwardOptions, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE,
    GeluApproximation, Tensor, TensorError, no_grad,
};

type Functional = fn(&Tensor) -> Result<Tensor, TensorError>;
type InPlace = fn(&mut Tensor) -> Result<(), TensorError>;

/// One operation, whether LibTorch converts the unsigned 16/32/64-bit integers to F32, and whether
/// the library also converts the 128-bit integers (a superset: LibTorch has no such dtype).
struct Case {
    name: &'static str,
    apply: Functional,
    apply_in_place: InPlace,
    converts_unsigned: bool,
    converts_wide: bool,
}

macro_rules! plain {
    ($method:ident, $in_place:ident, $converts:expr) => {
        plain!($method, $in_place, $converts, false)
    };
    ($method:ident, $in_place:ident, $converts:expr, $wide:expr) => {
        Case {
            name: stringify!($method),
            apply: Tensor::$method,
            apply_in_place: Tensor::$in_place,
            converts_unsigned: $converts,
            converts_wide: $wide,
        }
    };
}

fn cases() -> Vec<Case> {
    vec![
        plain!(abs, abs_, false),
        plain!(neg, neg_, false),
        plain!(sign, sign_, false),
        Case {
            name: "square",
            apply: Tensor::square,
            apply_in_place: Tensor::square_,
            converts_unsigned: false,
            converts_wide: false,
        },
        plain!(exp, exp_, true, true),
        plain!(exp2, exp2_, true, true),
        plain!(expm1, expm1_, true, true),
        plain!(log, log_, true, true),
        plain!(log2, log2_, true, true),
        plain!(log10, log10_, true, true),
        plain!(log1p, log1p_, true, true),
        plain!(sqrt, sqrt_, true, true),
        plain!(rsqrt, rsqrt_, true, true),
        plain!(reciprocal, reciprocal_, true, true),
        plain!(sin, sin_, true, true),
        plain!(cos, cos_, true, true),
        plain!(tan, tan_, true, true),
        plain!(asin, asin_, true, true),
        plain!(acos, acos_, true, true),
        plain!(atan, atan_, true, true),
        plain!(sinh, sinh_, true, true),
        plain!(cosh, cosh_, true, true),
        plain!(tanh, tanh_, true, true),
        plain!(asinh, asinh_, true, true),
        plain!(acosh, acosh_, true, true),
        plain!(atanh, atanh_, true, true),
        plain!(erf, erf_, true, true),
        plain!(erfc, erfc_, true, true),
        plain!(relu, relu_, false),
        plain!(sigmoid, sigmoid_, true, true),
        plain!(silu, silu_, false),
        Case {
            name: "leaky_relu",
            apply: |tensor| tensor.leaky_relu(0.5),
            apply_in_place: |tensor| tensor.leaky_relu_(0.5),
            converts_unsigned: false,
            converts_wide: false,
        },
        Case {
            name: "gelu",
            apply: |tensor| tensor.gelu(GeluApproximation::Erf),
            apply_in_place: |tensor| tensor.gelu_(GeluApproximation::Erf),
            converts_unsigned: false,
            converts_wide: false,
        },
        Case {
            name: "clamp",
            apply: |tensor| tensor.clamp(1, 3),
            apply_in_place: |tensor| tensor.clamp_(1, 3),
            converts_unsigned: false,
            converts_wide: false,
        },
    ]
}

fn kind(error: Option<TensorError>) -> Option<ErrorKind> {
    error.map(|error| error.kind())
}

/// Bits of a result of any real float dtype, widened to F32 (exact for F64 results used here).
fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .cast(&F32_DTYPE)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| {
            if value.is_nan() {
                0x7fc0_0000
            } else {
                value.to_bits()
            }
        })
        .collect()
}

macro_rules! unsigned_checks {
    ($cases:expr, $ty:ty) => {{
        let source: [$ty; 4] = [0, 1, 2, 3];
        for case in $cases {
            let name = case.name;
            let input = Tensor::from_slice(&source).unwrap();
            let result = (case.apply)(&input);
            if name == "clamp" {
                let output = result.unwrap();
                assert_eq!(output.dtype(), input.dtype());
                assert_eq!(output.to_vec::<$ty>().unwrap(), [1, 1, 2, 3]);
            } else if case.converts_unsigned {
                let converted = result.unwrap_or_else(|error| panic!("{name}: {error:?}"));
                assert_eq!(
                    converted.dtype().identity(),
                    F32_DTYPE.identity(),
                    "{name} dtype"
                );
                let wanted = (case.apply)(&input.cast(&F32_DTYPE).unwrap()).unwrap();
                assert_eq!(bits(&converted), bits(&wanted), "{name} values");
            } else {
                assert_eq!(kind(result.err()), Some(ErrorKind::Dtype), "{name} refused");
            }

            let mut target = Tensor::from_slice(&source).unwrap();
            if name == "clamp" {
                (case.apply_in_place)(&mut target).unwrap();
                assert_eq!(target.dtype(), input.dtype());
                assert_eq!(target.to_vec::<$ty>().unwrap(), [1, 1, 2, 3]);
                assert_eq!(input.to_vec::<$ty>().unwrap(), source);
            } else {
                assert_eq!(
                    kind((case.apply_in_place)(&mut target).err()),
                    Some(ErrorKind::Dtype),
                    "{name} in place"
                );
                assert_eq!(
                    target.to_vec::<$ty>().unwrap(),
                    source,
                    "{name} target whole"
                );
            }
        }
    }};
}

/// LibTorch 2.14 (`r03-03c15-probe-output.txt`): 25 operations convert u16, u32 and u64 to F32
/// and refuse the in-place form; eight refuse both forms. Clamp preserves integer dtype.
#[test]
fn unsigned_integers_follow_libtorch() {
    let all = cases();
    assert_eq!(all.len(), 34);
    assert_eq!(all.iter().filter(|case| case.converts_unsigned).count(), 25);
    unsigned_checks!(&all, u16);
    unsigned_checks!(&all, u32);
    unsigned_checks!(&all, u64);
}

/// The 128-bit integers have no LibTorch counterpart; clamp preserves their dtype, while other
/// operations refuse the in-place form and require load conversion for the functional form.
#[test]
fn the_128_bit_integers_are_refused_unless_converted_in_the_load() {
    macro_rules! wide_checks {
        ($case:expr, $ty:ty, $label:literal) => {{
            let name = $case.name;
            let source: [$ty; 3] = [0, 1, 2];
            let input = Tensor::from_slice(&source).unwrap();
            let result = ($case.apply)(&input);
            if name == "clamp" {
                let output = result.unwrap();
                assert_eq!(output.dtype(), input.dtype());
                assert_eq!(output.to_vec::<$ty>().unwrap(), [1, 1, 2]);
            } else if $case.converts_wide {
                let converted =
                    result.unwrap_or_else(|error| panic!("{name} {}: {error:?}", $label));
                assert_eq!(
                    converted.dtype().identity(),
                    F32_DTYPE.identity(),
                    "{name} {}",
                    $label
                );
                let wanted = ($case.apply)(&input.cast(&F32_DTYPE).unwrap()).unwrap();
                assert_eq!(bits(&converted), bits(&wanted), "{name} {} values", $label);
            } else {
                assert_eq!(
                    kind(result.err()),
                    Some(ErrorKind::Dtype),
                    "{name} {}",
                    $label
                );
            }

            let mut target = Tensor::from_slice(&source).unwrap();
            if name == "clamp" {
                ($case.apply_in_place)(&mut target).unwrap();
                assert_eq!(target.dtype(), input.dtype());
                assert_eq!(target.to_vec::<$ty>().unwrap(), [1, 1, 2]);
                assert_eq!(input.to_vec::<$ty>().unwrap(), source);
            } else {
                assert_eq!(
                    kind(($case.apply_in_place)(&mut target).err()),
                    Some(ErrorKind::Dtype),
                    "{name} {} in place",
                    $label
                );
                assert_eq!(
                    target.to_vec::<$ty>().unwrap(),
                    source,
                    "{name} {} whole",
                    $label
                );
            }
        }};
    }
    for case in cases() {
        wide_checks!(case, i128, "i128");
        wide_checks!(case, u128, "u128");
    }
}

fn of(dtype: &'static Dtype, values: &[f32]) -> Tensor {
    Tensor::from_slice(values).unwrap().cast(dtype).unwrap()
}

fn tracked(dtype: &'static Dtype, values: &[f32]) -> Tensor {
    of(dtype, values).requires_grad(true).unwrap()
}

/// The gradient of `sum(op(source * 1))` through the functional form.
fn functional_gradient(case: &Case, dtype: &'static Dtype, values: &[f32]) -> Vec<u32> {
    let source = tracked(dtype, values);
    let live = source.mul(&of(dtype, &[1.0; 3])).unwrap();
    (case.apply)(&live)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    bits(&source.grad().expect("gradient"))
}

/// A tracked leaf is refused and left whole, `no_grad` accepts the update, and an update of a
/// live value differentiates exactly like the functional form, on every real float dtype.
#[test]
fn in_place_gradient_state_holds_on_every_real_float_dtype() {
    let values = [0.5_f32, 2.0, 1.25];
    for dtype in [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for case in cases() {
            let name = case.name;
            let mut leaf = tracked(dtype, &values);
            assert_eq!(
                kind((case.apply_in_place)(&mut leaf).err()),
                Some(ErrorKind::Gradient),
                "{name} {dtype:?} leaf"
            );
            assert_eq!(
                bits(&leaf),
                bits(&of(dtype, &values)),
                "{name} {dtype:?} leaf whole"
            );

            let wanted = bits(&(case.apply)(&of(dtype, &values)).unwrap());
            {
                let _guard = no_grad();
                (case.apply_in_place)(&mut leaf).unwrap();
            }
            assert_eq!(bits(&leaf), wanted, "{name} {dtype:?} no_grad");

            let source = tracked(dtype, &values);
            let mut live = source.mul(&of(dtype, &[1.0; 3])).unwrap();
            (case.apply_in_place)(&mut live).unwrap();
            live.sum()
                .unwrap()
                .backward_with(BackwardOptions::new().with_retain(false))
                .unwrap();
            assert_eq!(
                bits(&source.grad().expect("gradient")),
                functional_gradient(&case, dtype, &values),
                "{name} {dtype:?} live gradient"
            );
        }
    }
}
