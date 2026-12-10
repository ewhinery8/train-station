//! R03.04: the failure declarations of the registered operations after the c to i corrections.
//!
//! `ContentTotal` means a tensor's contents never decide whether an operation fails. Two checks
//! hold that claim without a LibTorch run:
//!
//! * the catalog's `ContentFallible` set is exactly the audited table, and every total
//!   operation is a fusion-eligible one (a barrier is derived from the declaration);
//! * for every dtype of the 17 and every total elementwise operation the typed method has the
//!   same outcome (success, or the same error kind) on benign values and on the extremes of the
//!   dtype (NaN, infinities, signed zero, subnormals, MIN, MAX, negative and out-of-width
//!   shift counts). An error that remains is a domain refusal (`Dtype`), never `Execution`.

use train_station::{
    BF16_DTYPE, Bf16, Bool, C64, C128, ErrorKind, F16, FailureBehavior, FusionBarrier, Tensor,
    TensorError, default_runtime,
};

/// The operations whose declared failure is `ContentFallible`, with why (audited 2026-12-03).
/// Everything else registered must be `ContentTotal`.
const FALLIBLE: &[&str] = &[
    "cast",             // a value outside the target integer range
    "cross_entropy",    // a class index outside the classes
    "div_floor",        // integer zero divisor
    "div_trunc",        // integer zero divisor
    "fmod",             // integer zero divisor
    "fmod_scalar",      // integer zero divisor
    "gather",           // index outside the axis
    "index_select",     // index outside the axis
    "masked_scatter",   // too few source elements for the mask
    "masked_select",    // the mask is read before the output size is known
    "randint",          // sampling retry budget
    "randperm",         // sampling retry budget
    "remainder",        // integer zero divisor
    "remainder_scalar", // integer zero divisor
    "scatter",          // index outside the axis
    "scatter_add",      // index outside the axis
];

#[test]
fn the_fallible_operations_are_the_audited_table_and_the_barrier_follows() {
    let runtime = default_runtime().expect("runtime");
    let mut fallible: Vec<&str> = Vec::new();

    for operation in runtime.catalog().operations() {
        let name = operation.identity().name;
        match operation.failure() {
            FailureBehavior::ContentFallible => {
                fallible.push(name);
                assert_ne!(
                    operation.fusion_barrier(),
                    FusionBarrier::Eligible,
                    "{name}"
                );
            }
            FailureBehavior::ContentTotal => {
                assert_eq!(
                    operation.fusion_barrier(),
                    FusionBarrier::Eligible,
                    "{name}"
                );
            }
        }
    }

    fallible.sort_unstable();
    let mut expected = FALLIBLE.to_vec();
    expected.sort_unstable();

    assert_eq!(fallible, expected);
}

type Unary = fn(&Tensor) -> Result<Tensor, TensorError>;
type Binary = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;

macro_rules! unary_table {
    ($($name:ident),*) => {
        &[$((stringify!($name), (|x: &Tensor| x.$name()) as Unary)),*]
    };
}

macro_rules! binary_table {
    ($($name:ident),*) => {
        &[$((stringify!($name), (|x: &Tensor, y: &Tensor| x.$name(y)) as Binary)),*]
    };
}

const UNARY: &[(&str, Unary)] = unary_table!(
    abs,
    acos,
    acosh,
    asin,
    asinh,
    atan,
    atanh,
    bitwise_not,
    cos,
    cosh,
    erf,
    erfc,
    exp,
    exp2,
    expm1,
    isfinite,
    isinf,
    isnan,
    log,
    log10,
    log1p,
    log2,
    logical_not,
    neg,
    reciprocal,
    relu,
    rsqrt,
    sigmoid,
    sign,
    silu,
    sin,
    sinh,
    sqrt,
    square,
    tan,
    tanh
);

const BINARY: &[(&str, Binary)] = binary_table!(
    add,
    atan2,
    bitwise_and,
    bitwise_or,
    bitwise_xor,
    div,
    eq,
    ge,
    gt,
    le,
    logaddexp,
    logical_and,
    logical_or,
    lt,
    maximum,
    minimum,
    mul,
    ne,
    pow,
    shift_left,
    shift_right,
    sub
);

/// Success, or the kind of the refusal, after the deferred result is evaluated (a content
/// failure surfaces there).
fn outcome(result: Result<Tensor, TensorError>) -> Result<(), ErrorKind> {
    result
        .and_then(|tensor| tensor.eval().map(|_| ()))
        .map_err(|error| error.kind())
}

/// `(extreme values, benign values)` of one dtype, equal lengths.
fn check<T: train_station::Element + Copy>(label: &str, extreme: &[T], benign: T) {
    let hostile = Tensor::from_slice(extreme).expect("extreme tensor");
    let mirrored: Vec<T> = extreme.iter().rev().copied().collect();
    let hostile_other = Tensor::from_slice(&mirrored).expect("mirrored tensor");
    let calm = Tensor::from_slice(&vec![benign; extreme.len()]).expect("benign tensor");

    for (name, run) in UNARY {
        let (got, base) = (outcome(run(&hostile)), outcome(run(&calm)));
        assert_eq!(got, base, "{label} {name}: contents changed the outcome");
        assert_ne!(got, Err(ErrorKind::Execution), "{label} {name}");
    }

    for (name, run) in BINARY {
        let got = outcome(run(&hostile, &hostile_other));
        let base = outcome(run(&calm, &calm));
        assert_eq!(got, base, "{label} {name}: contents changed the outcome");
        assert_ne!(got, Err(ErrorKind::Execution), "{label} {name}");
    }
}

macro_rules! check_integers {
    ($($ty:ty),*) => {$(
        check::<$ty>(
            stringify!($ty),
            &[
                <$ty>::MIN,
                <$ty>::MIN.wrapping_add(1),
                (0 as $ty).wrapping_sub(1),
                0,
                1,
                <$ty>::MAX / 2,
                <$ty>::MAX - 1,
                <$ty>::MAX,
            ],
            1,
        );
    )*};
}

const FLOATS: [f64; 10] = [
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    -0.0,
    0.0,
    f64::MIN_POSITIVE / 4.0,
    f64::MAX,
    f64::MIN,
    1.0,
    -1.0,
];

#[test]
fn integer_dtypes_give_the_same_outcome_on_extreme_contents() {
    check_integers!(i8, i16, i32, i64, i128, u8, u16, u32, u64, u128);
}

#[test]
fn bool_gives_the_same_outcome_on_both_contents() {
    check::<Bool>(
        "bool",
        &[
            Bool::from_bool(false),
            Bool::from_bool(true),
            Bool::from_bool(true),
        ],
        Bool::from_bool(true),
    );
}

#[test]
fn real_float_dtypes_give_the_same_outcome_on_extreme_contents() {
    let wide: Vec<f64> = FLOATS.to_vec();
    check::<f64>("f64", &wide, 1.5);

    let narrow: Vec<f32> = FLOATS.iter().map(|&value| value as f32).collect();
    check::<f32>("f32", &narrow, 1.5);
}

#[test]
fn half_dtypes_give_the_same_outcome_on_extreme_contents() {
    let mut f16: Vec<F16> = FLOATS.iter().map(|&value| F16::from_f64(value)).collect();
    f16.push(F16::from_bits(0x0001));
    check::<F16>("f16", &f16, F16::from_f32(1.5));

    let mut bf16: Vec<Bf16> = FLOATS.iter().map(|&value| Bf16::from_f64(value)).collect();
    bf16.push(Bf16::from_bits(0x0001));
    check::<Bf16>("bf16", &bf16, Bf16::from_f32(1.5));

    assert_eq!(BF16_DTYPE.identity().name, "bf16");
}

#[test]
fn complex_dtypes_give_the_same_outcome_on_extreme_contents() {
    let mut wide = Vec::new();
    let mut narrow = Vec::new();

    for &real in &FLOATS {
        for &imaginary in &[f64::NAN, f64::INFINITY, -0.0, 1.0] {
            wide.push(C128::new(real, imaginary));
            narrow.push(C64::new(real as f32, imaginary as f32));
        }
    }

    check::<C128>("c128", &wide, C128::new(1.5, -0.5));
    check::<C64>("c64", &narrow, C64::new(1.5, -0.5));
}
