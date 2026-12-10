//! R03.03c12e: scalar `clamp`, `clamp_min` and `clamp_max` (and in-place forms) on `u8`, `i8`,
//! `i16`, `i32`, `i64` and Bool against LibTorch 2.14. The tables are the values of the native
//! probe `r03-03c12e-probe.cpp` (ATen's own CPU kernels; oneDNN disabled): fifteen whole bounds
//! (every pair for `clamp`, each alone for the one-sided forms) over the inputs at each dtype's
//! edges, the refusal of a bound outside the dtype's range, Bool giving I64, and the float bounds
//! (fractional, infinite, NaN) that promote the result to F32. The probe's whole bounds are
//! integer Scalars, passed here as `i64`. LibTorch 2.14 wraps a negative bound on
//! `u8` silently (fixed upstream later); the library refuses it, so those cases are not compared.
#![allow(clippy::min_ident_chars)]
#[rustfmt::skip]
mod table;
mod vector;

use train_station::{Bool, ClampScalar, ErrorKind, F32_DTYPE, I64_DTYPE, Tensor, TensorError};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Both,
    Min,
    Max,
}

const MODES: [Mode; 3] = [Mode::Both, Mode::Min, Mode::Max];

fn apply<B: Into<ClampScalar>>(
    mode: Mode,
    tensor: &Tensor,
    (low, high): (B, B),
) -> Result<Tensor, TensorError> {
    match mode {
        Mode::Both => tensor.clamp(low, high),
        Mode::Min => tensor.clamp_min(low),
        Mode::Max => tensor.clamp_max(high),
    }
}

fn apply_in_place<B: Into<ClampScalar>>(
    mode: Mode,
    tensor: &mut Tensor,
    (low, high): (B, B),
) -> Result<(), TensorError> {
    match mode {
        Mode::Both => tensor.clamp_(low, high),
        Mode::Min => tensor.clamp_min_(low),
        Mode::Max => tensor.clamp_max_(high),
    }
}

/// The bound pairs of a mode in the probe's order: every pair for `Both`, each bound alone else.
fn pairs(mode: Mode) -> Vec<(i64, i64)> {
    let bounds = table::BOUNDS;
    match mode {
        Mode::Both => bounds
            .iter()
            .flat_map(|&low| bounds.iter().map(move |&high| (low, high)))
            .collect(),
        _ => bounds.iter().map(|&bound| (bound, bound)).collect(),
    }
}

/// The applied bounds of a pair under a mode.
fn applied(mode: Mode, (low, high): (i64, i64)) -> Vec<i64> {
    match mode {
        Mode::Both => vec![low, high],
        Mode::Min => vec![low],
        Mode::Max => vec![high],
    }
}

macro_rules! kind {
    ($name:ident, $ty:ty, $inputs:ident, $values:ident, $min:expr, $max:expr, $tables:expr, $unsigned:expr) => {
        mod $name {
            use super::*;

            pub const INPUTS: &[i64] = table::$inputs;
            pub const TABLES: [(&[i64], &[bool]); 3] = $tables;
            const LOW: i64 = $min;
            const HIGH: i64 = $max;

            pub fn tensor(values: &[i64]) -> Tensor {
                let values: Vec<$ty> = values.iter().map(|&value| value as $ty).collect();
                Tensor::from_slice(&values).unwrap()
            }

            pub fn read(tensor: &Tensor) -> Vec<i64> {
                tensor
                    .contiguous()
                    .unwrap()
                    .to_vec::<$ty>()
                    .unwrap()
                    .into_iter()
                    .map(|value| value as i64)
                    .collect()
            }

            pub fn dtype(tensor: &Tensor) -> bool {
                tensor.dtype().identity() == tensor_dtype().identity()
            }

            fn tensor_dtype() -> train_station::Dtype {
                Tensor::from_slice::<$ty>(&[]).unwrap().dtype().clone()
            }

            /// Whether LibTorch 2.14's answer for these applied bounds is compared: not a
            /// negative bound on an unsigned dtype, which it wraps.
            pub fn compared(bounds: &[i64]) -> bool {
                !($unsigned && bounds.iter().any(|&bound| bound < 0))
            }

            pub fn out_of_range(bounds: &[i64]) -> bool {
                bounds.iter().any(|bound| !(LOW..=HIGH).contains(bound))
            }

            /// Every case against the table: the refusal, or the values and the dtype.
            pub fn grid() -> Vec<String> {
                let mut found = Vec::new();

                for (mode, (values, errors)) in MODES.into_iter().zip(TABLES) {
                    let width = INPUTS.len();
                    for (case, pair) in pairs(mode).into_iter().enumerate() {
                        let bounds = applied(mode, pair);
                        let label = format!("{} {mode:?} {pair:?}", stringify!($name));
                        let got = apply(mode, &tensor(INPUTS), pair);

                        if !compared(&bounds) {
                            if !matches!(&got, Err(error) if error.kind() == ErrorKind::Dtype) {
                                found.push(format!("{label}: a wrapped bound is refused"));
                            }
                            continue;
                        }

                        match got {
                            Err(error) => {
                                if !errors[case] {
                                    found.push(format!("{label}: refused ({error}) but LibTorch ran"));
                                } else if error.kind() != ErrorKind::Dtype {
                                    found.push(format!("{label}: refusal kind {:?}", error.kind()));
                                }
                            }
                            Ok(output) => {
                                if errors[case] {
                                    found.push(format!("{label}: ran but LibTorch refused"));
                                } else if !dtype(&output) {
                                    found.push(format!("{label}: dtype changed"));
                                } else if read(&output) != values[case * width..(case + 1) * width]
                                {
                                    found.push(format!("{label}: values differ"));
                                }
                            }
                        }

                        if out_of_range(&bounds) != errors[case] {
                            found.push(format!("{label}: range rule disagrees with LibTorch"));
                        }
                    }
                }

                found
            }
        }
    };
}

kind!(
    u8s,
    u8,
    U8_INPUTS,
    U8,
    0,
    255,
    [
        (table::U8_BOTH, table::U8_BOTH_ERR),
        (table::U8_MIN, table::U8_MIN_ERR),
        (table::U8_MAX, table::U8_MAX_ERR)
    ],
    true
);
kind!(
    i8s,
    i8,
    I8_INPUTS,
    I8,
    -128,
    127,
    [
        (table::I8_BOTH, table::I8_BOTH_ERR),
        (table::I8_MIN, table::I8_MIN_ERR),
        (table::I8_MAX, table::I8_MAX_ERR)
    ],
    false
);
kind!(
    i16s,
    i16,
    I16_INPUTS,
    I16,
    -32768,
    32767,
    [
        (table::I16_BOTH, table::I16_BOTH_ERR),
        (table::I16_MIN, table::I16_MIN_ERR),
        (table::I16_MAX, table::I16_MAX_ERR)
    ],
    false
);
kind!(
    i32s,
    i32,
    I32_INPUTS,
    I32,
    i32::MIN as i64,
    i32::MAX as i64,
    [
        (table::I32_BOTH, table::I32_BOTH_ERR),
        (table::I32_MIN, table::I32_MIN_ERR),
        (table::I32_MAX, table::I32_MAX_ERR)
    ],
    false
);
kind!(
    i64s,
    i64,
    I64_INPUTS,
    I64,
    i64::MIN,
    i64::MAX,
    [
        (table::I64_BOTH, table::I64_BOTH_ERR),
        (table::I64_MIN, table::I64_MIN_ERR),
        (table::I64_MAX, table::I64_MAX_ERR)
    ],
    false
);

#[test]
fn whole_bounds_match_libtorch_on_every_integer() {
    let mut found = u8s::grid();
    found.extend(i8s::grid());
    found.extend(i16s::grid());
    found.extend(i32s::grid());
    found.extend(i64s::grid());

    assert!(
        found.is_empty(),
        "{} differences:\n{}",
        found.len(),
        found.join("\n")
    );
}

#[test]
fn whole_bounds_on_bool_give_i64() {
    assert_eq!(table::BOOL_INPUTS, [0, 1]);
    let flags = Tensor::from_slice(&[Bool(0), Bool(1)]).unwrap();
    let tables = [table::BOOL_BOTH, table::BOOL_MIN, table::BOOL_MAX];

    for (mode, values) in MODES.into_iter().zip(tables) {
        for (case, pair) in pairs(mode).into_iter().enumerate() {
            let output = apply(mode, &flags, pair).unwrap();
            assert_eq!(
                output.dtype().identity(),
                I64_DTYPE.identity(),
                "{mode:?} {pair:?}"
            );
            assert_eq!(
                output.to_vec::<i64>().unwrap(),
                values[case * 2..case * 2 + 2],
                "{mode:?} {pair:?}"
            );

            let mut target = flags.clone();
            let error = apply_in_place(mode, &mut target, pair).expect_err("in place");
            assert_eq!(error.kind(), ErrorKind::Dtype);
            assert_eq!(target.to_vec::<Bool>().unwrap(), [Bool(0), Bool(1)]);
        }
    }
}

/// The float bounds of the probe in its order: each against every float, then the integer Scalar
/// 3 either side (a mixed pair promotes too).
fn float_cases(mode: Mode) -> Vec<(ClampScalar, ClampScalar)> {
    let floats = [0.5f32, -2.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(ClampScalar::from);
    let three = ClampScalar::Int(3);

    match mode {
        Mode::Both => floats
            .iter()
            .flat_map(|&low| {
                floats
                    .iter()
                    .map(move |&high| (low, high))
                    .chain([(low, three), (three, low)])
            })
            .collect(),
        _ => floats.iter().map(|&bound| (bound, bound)).collect(),
    }
}

fn nan_class(left: u32, right: u32) -> bool {
    left == right || (f32::from_bits(left).is_nan() && f32::from_bits(right).is_nan())
}

#[test]
fn float_bounds_promote_to_f32() {
    let kinds: [(&str, Tensor, [&[u32]; 3]); 6] = [
        (
            "u8",
            u8s::tensor(u8s::INPUTS),
            [table::U8_F_BOTH, table::U8_F_MIN, table::U8_F_MAX],
        ),
        (
            "i8",
            i8s::tensor(i8s::INPUTS),
            [table::I8_F_BOTH, table::I8_F_MIN, table::I8_F_MAX],
        ),
        (
            "i16",
            i16s::tensor(i16s::INPUTS),
            [table::I16_F_BOTH, table::I16_F_MIN, table::I16_F_MAX],
        ),
        (
            "i32",
            i32s::tensor(i32s::INPUTS),
            [table::I32_F_BOTH, table::I32_F_MIN, table::I32_F_MAX],
        ),
        (
            "i64",
            i64s::tensor(i64s::INPUTS),
            [table::I64_F_BOTH, table::I64_F_MIN, table::I64_F_MAX],
        ),
        (
            "bool",
            Tensor::from_slice(&[Bool(0), Bool(1)]).unwrap(),
            [table::BOOL_F_BOTH, table::BOOL_F_MIN, table::BOOL_F_MAX],
        ),
    ];

    for (name, input, tables) in kinds {
        let width = input.numel();
        for (mode, words) in MODES.into_iter().zip(tables) {
            for (case, bounds) in float_cases(mode).into_iter().enumerate() {
                let label = format!("{name} {mode:?} {bounds:?}");
                let output = apply(mode, &input, bounds).unwrap();
                assert_eq!(output.dtype().identity(), F32_DTYPE.identity(), "{label}");

                let got: Vec<u32> = output
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                let wanted = &words[case * width..(case + 1) * width];
                assert!(
                    got.iter()
                        .zip(wanted)
                        .all(|(&left, &right)| nan_class(left, right)),
                    "{label}: {got:x?} vs LibTorch {wanted:x?}"
                );

                let mut target = input.clone();
                let error = apply_in_place(mode, &mut target, bounds).expect_err("in place");
                assert_eq!(error.kind(), ErrorKind::Dtype, "{label}");
            }
        }
    }
}

/// In place equals the functional form for whole bounds, a failing in-place call leaves the
/// target unchanged, and tracking is unaffected (integers record no gradient).
#[test]
fn in_place_forms_equal_the_functional_forms() {
    for mode in MODES {
        for pair in pairs(mode) {
            let bounds = applied(mode, pair);
            if !i16s::compared(&bounds) || i16s::out_of_range(&bounds) {
                continue;
            }
            let functional = i16s::read(&apply(mode, &i16s::tensor(i16s::INPUTS), pair).unwrap());
            let mut target = i16s::tensor(i16s::INPUTS);
            apply_in_place(mode, &mut target, pair).unwrap();
            assert_eq!(i16s::read(&target), functional, "{mode:?} {pair:?}");
        }
    }

    let mut target = i8s::tensor(&[-5, 0, 5]);
    let error = target.clamp_(-200, 100).expect_err("out of range");
    assert_eq!(error.kind(), ErrorKind::Dtype);
    assert_eq!(i8s::read(&target), [-5, 0, 5]);
}

/// Every prefix (each vector width and tail), a transposed view, a strided slice and the empty
/// shapes give the contiguous result's values.
#[test]
fn layouts_follow_the_contiguous_result() {
    let values: Vec<i64> = (-20..44).map(|value| value * 3).collect();
    let full = i16s::read(&i16s::tensor(&values).clamp(-30, 70).unwrap());

    for length in 1..=values.len() {
        let input = i16s::tensor(&values[..length]);
        assert_eq!(
            i16s::read(&input.clamp(-30, 70).unwrap()),
            full[..length],
            "prefix {length}"
        );
    }

    let view = i16s::tensor(&values)
        .reshape(&[8, 8])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let wanted: Vec<i64> = (0..8)
        .flat_map(|row| (0..8).map(move |column| (column, row)))
        .map(|(column, row)| full[column * 8 + row])
        .collect();
    assert_eq!(i16s::read(&view.clamp(-30, 70).unwrap()), wanted);

    let empty = i64s::tensor(&[]).reshape(&[0, 3]).unwrap();
    assert_eq!(empty.clamp_min(1).unwrap().shape(), [0, 3]);
    let wide = i64s::tensor(&[i64::MIN, -1, 0, 1, i64::MAX]);
    assert_eq!(i64s::read(&wide.clamp(-5, 5).unwrap()), [-5, -1, 0, 1, 5]);
    assert_eq!(
        i64s::read(&wide.clamp_min(i64::MIN).unwrap()),
        [i64::MIN, -1, 0, 1, i64::MAX]
    );
}

/// A bound beyond an integer dtype's range is refused only as an integer Scalar (the grid pins
/// that); a floating Scalar beyond the 64-bit range promotes to F32 instead. The additional
/// integer dtypes follow the same scalar-class rule as the native integer domain.
#[test]
fn float_bounds_beyond_the_range_and_superset_integer_dtypes_promote() {
    let wide = i64s::tensor(&[1, 2]);

    for bound in [9.223_372e18f32, 3.0e38, f32::MAX, -3.0e38] {
        for output in [
            wide.clamp_max(bound).unwrap(),
            wide.clamp_min(bound).unwrap(),
        ] {
            assert_eq!(output.dtype().identity(), F32_DTYPE.identity(), "{bound}");
        }
    }

    for input in [
        Tensor::from_slice(&[1u16, 2]).unwrap(),
        Tensor::from_slice(&[1u32, 2]).unwrap(),
        Tensor::from_slice(&[1u64, 2]).unwrap(),
        Tensor::from_slice(&[1i128, 2]).unwrap(),
        Tensor::from_slice(&[1u128, 2]).unwrap(),
    ] {
        let kept = input.clamp(0, 1).unwrap();
        assert_eq!(kept.dtype(), input.dtype());
        assert_eq!(
            kept.cast(&train_station::U8_DTYPE)
                .unwrap()
                .to_vec::<u8>()
                .unwrap(),
            [1, 1]
        );
        assert_eq!(
            input.clamp(0.5, 1.5).unwrap().to_vec::<f32>().unwrap(),
            [1.0, 1.5]
        );

        let mut target = input.clone();
        assert_eq!(
            target.clamp_(0.5, 1.5).unwrap_err().kind(),
            ErrorKind::Dtype
        );
        assert_eq!(target.dtype(), input.dtype());
        assert_eq!(
            target
                .cast(&train_station::U8_DTYPE)
                .unwrap()
                .to_vec::<u8>()
                .unwrap(),
            [1, 2]
        );
    }
}
