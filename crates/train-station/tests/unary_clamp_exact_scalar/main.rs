//! R03.03c12e: the exact Scalar kinds of `clamp`, `clamp_min` and `clamp_max` against LibTorch
//! 2.14 (tables from the native probe `r03-03c12e-exact-probe.cpp`, oneDNN disabled): a 64-bit
//! integer Scalar beyond 2^53 stays exact on I64 and is converted directly (not through a double)
//! for F32, and a whole-valued floating Scalar, or a mixed pair, promotes an integer or Bool tensor
//! to F32 like any floating Scalar.
#![allow(clippy::min_ident_chars)]
#[rustfmt::skip]
mod table;

use train_station::{Bool, ClampScalar, ErrorKind, F32_DTYPE, Tensor, TensorError};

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

/// The exact-bound pairs of a mode in the probe's order: every pair for `Both`, else each alone.
fn bound_pairs(mode: Mode) -> Vec<(i64, i64)> {
    let bounds = table::BOUNDS;
    match mode {
        Mode::Both => bounds
            .iter()
            .flat_map(|&low| bounds.iter().map(move |&high| (low, high)))
            .collect(),
        _ => bounds.iter().map(|&bound| (bound, bound)).collect(),
    }
}

fn mode_tables<T: Copy>(tables: [&'static [T]; 3], mode: Mode) -> &'static [T] {
    tables[MODES
        .iter()
        .position(|&candidate| candidate == mode)
        .unwrap()]
}

#[test]
fn integer_bounds_beyond_2_pow_53_stay_exact_on_i64() {
    let input = Tensor::from_slice(table::INT_INPUTS).unwrap();
    let width = table::INT_INPUTS.len();

    for mode in MODES {
        let wanted = mode_tables([table::I64_BOTH, table::I64_MIN, table::I64_MAX], mode);

        for (case, pair) in bound_pairs(mode).into_iter().enumerate() {
            let output = apply(mode, &input, pair).unwrap().to_vec::<i64>().unwrap();
            assert_eq!(
                output,
                wanted[case * width..(case + 1) * width],
                "{mode:?} {pair:?}"
            );
        }
    }
}

#[test]
fn integer_bounds_on_float_tensors_convert_as_aten() {
    let doubles: Vec<f64> = table::FLOAT_INPUTS
        .iter()
        .map(|&bits| f64::from_bits(bits))
        .collect();
    let singles: Vec<f32> = doubles.iter().map(|&value| value as f32).collect();
    let wide = Tensor::from_slice(&doubles).unwrap();
    let narrow = Tensor::from_slice(&singles).unwrap();
    let width = doubles.len();

    for mode in MODES {
        let wide_words = mode_tables([table::F64_BOTH, table::F64_MIN, table::F64_MAX], mode);
        let narrow_words = mode_tables([table::F32_BOTH, table::F32_MIN, table::F32_MAX], mode);

        for (case, pair) in bound_pairs(mode).into_iter().enumerate() {
            let label = format!("{mode:?} {pair:?}");
            let got: Vec<u64> = apply(mode, &wide, pair)
                .unwrap()
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect();
            assert_eq!(
                got,
                wide_words[case * width..(case + 1) * width],
                "f64 {label}"
            );

            let got: Vec<u32> = apply(mode, &narrow, pair)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                got,
                narrow_words[case * width..(case + 1) * width],
                "f32 {label}"
            );
        }
    }
}

/// The promoting pairs of the probe in its order: each floating Scalar against every Scalar
/// (`Both`, the integer 2 only against a floating one), then each floating Scalar alone.
fn promoting_pairs(mode: Mode) -> Vec<(ClampScalar, ClampScalar)> {
    let three = ClampScalar::Float(3.0);
    let minus_five = ClampScalar::Float(-5.0);
    let two = ClampScalar::Int(2);

    match mode {
        Mode::Both => [three, minus_five, two]
            .into_iter()
            .flat_map(|low| {
                [three, minus_five, two]
                    .into_iter()
                    .map(move |high| (low, high))
            })
            .filter(|(low, high)| !(low.is_integer() && high.is_integer()))
            .collect(),
        _ => [three, minus_five]
            .into_iter()
            .map(|bound| (bound, bound))
            .collect(),
    }
}

#[test]
fn whole_valued_floating_scalars_promote_to_f32() {
    assert_eq!(table::SMALL_INPUTS, [0, 1, 2, 3, 4, 100]);
    let tensors: Vec<(&str, Tensor, [&[u32]; 3])> = vec![
        (
            "u8",
            Tensor::from_slice(&[0u8, 1, 2, 3, 4, 100]).unwrap(),
            [table::U8_P_BOTH, table::U8_P_MIN, table::U8_P_MAX],
        ),
        (
            "i8",
            Tensor::from_slice(&[0i8, 1, 2, 3, 4, 100]).unwrap(),
            [table::I8_P_BOTH, table::I8_P_MIN, table::I8_P_MAX],
        ),
        (
            "i16",
            Tensor::from_slice(&[0i16, 1, 2, 3, 4, 100]).unwrap(),
            [table::I16_P_BOTH, table::I16_P_MIN, table::I16_P_MAX],
        ),
        (
            "i32",
            Tensor::from_slice(&[0i32, 1, 2, 3, 4, 100]).unwrap(),
            [table::I32_P_BOTH, table::I32_P_MIN, table::I32_P_MAX],
        ),
        (
            "i64",
            Tensor::from_slice(&[0i64, 1, 2, 3, 4, 100]).unwrap(),
            [table::I64_P_BOTH, table::I64_P_MIN, table::I64_P_MAX],
        ),
        (
            "bool",
            Tensor::from_slice(&[Bool(0), Bool(1)]).unwrap(),
            [table::BOOL_P_BOTH, table::BOOL_P_MIN, table::BOOL_P_MAX],
        ),
    ];

    for (name, input, tables) in tensors {
        let width = input.numel();

        for (mode, words) in MODES.into_iter().zip(tables) {
            for (case, pair) in promoting_pairs(mode).into_iter().enumerate() {
                let label = format!("{name} {mode:?} {pair:?}");
                let output = apply(mode, &input, pair).unwrap();
                assert_eq!(output.dtype().identity(), F32_DTYPE.identity(), "{label}");

                let got: Vec<u32> = output
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(got, words[case * width..(case + 1) * width], "{label}");

                let mut target = input.clone();
                let result = match mode {
                    Mode::Both => target.clamp_(pair.0, pair.1),
                    Mode::Min => target.clamp_min_(pair.0),
                    Mode::Max => target.clamp_max_(pair.1),
                };
                let Err(error) = result else {
                    panic!("{label}: in place must be refused");
                };
                assert_eq!(error.kind(), ErrorKind::Dtype, "{label}");
            }
        }
    }
}

/// The same value as a float Scalar and as an integer Scalar differ only in the result dtype, and
/// an integer Scalar outside a narrow dtype's range is still refused.
#[test]
fn scalar_kind_alone_decides_the_dtype() {
    let input = Tensor::from_slice(&[1i16, 5, 9]).unwrap();

    let kept = input.clamp(2, 6).unwrap();
    assert_eq!(kept.to_vec::<i16>().unwrap(), [2, 5, 6]);

    let promoted = input.clamp(2.0, 6.0).unwrap();
    assert_eq!(promoted.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(promoted.to_vec::<f32>().unwrap(), [2.0, 5.0, 6.0]);

    let Err(refused) = input.clamp_min(40_000) else {
        panic!("a bound beyond i16 is refused");
    };
    assert_eq!(refused.kind(), ErrorKind::Dtype);
}
