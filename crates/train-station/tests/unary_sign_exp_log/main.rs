//! R03.03c01: `abs`, `sign`, `neg`, `square`, `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`,
//! `log1p` and their underscore forms against LibTorch 2.14 at the public contract on F32. The
//! tables are the F32 bit patterns of the native probe `r03-03c01-probe.cpp` over a 31-value
//! special-value grid (infinities, NaN, both zeros, subnormals, the overflow and underflow edges
//! of the exponentials, the neighbors of 1 and -1) at six seeds (finite, signed zero, infinite,
//! NaN, negative and a large finite). A finite value or gradient must agree within a few ULP;
//! zeros, infinities and NaN classes agree exactly, including the sign of a zero.
//!
//! Also here: the in-place forms equal the functional forms bit for bit, every other dtype of the
//! ten F32-only operations is refused without touching the target (LibTorch accepts them; the
//! recorded domain gap of R03.03c01c to c01e), a tracked leaf is refused, and non-contiguous and
//! empty inputs differentiate like the contiguous grid.
#![allow(clippy::min_ident_chars)]
mod int_promote;
mod refusals;
mod tables;

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, BackwardOptions, C64_DTYPE, C128_DTYPE, CastMode, CastOptions, Dtype,
    ErrorKind, F16_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, SliceRange, Tensor,
    TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, no_grad,
};

use tables::{
    ABS_GRAD_0, ABS_GRAD_1, ABS_GRAD_2, ABS_GRAD_3, ABS_GRAD_4, ABS_GRAD_5, ABS_VALUE, EXP_GRAD_0,
    EXP_GRAD_1, EXP_GRAD_2, EXP_GRAD_3, EXP_GRAD_4, EXP_GRAD_5, EXP_VALUE, EXP2_GRAD_0,
    EXP2_GRAD_1, EXP2_GRAD_2, EXP2_GRAD_3, EXP2_GRAD_4, EXP2_GRAD_5, EXP2_VALUE, EXPM1_GRAD_0,
    EXPM1_GRAD_1, EXPM1_GRAD_2, EXPM1_GRAD_3, EXPM1_GRAD_4, EXPM1_GRAD_5, EXPM1_VALUE, LOG_GRAD_0,
    LOG_GRAD_1, LOG_GRAD_2, LOG_GRAD_3, LOG_GRAD_4, LOG_GRAD_5, LOG_VALUE, LOG1P_GRAD_0,
    LOG1P_GRAD_1, LOG1P_GRAD_2, LOG1P_GRAD_3, LOG1P_GRAD_4, LOG1P_GRAD_5, LOG1P_VALUE, LOG2_GRAD_0,
    LOG2_GRAD_1, LOG2_GRAD_2, LOG2_GRAD_3, LOG2_GRAD_4, LOG2_GRAD_5, LOG2_VALUE, LOG10_GRAD_0,
    LOG10_GRAD_1, LOG10_GRAD_2, LOG10_GRAD_3, LOG10_GRAD_4, LOG10_GRAD_5, LOG10_VALUE, NEG_GRAD_0,
    NEG_GRAD_1, NEG_GRAD_2, NEG_GRAD_3, NEG_GRAD_4, NEG_GRAD_5, NEG_VALUE, SEEDS, SIGN_GRAD_0,
    SIGN_GRAD_1, SIGN_GRAD_2, SIGN_GRAD_3, SIGN_GRAD_4, SIGN_GRAD_5, SIGN_VALUE, SQUARE_GRAD_0,
    SQUARE_GRAD_1, SQUARE_GRAD_2, SQUARE_GRAD_3, SQUARE_GRAD_4, SQUARE_GRAD_5, SQUARE_VALUE,
    VALUES,
};

type Functional = fn(&Tensor) -> Result<Tensor, TensorError>;
type InPlace = fn(&mut Tensor) -> Result<(), TensorError>;

/// One operation under test with its LibTorch tables.
struct Case {
    name: &'static str,
    apply: Functional,
    apply_in_place: Option<InPlace>,
    /// The ULP distance a finite value or gradient may differ from LibTorch's.
    ulps: u32,
    value: &'static [u32],
    grads: [&'static [u32]; 6],
}

fn cases() -> [Case; 11] {
    [
        Case {
            name: "abs",
            apply: Tensor::abs,
            apply_in_place: Some(Tensor::abs_),
            ulps: 0,
            value: ABS_VALUE,
            grads: [
                ABS_GRAD_0, ABS_GRAD_1, ABS_GRAD_2, ABS_GRAD_3, ABS_GRAD_4, ABS_GRAD_5,
            ],
        },
        Case {
            name: "sign",
            apply: Tensor::sign,
            apply_in_place: Some(Tensor::sign_),
            ulps: 0,
            value: SIGN_VALUE,
            grads: [
                SIGN_GRAD_0,
                SIGN_GRAD_1,
                SIGN_GRAD_2,
                SIGN_GRAD_3,
                SIGN_GRAD_4,
                SIGN_GRAD_5,
            ],
        },
        Case {
            name: "neg",
            apply: Tensor::neg,
            apply_in_place: Some(Tensor::neg_),
            ulps: 0,
            value: NEG_VALUE,
            grads: [
                NEG_GRAD_0, NEG_GRAD_1, NEG_GRAD_2, NEG_GRAD_3, NEG_GRAD_4, NEG_GRAD_5,
            ],
        },
        Case {
            name: "square",
            apply: Tensor::square,
            apply_in_place: Some(Tensor::square_),
            ulps: 1,
            value: SQUARE_VALUE,
            grads: [
                SQUARE_GRAD_0,
                SQUARE_GRAD_1,
                SQUARE_GRAD_2,
                SQUARE_GRAD_3,
                SQUARE_GRAD_4,
                SQUARE_GRAD_5,
            ],
        },
        Case {
            name: "exp",
            apply: Tensor::exp,
            apply_in_place: Some(Tensor::exp_),
            ulps: 4,
            value: EXP_VALUE,
            grads: [
                EXP_GRAD_0, EXP_GRAD_1, EXP_GRAD_2, EXP_GRAD_3, EXP_GRAD_4, EXP_GRAD_5,
            ],
        },
        Case {
            name: "exp2",
            apply: Tensor::exp2,
            apply_in_place: Some(Tensor::exp2_),
            ulps: 4,
            value: EXP2_VALUE,
            grads: [
                EXP2_GRAD_0,
                EXP2_GRAD_1,
                EXP2_GRAD_2,
                EXP2_GRAD_3,
                EXP2_GRAD_4,
                EXP2_GRAD_5,
            ],
        },
        Case {
            name: "expm1",
            apply: Tensor::expm1,
            apply_in_place: Some(Tensor::expm1_),
            ulps: 4,
            value: EXPM1_VALUE,
            grads: [
                EXPM1_GRAD_0,
                EXPM1_GRAD_1,
                EXPM1_GRAD_2,
                EXPM1_GRAD_3,
                EXPM1_GRAD_4,
                EXPM1_GRAD_5,
            ],
        },
        Case {
            name: "log",
            apply: Tensor::log,
            apply_in_place: Some(Tensor::log_),
            ulps: 4,
            value: LOG_VALUE,
            grads: [
                LOG_GRAD_0, LOG_GRAD_1, LOG_GRAD_2, LOG_GRAD_3, LOG_GRAD_4, LOG_GRAD_5,
            ],
        },
        Case {
            name: "log2",
            apply: Tensor::log2,
            apply_in_place: Some(Tensor::log2_),
            ulps: 4,
            value: LOG2_VALUE,
            grads: [
                LOG2_GRAD_0,
                LOG2_GRAD_1,
                LOG2_GRAD_2,
                LOG2_GRAD_3,
                LOG2_GRAD_4,
                LOG2_GRAD_5,
            ],
        },
        Case {
            name: "log10",
            apply: Tensor::log10,
            apply_in_place: Some(Tensor::log10_),
            ulps: 4,
            value: LOG10_VALUE,
            grads: [
                LOG10_GRAD_0,
                LOG10_GRAD_1,
                LOG10_GRAD_2,
                LOG10_GRAD_3,
                LOG10_GRAD_4,
                LOG10_GRAD_5,
            ],
        },
        Case {
            name: "log1p",
            apply: Tensor::log1p,
            apply_in_place: Some(Tensor::log1p_),
            ulps: 4,
            value: LOG1P_VALUE,
            grads: [
                LOG1P_GRAD_0,
                LOG1P_GRAD_1,
                LOG1P_GRAD_2,
                LOG1P_GRAD_3,
                LOG1P_GRAD_4,
                LOG1P_GRAD_5,
            ],
        },
    ]
}

/// `actual` agrees with the LibTorch word: NaN with NaN, an infinity or a zero bit for bit, a
/// finite value within `limit` ULP and of the same sign.
fn agrees(actual: f32, word: u32, limit: u32) -> bool {
    let wanted = f32::from_bits(word);

    if wanted.is_nan() {
        return actual.is_nan();
    }

    if wanted.is_infinite() || wanted == 0.0 {
        return actual.to_bits() == word;
    }

    actual.is_sign_negative() == wanted.is_sign_negative()
        && actual.is_finite()
        && actual.to_bits().abs_diff(wanted.to_bits()) <= limit
}

/// A label for a comparison and the ULP distance a finite value may differ by.
struct Check<'a> {
    label: &'a str,
    limit: u32,
}

impl Check<'_> {
    /// Assert every element of `actual` agrees with its LibTorch word, naming each difference.
    fn agrees(&self, actual: &[f32], wanted: &[u32]) {
        let (label, limit) = (self.label, self.limit);
        assert_eq!(actual.len(), wanted.len(), "{label}: length");

        let wrong: Vec<String> = actual
            .iter()
            .zip(wanted)
            .zip(VALUES.iter().cycle())
            .enumerate()
            .filter(|&(_, ((&got, &word), _))| !agrees(got, word, limit))
            .map(|(index, ((&got, &word), &input))| {
                format!(
                    "[{index}] x={:?} {got:?} ({:#010x}) vs {:?} ({word:#010x})",
                    f32::from_bits(input),
                    got.to_bits(),
                    f32::from_bits(word)
                )
            })
            .collect();

        assert!(
            wrong.is_empty(),
            "{label}: {} differ from LibTorch: {}",
            wrong.len(),
            wrong.join("; ")
        );
    }
}

fn tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values).unwrap().reshape(shape).unwrap()
}

fn tracked(values: &[f32], shape: &[usize]) -> Tensor {
    tensor(values, shape).requires_grad(true).unwrap()
}

fn backward(output: &Tensor, seed: &[f32]) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(tensor(seed, output.shape()))
                .with_retain(false),
        )
        .unwrap();
}

fn gradient(tensor: &Tensor) -> Vec<f32> {
    tensor.grad().expect("gradient").to_vec::<f32>().unwrap()
}

fn grid() -> Vec<f32> {
    VALUES.iter().map(|&word| f32::from_bits(word)).collect()
}

/// The value and the gradient at each of the six seeds over the grid agree with LibTorch.
#[test]
fn grid_values_and_seeded_gradients_match_libtorch() {
    let values = grid();

    for case in cases() {
        let name = case.name;
        let output = (case.apply)(&tensor(&values, &[values.len()])).unwrap();

        Check {
            label: &format!("{name} value"),
            limit: case.ulps,
        }
        .agrees(&output.to_vec::<f32>().unwrap(), case.value);

        for (index, &seed_word) in SEEDS.iter().enumerate() {
            let seed = vec![f32::from_bits(seed_word); values.len()];
            let input = tracked(&values, &[values.len()]);
            backward(&(case.apply)(&input).unwrap(), &seed);

            Check {
                label: &format!("{name} seed {:?}", f32::from_bits(seed_word)),
                limit: case.ulps,
            }
            .agrees(&gradient(&input), case.grads[index]);
        }
    }
}

/// An underscore form publishes the functional form's exact bits, and an in-place update of a
/// value that is the output of another operation differentiates like the functional form.
#[test]
fn in_place_forms_equal_the_functional_forms() {
    let values = grid();

    for case in cases() {
        let name = case.name;
        let Some(in_place) = case.apply_in_place else {
            continue;
        };

        let wanted = (case.apply)(&tensor(&values, &[values.len()]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        let mut target = tensor(&values, &[values.len()]);
        in_place(&mut target).unwrap();
        let actual = target.to_vec::<f32>().unwrap();
        let same = actual
            .iter()
            .zip(&wanted)
            .all(|(&a, &b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));

        assert!(
            same,
            "{name}: the in-place bits differ from the functional bits"
        );

        let source = tracked(&values, &[values.len()]);
        let mut live = source.mul(&Tensor::scalar(1.0_f32).unwrap()).unwrap();
        in_place(&mut live).unwrap();
        let seed = vec![1.5_f32; values.len()];
        backward(&live, &seed);
        Check {
            label: &format!("{name} in-place gradient"),
            limit: case.ulps,
        }
        .agrees(&gradient(&source), case.grads[0]);
    }
}

/// The nine-element rank, a transposed view and an offset slice of the grid differentiate like the
/// contiguous grid, and the empty shapes give empty values and zero-length gradients.
#[test]
fn rank_nine_views_and_empty_inputs_follow_the_grid() {
    let values = grid();
    let width = values.len();

    for case in cases() {
        let name = case.name;
        let nine = [width, 1, 1, 1, 1, 1, 1, 1, 1];
        let input = tracked(&values, &nine);
        let output = (case.apply)(&input).unwrap();
        assert_eq!(output.shape(), nine, "{name}");
        backward(&output, &vec![1.5; width]);

        Check {
            label: &format!("{name} rank nine"),
            limit: case.ulps,
        }
        .agrees(&gradient(&input), case.grads[0]);

        // A transposed [31, 1] view and a one-element offset slice read through their strides.
        let column = tracked(&values, &[1, width]);
        let transposed = column.transpose(0, 1).unwrap();
        let output = (case.apply)(&transposed).unwrap();

        Check {
            label: &format!("{name} transposed value"),
            limit: case.ulps,
        }
        .agrees(&output.to_vec::<f32>().unwrap(), case.value);

        backward(&output, &vec![1.5; width]);
        Check {
            label: &format!("{name} transposed gradient"),
            limit: case.ulps,
        }
        .agrees(&gradient(&column), case.grads[0]);

        let padded: Vec<f32> = std::iter::once(7.0).chain(values.iter().copied()).collect();
        let base = tensor(&padded, &[width + 1]);
        let window = base.slice(0, SliceRange::new(1, width + 1)).unwrap();

        Check {
            label: &format!("{name} offset value"),
            limit: case.ulps,
        }
        .agrees(
            &(case.apply)(&window).unwrap().to_vec::<f32>().unwrap(),
            case.value,
        );

        for shape in [&[0_usize][..], &[2, 0, 3], &[0, 1]] {
            let empty = tracked(&[], shape);
            let output = (case.apply)(&empty).unwrap();
            assert_eq!(output.shape(), shape, "{name} {shape:?}");
            assert!(output.to_vec::<f32>().unwrap().is_empty());
            output.sum().unwrap().backward().unwrap();
            assert_eq!(empty.grad().unwrap().shape(), shape, "{name} {shape:?}");
        }
    }
}
