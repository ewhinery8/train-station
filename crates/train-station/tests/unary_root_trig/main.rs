//! R03.03c04: `sqrt`, `rsqrt`, `reciprocal`, `sin`, `cos`, `tan` and their underscore forms against
//! LibTorch 2.14 at the public contract on F32. The tables are the F32 bit patterns of the native
//! probe `r03-03c04-probe.cpp` over a 39-value special grid (infinities, NaN, both zeros,
//! subnormals, the neighbors of 1 and -1, multiples of pi, the tan poles and arguments up to
//! `f32::MAX` for the trigonometric reduction) at six seeds (finite, signed zero, infinite, NaN,
//! negative and a large finite). A finite value or gradient must agree within a few ULP; zeros,
//! infinities and NaN classes agree exactly, including the sign of a zero.
//!
//! Also here: the in-place forms equal the functional forms bit for bit, a tracked leaf is
//! refused, and non-contiguous and empty inputs differentiate like the contiguous grid.
#![allow(clippy::min_ident_chars)]
mod tables;

use train_station::{BackwardOptions, ErrorKind, SliceRange, Tensor, TensorError, no_grad};

use tables::{
    COS_GRAD_0, COS_GRAD_1, COS_GRAD_2, COS_GRAD_3, COS_GRAD_4, COS_GRAD_5, COS_VALUE,
    RECIPROCAL_GRAD_0, RECIPROCAL_GRAD_1, RECIPROCAL_GRAD_2, RECIPROCAL_GRAD_3, RECIPROCAL_GRAD_4,
    RECIPROCAL_GRAD_5, RECIPROCAL_VALUE, RSQRT_GRAD_0, RSQRT_GRAD_1, RSQRT_GRAD_2, RSQRT_GRAD_3,
    RSQRT_GRAD_4, RSQRT_GRAD_5, RSQRT_VALUE, SEEDS, SIN_GRAD_0, SIN_GRAD_1, SIN_GRAD_2, SIN_GRAD_3,
    SIN_GRAD_4, SIN_GRAD_5, SIN_VALUE, SQRT_GRAD_0, SQRT_GRAD_1, SQRT_GRAD_2, SQRT_GRAD_3,
    SQRT_GRAD_4, SQRT_GRAD_5, SQRT_VALUE, TAN_GRAD_0, TAN_GRAD_1, TAN_GRAD_2, TAN_GRAD_3,
    TAN_GRAD_4, TAN_GRAD_5, TAN_VALUE, VALUES,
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

fn cases() -> [Case; 6] {
    [
        Case {
            name: "sqrt",
            apply: Tensor::sqrt,
            apply_in_place: Some(Tensor::sqrt_),
            ulps: 0,
            value: SQRT_VALUE,
            grads: [
                SQRT_GRAD_0,
                SQRT_GRAD_1,
                SQRT_GRAD_2,
                SQRT_GRAD_3,
                SQRT_GRAD_4,
                SQRT_GRAD_5,
            ],
        },
        Case {
            name: "rsqrt",
            apply: Tensor::rsqrt,
            apply_in_place: Some(Tensor::rsqrt_),
            ulps: 4,
            value: RSQRT_VALUE,
            grads: [
                RSQRT_GRAD_0,
                RSQRT_GRAD_1,
                RSQRT_GRAD_2,
                RSQRT_GRAD_3,
                RSQRT_GRAD_4,
                RSQRT_GRAD_5,
            ],
        },
        Case {
            name: "reciprocal",
            apply: Tensor::reciprocal,
            apply_in_place: Some(Tensor::reciprocal_),
            ulps: 2,
            value: RECIPROCAL_VALUE,
            grads: [
                RECIPROCAL_GRAD_0,
                RECIPROCAL_GRAD_1,
                RECIPROCAL_GRAD_2,
                RECIPROCAL_GRAD_3,
                RECIPROCAL_GRAD_4,
                RECIPROCAL_GRAD_5,
            ],
        },
        Case {
            name: "sin",
            apply: Tensor::sin,
            apply_in_place: Some(Tensor::sin_),
            ulps: 2,
            value: SIN_VALUE,
            grads: [
                SIN_GRAD_0, SIN_GRAD_1, SIN_GRAD_2, SIN_GRAD_3, SIN_GRAD_4, SIN_GRAD_5,
            ],
        },
        Case {
            name: "cos",
            apply: Tensor::cos,
            apply_in_place: Some(Tensor::cos_),
            ulps: 2,
            value: COS_VALUE,
            grads: [
                COS_GRAD_0, COS_GRAD_1, COS_GRAD_2, COS_GRAD_3, COS_GRAD_4, COS_GRAD_5,
            ],
        },
        Case {
            name: "tan",
            apply: Tensor::tan,
            apply_in_place: Some(Tensor::tan_),
            ulps: 3,
            value: TAN_VALUE,
            grads: [
                TAN_GRAD_0, TAN_GRAD_1, TAN_GRAD_2, TAN_GRAD_3, TAN_GRAD_4, TAN_GRAD_5,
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

        // A transposed [N, 1] view and a one-element offset slice read through their strides.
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

/// A tracked leaf is refused for an in-place update (LibTorch: "a leaf Variable that requires grad
/// is being used in an in-place operation") and accepted under `no_grad`; a refused update of a
/// tracked value keeps its graph.
#[test]
fn in_place_leaf_and_refused_update_gradient_state() -> Result<(), TensorError> {
    for case in cases() {
        let name = case.name;
        let Some(in_place) = case.apply_in_place else {
            continue;
        };
        let mut leaf = tracked(&[0.5, 2.0], &[2]);

        assert_eq!(
            in_place(&mut leaf).expect_err("leaf").kind(),
            ErrorKind::Gradient,
            "{name}"
        );
        assert_eq!(leaf.to_vec::<f32>()?, [0.5, 2.0], "{name}");

        let wanted = (case.apply)(&tensor(&[0.5, 2.0], &[2]))?.to_vec::<f32>()?;

        {
            let _guard = no_grad();
            in_place(&mut leaf)?;
        }

        assert_eq!(leaf.to_vec::<f32>()?, wanted, "{name} no_grad");

        let source = tracked(&[0.5, 2.0], &[2]);
        let mut live = source.mul(&Tensor::scalar(1.0_f32)?)?;
        let mut unsigned = Tensor::from_slice(&[1_u16, 1])?;
        assert_eq!(
            in_place(&mut unsigned).err().map(|error| error.kind()),
            Some(ErrorKind::Dtype),
            "{name}"
        );

        in_place(&mut live)?;
        live.sum()?.backward()?;
        assert_eq!(gradient(&source).len(), 2, "{name}");
    }

    Ok(())
}
