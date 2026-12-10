//! R03.03c06: `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` and their
//! underscore forms against LibTorch 2.14 at the public contract on F32. The tables are the F32 bit
//! patterns of the native probe `r03-03c06-probe.cpp` over a 43-value special grid (infinities, NaN,
//! both zeros, subnormals, the neighbors of +-1, out-of-domain arguments, the overflow and
//! saturation arguments of the hyperbolic functions) at six seeds (finite, signed zero, infinite,
//! NaN, negative and a large finite). A finite value or gradient must agree within a few ULP; zeros,
//! infinities and NaN classes agree exactly, including the sign of a zero.
//!
//! Also here: the in-place forms equal the functional forms bit for bit, a tracked leaf is
//! refused, and non-contiguous and empty inputs differentiate like the contiguous grid.
#![allow(clippy::min_ident_chars)]
mod tables;

use train_station::{BackwardOptions, ErrorKind, SliceRange, Tensor, TensorError, no_grad};

use tables::{
    ACOS_GRAD_0, ACOS_GRAD_1, ACOS_GRAD_2, ACOS_GRAD_3, ACOS_GRAD_4, ACOS_GRAD_5, ACOS_VALUE,
    ACOSH_GRAD_0, ACOSH_GRAD_1, ACOSH_GRAD_2, ACOSH_GRAD_3, ACOSH_GRAD_4, ACOSH_GRAD_5,
    ACOSH_VALUE, ASIN_GRAD_0, ASIN_GRAD_1, ASIN_GRAD_2, ASIN_GRAD_3, ASIN_GRAD_4, ASIN_GRAD_5,
    ASIN_VALUE, ASINH_GRAD_0, ASINH_GRAD_1, ASINH_GRAD_2, ASINH_GRAD_3, ASINH_GRAD_4, ASINH_GRAD_5,
    ASINH_VALUE, ATAN_GRAD_0, ATAN_GRAD_1, ATAN_GRAD_2, ATAN_GRAD_3, ATAN_GRAD_4, ATAN_GRAD_5,
    ATAN_VALUE, ATANH_GRAD_0, ATANH_GRAD_1, ATANH_GRAD_2, ATANH_GRAD_3, ATANH_GRAD_4, ATANH_GRAD_5,
    ATANH_VALUE, COSH_GRAD_0, COSH_GRAD_1, COSH_GRAD_2, COSH_GRAD_3, COSH_GRAD_4, COSH_GRAD_5,
    COSH_VALUE, SEEDS, SINH_GRAD_0, SINH_GRAD_1, SINH_GRAD_2, SINH_GRAD_3, SINH_GRAD_4,
    SINH_GRAD_5, SINH_VALUE, TANH_GRAD_0, TANH_GRAD_1, TANH_GRAD_2, TANH_GRAD_3, TANH_GRAD_4,
    TANH_GRAD_5, TANH_VALUE, VALUES,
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
    /// Inputs where the library's gradient is the exact one and LibTorch's formula is not.
    retained: Option<Retained>,
}

/// A retained difference: LibTorch's gradient formula overflows, flushes or cancels in `region`
/// (its `1 + x*x`, `cosh(x)` or rounded `1 - y*y` is infinite, zero or 100 ULP off), where the
/// library's gradient is the correctly rounded `seed * slope(x)`. A difference from LibTorch
/// outside `region`, or a library value more than the ULP limit from `slope`, still fails.
#[derive(Clone, Copy)]
struct Retained {
    region: fn(f32) -> bool,
    slope: fn(f64) -> f64,
}

fn cases() -> [Case; 9] {
    [
        Case {
            name: "asin",
            apply: Tensor::asin,
            apply_in_place: Some(Tensor::asin_),
            ulps: 2,
            value: ASIN_VALUE,
            grads: [
                ASIN_GRAD_0,
                ASIN_GRAD_1,
                ASIN_GRAD_2,
                ASIN_GRAD_3,
                ASIN_GRAD_4,
                ASIN_GRAD_5,
            ],
            retained: None,
        },
        Case {
            name: "acos",
            apply: Tensor::acos,
            apply_in_place: Some(Tensor::acos_),
            ulps: 2,
            value: ACOS_VALUE,
            grads: [
                ACOS_GRAD_0,
                ACOS_GRAD_1,
                ACOS_GRAD_2,
                ACOS_GRAD_3,
                ACOS_GRAD_4,
                ACOS_GRAD_5,
            ],
            retained: None,
        },
        Case {
            name: "atan",
            apply: Tensor::atan,
            apply_in_place: Some(Tensor::atan_),
            ulps: 2,
            value: ATAN_VALUE,
            grads: [
                ATAN_GRAD_0,
                ATAN_GRAD_1,
                ATAN_GRAD_2,
                ATAN_GRAD_3,
                ATAN_GRAD_4,
                ATAN_GRAD_5,
            ],
            retained: Some(Retained {
                region: |x| x.abs() >= 1e19,
                slope: |x| 1.0 / (1.0 + x * x),
            }),
        },
        Case {
            name: "sinh",
            apply: Tensor::sinh,
            apply_in_place: Some(Tensor::sinh_),
            ulps: 2,
            value: SINH_VALUE,
            grads: [
                SINH_GRAD_0,
                SINH_GRAD_1,
                SINH_GRAD_2,
                SINH_GRAD_3,
                SINH_GRAD_4,
                SINH_GRAD_5,
            ],
            retained: Some(Retained {
                region: |x| x.abs() >= 89.0,
                slope: f64::cosh,
            }),
        },
        Case {
            name: "cosh",
            apply: Tensor::cosh,
            apply_in_place: Some(Tensor::cosh_),
            ulps: 2,
            value: COSH_VALUE,
            grads: [
                COSH_GRAD_0,
                COSH_GRAD_1,
                COSH_GRAD_2,
                COSH_GRAD_3,
                COSH_GRAD_4,
                COSH_GRAD_5,
            ],
            retained: Some(Retained {
                region: |x| x.abs() >= 89.0,
                slope: f64::sinh,
            }),
        },
        Case {
            name: "tanh",
            apply: Tensor::tanh,
            apply_in_place: Some(Tensor::tanh_),
            ulps: 2,
            value: TANH_VALUE,
            grads: [
                TANH_GRAD_0,
                TANH_GRAD_1,
                TANH_GRAD_2,
                TANH_GRAD_3,
                TANH_GRAD_4,
                TANH_GRAD_5,
            ],
            retained: Some(Retained {
                region: |x| x.abs() >= 3.0,
                slope: |x| 1.0 / (x.cosh() * x.cosh()),
            }),
        },
        Case {
            name: "asinh",
            apply: Tensor::asinh,
            apply_in_place: Some(Tensor::asinh_),
            ulps: 2,
            value: ASINH_VALUE,
            grads: [
                ASINH_GRAD_0,
                ASINH_GRAD_1,
                ASINH_GRAD_2,
                ASINH_GRAD_3,
                ASINH_GRAD_4,
                ASINH_GRAD_5,
            ],
            retained: Some(Retained {
                region: |x| x.abs() >= 1e19,
                slope: |x| 1.0 / (1.0 + x * x).sqrt(),
            }),
        },
        Case {
            name: "acosh",
            apply: Tensor::acosh,
            apply_in_place: Some(Tensor::acosh_),
            ulps: 2,
            value: ACOSH_VALUE,
            grads: [
                ACOSH_GRAD_0,
                ACOSH_GRAD_1,
                ACOSH_GRAD_2,
                ACOSH_GRAD_3,
                ACOSH_GRAD_4,
                ACOSH_GRAD_5,
            ],
            retained: Some(Retained {
                region: |x| x.abs() >= 1e19,
                slope: |x| 1.0 / (x * x - 1.0).sqrt(),
            }),
        },
        Case {
            name: "atanh",
            apply: Tensor::atanh,
            apply_in_place: Some(Tensor::atanh_),
            ulps: 2,
            value: ATANH_VALUE,
            grads: [
                ATANH_GRAD_0,
                ATANH_GRAD_1,
                ATANH_GRAD_2,
                ATANH_GRAD_3,
                ATANH_GRAD_4,
                ATANH_GRAD_5,
            ],
            retained: None,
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

/// A label for a comparison and the ULP distance a finite value may differ by; a gradient
/// comparison also carries the retained differences and its seed.
struct Check<'a> {
    label: &'a str,
    limit: u32,
    retained: Option<(Retained, f32)>,
}

impl Case {
    /// The check of a gradient at `seed`.
    fn gradient<'a>(&self, label: &'a str, seed: f32) -> Check<'a> {
        Check {
            label,
            limit: self.ulps,
            retained: self.retained.map(|retained| (retained, seed)),
        }
    }

    /// The check of a value.
    fn value<'a>(&self, label: &'a str) -> Check<'a> {
        Check {
            label,
            limit: self.ulps,
            retained: None,
        }
    }
}

impl Check<'_> {
    /// `got` is a retained difference: `input` lies in the region and `got` is the exact gradient.
    fn retained_ok(&self, got: f32, input: f32) -> bool {
        let Some((retained, seed)) = self.retained else {
            return false;
        };

        if !(retained.region)(input) {
            return false;
        }

        let exact = (retained.slope)(f64::from(input)) * f64::from(seed);
        let wanted = exact as f32;

        if wanted.is_nan() || wanted.is_infinite() || wanted == 0.0 {
            return got.to_bits() == wanted.to_bits() || (got.is_nan() && wanted.is_nan());
        }

        got.is_finite()
            && got.is_sign_negative() == wanted.is_sign_negative()
            && got.to_bits().abs_diff(wanted.to_bits()) <= self.limit
    }

    /// Assert every element of `actual` agrees with its LibTorch word, naming each difference.
    fn agrees(&self, actual: &[f32], wanted: &[u32]) {
        let (label, limit) = (self.label, self.limit);
        assert_eq!(actual.len(), wanted.len(), "{label}: length");

        let wrong: Vec<String> = actual
            .iter()
            .zip(wanted)
            .zip(VALUES.iter().cycle())
            .enumerate()
            .filter(|&(_, ((&got, &word), &input))| {
                !agrees(got, word, limit) && !self.retained_ok(got, f32::from_bits(input))
            })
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

        case.value(&format!("{name} value"))
            .agrees(&output.to_vec::<f32>().unwrap(), case.value);

        for (index, &seed_word) in SEEDS.iter().enumerate() {
            let seed = vec![f32::from_bits(seed_word); values.len()];
            let input = tracked(&values, &[values.len()]);
            backward(&(case.apply)(&input).unwrap(), &seed);

            case.gradient(
                &format!("{name} seed {:?}", f32::from_bits(seed_word)),
                f32::from_bits(seed_word),
            )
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

        case.gradient(&format!("{name} in-place gradient"), 1.5)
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
        case.gradient(&format!("{name} rank nine"), 1.5)
            .agrees(&gradient(&input), case.grads[0]);

        // A transposed [N, 1] view and a one-element offset slice read through their strides.
        let column = tracked(&values, &[1, width]);
        let transposed = column.transpose(0, 1).unwrap();
        let output = (case.apply)(&transposed).unwrap();

        case.value(&format!("{name} transposed value"))
            .agrees(&output.to_vec::<f32>().unwrap(), case.value);

        backward(&output, &vec![1.5; width]);
        case.gradient(&format!("{name} transposed gradient"), 1.5)
            .agrees(&gradient(&column), case.grads[0]);

        let padded: Vec<f32> = std::iter::once(7.0).chain(values.iter().copied()).collect();
        let base = tensor(&padded, &[width + 1]);
        let window = base.slice(0, SliceRange::new(1, width + 1)).unwrap();

        case.value(&format!("{name} offset value")).agrees(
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
        let mut leaf = tracked(&[0.5, 1.5], &[2]);

        assert_eq!(
            in_place(&mut leaf).expect_err("leaf").kind(),
            ErrorKind::Gradient,
            "{name}"
        );
        assert_eq!(leaf.to_vec::<f32>()?, [0.5, 1.5], "{name}");

        let wanted = (case.apply)(&tensor(&[0.5, 1.5], &[2]))?.to_vec::<f32>()?;

        {
            let _guard = no_grad();
            in_place(&mut leaf)?;
        }

        let bits = |values: Vec<f32>| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(leaf.to_vec::<f32>()?), bits(wanted), "{name} no_grad");

        let source = tracked(&[0.5, 1.5], &[2]);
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
