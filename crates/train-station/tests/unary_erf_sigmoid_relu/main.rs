//! R03.03c09: `erf`, `erfc`, `sigmoid`, `silu`, `relu` and their underscore forms against LibTorch
//! 2.14 at the public contract on F32. The tables are the F32 bit patterns of the native probe
//! `r03-03c09-probe.cpp` over a 58-value special grid (infinities, NaN, both zeros, subnormals, the
//! `erf` and `erfc` tails and the `erfc` underflow edge, the `sigmoid` and `silu` saturation
//! arguments) at six seeds (finite, signed zero, infinite, NaN, negative and a large finite). A
//! finite value or gradient must agree within a few ULP; zeros, infinities and NaN classes agree
//! exactly, including the sign of a zero.
//!
//! Also here: the in-place forms equal the functional forms bit for bit, a tracked leaf is refused,
//! and non-contiguous and empty inputs differentiate like the contiguous grid.
#![allow(clippy::min_ident_chars)]
mod silu_tail;
mod tables;

use train_station::{BackwardOptions, ErrorKind, SliceRange, Tensor, TensorError, no_grad};

use tables::{
    ERF_GRAD_0, ERF_GRAD_1, ERF_GRAD_2, ERF_GRAD_3, ERF_GRAD_4, ERF_GRAD_5, ERF_VALUE, ERFC_GRAD_0,
    ERFC_GRAD_1, ERFC_GRAD_2, ERFC_GRAD_3, ERFC_GRAD_4, ERFC_GRAD_5, ERFC_VALUE, RELU_GRAD_0,
    RELU_GRAD_1, RELU_GRAD_2, RELU_GRAD_3, RELU_GRAD_4, RELU_GRAD_5, RELU_VALUE, SEEDS,
    SIGMOID_GRAD_0, SIGMOID_GRAD_1, SIGMOID_GRAD_2, SIGMOID_GRAD_3, SIGMOID_GRAD_4, SIGMOID_GRAD_5,
    SIGMOID_VALUE, SILU_GRAD_0, SILU_GRAD_1, SILU_GRAD_2, SILU_GRAD_3, SILU_GRAD_4, SILU_GRAD_5,
    SILU_VALUE, VALUES,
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
    /// Inputs where the library's value is the exact one and LibTorch's `exp` overflows.
    value_retained: Option<Retained>,
}

/// A retained difference: LibTorch's gradient formula overflows, flushes or cancels in `region`
/// (its `1 + x*x`, `cosh(x)` or rounded `1 - y*y` is infinite, zero or 100 ULP off), where the
/// library's gradient is the correctly rounded `seed * slope(x)`. A difference from LibTorch
/// outside `region`, or a library value more than the ULP limit from `slope`, still fails.
#[derive(Clone, Copy)]
struct Retained {
    region: fn(f32) -> bool,
    /// The ULP distance the library may be from the exact value in `region`.
    ulps: u32,
    slope: fn(f64) -> f64,
}

/// `erf'(x)`, which is subnormal in f32 from `|x| = 9.4` and underflows for `|x| > 10.1`.
fn erf_slope(x: f64) -> f64 {
    std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp()
}

/// `sigmoid'(x) = e / (1 + e)^2` with `e = exp(-|x|)`: no `1 - y` cancellation.
fn sigmoid_slope(x: f64) -> f64 {
    let e = (-x.abs()).exp();
    e / ((1.0 + e) * (1.0 + e))
}

/// `sigmoid(x)` for `x <= -88`, where ATen's `1 / (1 + exp(-x))` overflows to zero.
fn sigmoid_value(x: f64) -> f64 {
    x.exp() / (1.0 + x.exp())
}

/// `silu'(x) = s * (1 + x * (1 - s))` with `s = sigmoid(x)`; ATen's f32 slope loses bits to the
/// rounded `1 - s` from `x = 4` and flushes to zero for `x <= -100`, where the exact one is subnormal.
fn silu_slope(x: f64) -> f64 {
    let s = sigmoid_value(x);
    s * (1.0 + x * (1.0 - s))
}

fn cases() -> [Case; 5] {
    [
        Case {
            name: "erf",
            apply: Tensor::erf,
            apply_in_place: Some(Tensor::erf_),
            ulps: 2,
            value: ERF_VALUE,
            grads: [
                ERF_GRAD_0, ERF_GRAD_1, ERF_GRAD_2, ERF_GRAD_3, ERF_GRAD_4, ERF_GRAD_5,
            ],
            retained: Some(Retained {
                region: |x| x.abs() >= 9.5,
                ulps: 2,
                slope: erf_slope,
            }),
            value_retained: None,
        },
        Case {
            name: "erfc",
            apply: Tensor::erfc,
            apply_in_place: Some(Tensor::erfc_),
            ulps: 2,
            value: ERFC_VALUE,
            grads: [
                ERFC_GRAD_0,
                ERFC_GRAD_1,
                ERFC_GRAD_2,
                ERFC_GRAD_3,
                ERFC_GRAD_4,
                ERFC_GRAD_5,
            ],
            retained: Some(Retained {
                region: |x| x.abs() >= 9.5,
                ulps: 2,
                slope: |x| -erf_slope(x),
            }),
            value_retained: None,
        },
        Case {
            name: "sigmoid",
            apply: Tensor::sigmoid,
            apply_in_place: Some(Tensor::sigmoid_),
            ulps: 2,
            value: SIGMOID_VALUE,
            grads: [
                SIGMOID_GRAD_0,
                SIGMOID_GRAD_1,
                SIGMOID_GRAD_2,
                SIGMOID_GRAD_3,
                SIGMOID_GRAD_4,
                SIGMOID_GRAD_5,
            ],
            retained: Some(Retained {
                region: |x| x.abs() >= 2.0,
                ulps: 2,
                slope: sigmoid_slope,
            }),
            value_retained: Some(Retained {
                region: |x| x <= -88.0,
                ulps: 2,
                slope: sigmoid_value,
            }),
        },
        Case {
            name: "silu",
            apply: Tensor::silu,
            apply_in_place: Some(Tensor::silu_),
            ulps: 2,
            value: SILU_VALUE,
            grads: [
                SILU_GRAD_0,
                SILU_GRAD_1,
                SILU_GRAD_2,
                SILU_GRAD_3,
                SILU_GRAD_4,
                SILU_GRAD_5,
            ],
            retained: Some(Retained {
                region: |x| x >= 4.0 || x <= -100.0,
                ulps: 2,
                slope: silu_slope,
            }),
            value_retained: Some(Retained {
                region: |x| x <= -100.0,
                ulps: 1,
                slope: |x| x * sigmoid_value(x),
            }),
        },
        Case {
            name: "relu",
            apply: Tensor::relu,
            apply_in_place: Some(Tensor::relu_),
            ulps: 2,
            value: RELU_VALUE,
            grads: [
                RELU_GRAD_0,
                RELU_GRAD_1,
                RELU_GRAD_2,
                RELU_GRAD_3,
                RELU_GRAD_4,
                RELU_GRAD_5,
            ],
            retained: None,
            value_retained: None,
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
            retained: self.value_retained.map(|retained| (retained, 1.0)),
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
            && got.to_bits().abs_diff(wanted.to_bits()) <= retained.ulps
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
