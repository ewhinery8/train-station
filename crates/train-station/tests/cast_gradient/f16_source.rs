//! Gradient of a cast from an F16 source. A cotangent returns to the source as an F16 gradient:
//! an F32 or F64 cotangent is rounded once to F16 (an overflow becomes infinity), a BF16
//! cotangent rounds through F16, and a complex cotangent returns its real part rounded to F16.
//! Every expectation comes from the definitions (IEEE rounding by exact value arithmetic in
//! `half`, `re` of a complex pair), never from `cast`. Bool and integer targets are in
//! `f16_detached`.
use train_station::{
    BF16_DTYPE, Bf16, C64, C64_DTYPE, C128, C128_DTYPE, CastMode, CastOptions, Dtype, F16,
    F16_DTYPE, F32_DTYPE, F64_DTYPE, SliceRange, Tensor,
};

use super::half::{BFLOAT16, BINARY16, bf16_bits};
use super::{BackwardOptions, MODES};

/// A differentiable target of an F16 source. F16 has no directional rule, so F32 and F64 go
/// through the numeric cast like the others.
#[derive(Clone, Copy, Debug)]
enum Target {
    F32,
    F64,
    Bf16,
    C64,
    C128,
}

const TARGETS: [Target; 5] = [
    Target::F32,
    Target::F64,
    Target::Bf16,
    Target::C64,
    Target::C128,
];

/// The imaginary component every complex test seed carries; the gradient must drop it.
const IMAGINARY: f64 = 5.5;

impl Target {
    fn dtype(self) -> &'static Dtype {
        match self {
            Self::F32 => &F32_DTYPE,
            Self::F64 => &F64_DTYPE,
            Self::Bf16 => &BF16_DTYPE,
            Self::C64 => &C64_DTYPE,
            Self::C128 => &C128_DTYPE,
        }
    }

    /// A seed of `shape` holding `values`, each exactly representable in every target.
    fn seed(self, shape: &[usize], values: &[f64]) -> Tensor {
        let flat = match self {
            Self::F32 => {
                Tensor::from_slice(&values.iter().map(|&value| value as f32).collect::<Vec<_>>())
            }
            Self::F64 => Tensor::from_slice(values),
            Self::Bf16 => Tensor::from_slice(
                &values
                    .iter()
                    .map(|&value| bf16_bits(value))
                    .collect::<Vec<_>>(),
            ),
            Self::C64 => Tensor::from_slice(
                &values
                    .iter()
                    .map(|&value| C64::new(value as f32, IMAGINARY as f32))
                    .collect::<Vec<_>>(),
            ),
            Self::C128 => Tensor::from_slice(
                &values
                    .iter()
                    .map(|&value| C128::new(value, IMAGINARY))
                    .collect::<Vec<_>>(),
            ),
        };

        flat.unwrap().reshape(shape).unwrap()
    }
}

/// A tracked F16 leaf holding the given binary16 patterns.
pub(super) fn leaf(bits: &[u16], shape: &[usize]) -> Tensor {
    let words: Vec<F16> = bits
        .iter()
        .map(|&pattern| F16::from_bits(pattern))
        .collect();

    Tensor::from_slice(&words)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

pub(super) fn seeded(output: &Tensor, seed: Tensor) {
    output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();
}

/// The published F16 gradient of `source`: dtype and shape checked, values as bit patterns.
pub(super) fn gradient(source: &Tensor) -> Vec<u16> {
    let grad = source.grad().expect("a gradient was published");
    assert_eq!(grad.dtype().identity(), F16_DTYPE.identity());
    assert_eq!(grad.shape(), source.shape());

    grad.to_vec::<F16>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// The F16 value of `value`: rounded to nearest even, overflowing to infinity.
fn round(value: f64) -> f64 {
    BINARY16.round_f64(value)
}

/// Bit equality with the F16 holding `expected` (already an F16 value, infinity or NaN), except
/// that any NaN equals any NaN (a payload is not part of the contract).
fn assert_gradient(actual: &[u16], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (lane, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        let same = if want.is_nan() {
            BINARY16.decode(got).is_nan()
        } else if want.is_infinite() {
            got == if want < 0.0 { 0xfc00 } else { 0x7c00 }
        } else {
            got == BINARY16.encode_exact(want)
        };

        assert!(
            same,
            "{context} lane {lane}: got {got:#06x}, want {want} ({:?})",
            BINARY16.decode(got)
        );
    }
}

/// A differentiable target and the cast mode.
#[derive(Clone, Copy)]
struct Route {
    target: Target,
    mode: CastMode,
}

/// `base.cast_with(route)` seeded with `seed`, returning the leaf's gradient.
fn through_cast(route: Route, base: &Tensor, seed: Tensor) -> Vec<u16> {
    let output = base
        .cast_with(route.target.dtype(), CastOptions { mode: route.mode })
        .unwrap();

    assert_eq!(output.dtype().identity(), route.target.dtype().identity());
    assert_eq!(output.shape(), base.shape());

    seeded(&output, seed);
    gradient(base)
}

/// Gradient of `leaf.cast_with(dtype, mode)` seeded with `seed` (one lane per element).
fn cast_back(dtype: &Dtype, mode: CastMode, seed: Tensor) -> Vec<u16> {
    let lanes = seed.shape()[0];
    let base = leaf(&vec![f16_pattern(1.0); lanes], &[lanes]);
    seeded(&base.cast_with(dtype, CastOptions { mode }).unwrap(), seed);
    gradient(&base)
}

fn f16_pattern(value: f64) -> u16 {
    BINARY16.encode_exact(value)
}

/// Small dyadic seeds: exact in F16, BF16, F32, F64 and as a complex real part.
fn pattern(count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| ((index % 9) as f64 - 4.0) * 0.25)
        .collect()
}

/// Distinct source patterns, so a gradient that depended on the forward value would differ.
fn source_bits(count: usize) -> Vec<u16> {
    (0..count)
        .map(|index| f16_pattern(index as f64 * 0.5 - 3.0))
        .collect()
}

#[test]
fn scalar_vector_and_rank_five_return_the_real_seed_in_f16() {
    for target in TARGETS {
        for mode in MODES {
            for shape in [&[][..], &[7], &[2, 3, 2, 2, 3]] {
                let count: usize = shape.iter().product();
                let values = pattern(count);
                let actual = through_cast(
                    Route { target, mode },
                    &leaf(&source_bits(count), shape),
                    target.seed(shape, &values),
                );
                assert_gradient(&actual, &values, &format!("{target:?} {mode:?} {shape:?}"));
            }
        }
    }
}

#[test]
fn an_empty_source_publishes_an_empty_f16_gradient() {
    for target in TARGETS {
        for shape in [&[0usize][..], &[3, 0], &[0, 2, 0]] {
            let actual = through_cast(
                Route {
                    target,
                    mode: CastMode::Exact,
                },
                &leaf(&[], shape),
                target.seed(shape, &[]),
            );
            assert!(actual.is_empty());
        }
    }
}

/// An F16 leaf accepts `slice`, `expand` and `transpose` while tracked (probed at selection:
/// unlike an F64 leaf, whose slice is refused by the F32-only adjoint, the half adjoint exists),
/// so the offset case slices the tracked leaf itself and the rest of the leaf gets zero.
#[test]
fn offset_expanded_and_transposed_sources_scatter_the_gradient_to_their_leaf() {
    for target in TARGETS {
        let dtype = target.dtype();
        let name = format!("{target:?}");

        // An interior slice of the tracked leaf: lanes 2..6 of eight.
        let base = leaf(&source_bits(8), &[8]);
        let view = base.slice(0, SliceRange::new(2, 6)).unwrap();
        let values = pattern(4);
        seeded(&view.cast(dtype).unwrap(), target.seed(&[4], &values));

        let mut want = vec![0.0; 2];
        want.extend(&values);
        want.extend([0.0; 2]);
        assert_gradient(&gradient(&base), &want, &format!("{name} slice"));

        // An offset buffer: lanes 2..6 of an untracked buffer become the tracked leaf.
        let words: Vec<F16> = source_bits(8).into_iter().map(F16::from_bits).collect();
        let base = Tensor::from_slice(&words)
            .unwrap()
            .slice(0, SliceRange::new(2, 6))
            .unwrap()
            .requires_grad(true)
            .unwrap();
        seeded(&base.cast(dtype).unwrap(), target.seed(&[4], &values));
        assert_gradient(&gradient(&base), &values, &format!("{name} offset"));

        // A broadcast column: each of the four copies of a lane adds its seed (sums are exact).
        let base = leaf(&source_bits(3), &[3, 1]);
        let view = base.expand(&[3, 4]).unwrap();
        let values = pattern(12);
        seeded(&view.cast(dtype).unwrap(), target.seed(&[3, 4], &values));
        let want: Vec<f64> = values.chunks(4).map(|row| row.iter().sum()).collect();
        assert_gradient(&gradient(&base), &want, &format!("{name} expand"));

        // A transposed source: the seed of a [3, 2] output returns as the [2, 3] gradient.
        let base = leaf(&source_bits(6), &[2, 3]);
        let view = base.transpose(0, 1).unwrap();
        let values = pattern(6);
        seeded(&view.cast(dtype).unwrap(), target.seed(&[3, 2], &values));
        let want: Vec<f64> = (0..6)
            .map(|index| values[(index % 3) * 2 + index / 3])
            .collect();
        assert_gradient(&gradient(&base), &want, &format!("{name} transpose"));
    }
}

#[test]
fn a_leaf_used_by_two_casts_accumulates_both_cotangents() {
    for target in TARGETS {
        let base = leaf(&source_bits(4), &[4]);
        let first = base.cast(target.dtype()).unwrap();
        let second = base.cast(target.dtype()).unwrap();
        let values = pattern(4);
        seeded(&first.add(&second).unwrap(), target.seed(&[4], &values));
        let want: Vec<f64> = values.iter().map(|&value| 2.0 * value).collect();
        assert_gradient(&gradient(&base), &want, &format!("{target:?} shared leaf"));
    }
}

/// F32 values with ties, overflow, underflow, subnormals, signed zeros and nonfinites around F16.
fn f32_probes() -> Vec<f32> {
    let mut probes = vec![
        0.0,
        -0.0,
        1.0 + 2f32.powi(-11),
        1.0 + 3.0 * 2f32.powi(-11),
        -(1.0 + 2f32.powi(-11)),
        1.0 + 2f32.powi(-12),
        1.0 + 2f32.powi(-11) + 2f32.powi(-23),
        65504.0,
        65519.0,
        65520.0,
        -65519.0,
        -65520.0,
        65536.0,
        3.0e38,
        2f32.powi(-24),
        2f32.powi(-25),
        1.5 * 2f32.powi(-25),
        -(2f32.powi(-25)),
        -(1.5 * 2f32.powi(-25)),
        2f32.powi(-26),
        6.0e-5,
        2f32.powi(-14),
        1023.5 * 2f32.powi(-24),
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xffc1_2345),
    ];

    // A stride through every exponent and mantissa region of the F32 pattern space.
    probes.extend((0..65_535u32).map(|step| f32::from_bits(step.wrapping_mul(0x0001_0001))));

    probes
}

/// An F32 cotangent rounds to F16 once, in every mode (a mode never changes a float gradient).
#[test]
fn an_f32_seed_rounds_to_f16_in_every_mode() {
    let seeds = f32_probes();
    let expected: Vec<f64> = seeds.iter().map(|&seed| round(f64::from(seed))).collect();

    for mode in MODES {
        let actual = cast_back(&F32_DTYPE, mode, Tensor::from_slice(&seeds).unwrap());
        assert_gradient(&actual, &expected, &format!("f32 {mode:?}"));
    }
}

/// An F64 cotangent rounds straight to F16: a value just above an F16 halfway point that F32
/// would absorb (`1 + 2^-11 + 2^-40` rounds up to `1 + 2^-10`, `1 + 2^-11` alone ties to 1)
/// separates a single rounding from a round through F32.
#[test]
fn an_f64_seed_rounds_to_f16_without_an_f32_step() {
    let mut seeds = vec![
        1.0 + 2f64.powi(-11) + 2f64.powi(-40),
        -(1.0 + 2f64.powi(-11) + 2f64.powi(-40)),
        1.0 + 2f64.powi(-11),
        1.0 + 3.0 * 2f64.powi(-11),
        65520.0 - 2f64.powi(-30),
        65520.0 + 2f64.powi(-30),
        2f64.powi(-25) + 2f64.powi(-60),
        -(2f64.powi(-25) + 2f64.powi(-60)),
        2f64.powi(-25),
        1e300,
        -1e300,
        1e-300,
        f64::MAX,
        f64::from_bits(1),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        0.0,
        -0.0,
    ];
    seeds.extend(f32_probes().iter().map(|&seed| f64::from(seed)));
    let expected: Vec<f64> = seeds.iter().map(|&seed| round(seed)).collect();

    for mode in MODES {
        let actual = cast_back(&F64_DTYPE, mode, Tensor::from_slice(&seeds).unwrap());
        assert_gradient(&actual, &expected, &format!("f64 {mode:?}"));
    }
}

/// Every BF16 pattern as a cotangent: it rounds through F16 (BF16 holds values far above and
/// below F16's range and finer ties than F16 near one), in every mode.
#[test]
fn every_bf16_seed_pattern_rounds_through_f16_in_every_mode() {
    let patterns: Vec<u16> = (0..=u16::MAX).collect();
    let expected: Vec<f64> = patterns
        .iter()
        .map(|&bits| round(f64::from(BFLOAT16.decode(bits))))
        .collect();
    let seed: Vec<Bf16> = patterns.iter().map(|&bits| Bf16::from_bits(bits)).collect();

    for mode in MODES {
        let actual = cast_back(&BF16_DTYPE, mode, Tensor::from_slice(&seed).unwrap());
        assert_gradient(&actual, &expected, &format!("bf16 {mode:?}"));
    }
}

#[test]
fn a_complex_seed_returns_its_real_part_rounded_to_f16() {
    let components = [
        0.0f32,
        -0.0,
        1.5,
        -2.0,
        1.0 + 2f32.powi(-11),
        65519.0,
        65520.0,
        -65520.0,
        2f32.powi(-25),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
        f32::MAX,
    ];

    let pairs: Vec<(f32, f32)> = components
        .iter()
        .flat_map(|&re| components.iter().map(move |&im| (re, im)))
        .collect();
    let expected: Vec<f64> = pairs.iter().map(|&(re, _)| round(f64::from(re))).collect();

    for mode in MODES {
        let single: Vec<C64> = pairs.iter().map(|&(re, im)| C64::new(re, im)).collect();
        let actual = cast_back(&C64_DTYPE, mode, Tensor::from_slice(&single).unwrap());
        assert_gradient(&actual, &expected, &format!("c64 {mode:?}"));

        let double: Vec<C128> = pairs
            .iter()
            .map(|&(re, im)| C128::new(f64::from(re), f64::from(im)))
            .collect();
        let actual = cast_back(&C128_DTYPE, mode, Tensor::from_slice(&double).unwrap());
        assert_gradient(&actual, &expected, &format!("c128 {mode:?}"));
    }
}

/// A C128 real part keeps its F64 value until the one rounding to F16 at the source.
#[test]
fn a_c128_seed_rounds_once_from_its_f64_real_part() {
    let reals = [
        1.0 + 2f64.powi(-11) + 2f64.powi(-40),
        -(1.0 + 2f64.powi(-11) + 2f64.powi(-40)),
        65520.0 - 2f64.powi(-30),
        2f64.powi(-25) + 2f64.powi(-60),
        1e300,
        f64::from_bits(1),
        f64::NAN,
    ];
    let expected: Vec<f64> = reals.iter().map(|&real| round(real)).collect();

    for mode in MODES {
        let seed: Vec<C128> = reals.iter().map(|&re| C128::new(re, IMAGINARY)).collect();
        let actual = cast_back(&C128_DTYPE, mode, Tensor::from_slice(&seed).unwrap());
        assert_gradient(&actual, &expected, &format!("c128 {mode:?}"));
    }
}

/// `F16 -> through -> F16` over every F16 pattern as both value and seed: a wide intermediate
/// returns both bit for bit, BF16 rounds the value and the seed (both through BF16, then back),
/// and no mode errors.
#[test]
fn a_round_trip_through_every_float_target_returns_the_expected_value_and_seed() {
    let patterns: Vec<u16> = (0..=u16::MAX).collect();
    let exact: Vec<f64> = patterns
        .iter()
        .map(|&bits| f64::from(BINARY16.decode(bits)))
        .collect();
    let through_bf16: Vec<f64> = exact
        .iter()
        .map(|&value| round(BFLOAT16.round_f64(value)))
        .collect();

    for through in [&F32_DTYPE, &F64_DTYPE, &C64_DTYPE, &C128_DTYPE, &BF16_DTYPE] {
        let expected = if through.identity() == BF16_DTYPE.identity() {
            &through_bf16
        } else {
            &exact
        };

        for mode in MODES {
            let context = format!("{} {mode:?}", through.identity().name);
            let base = leaf(&patterns, &[patterns.len()]);
            let output = base
                .cast_with(through, CastOptions { mode })
                .unwrap()
                .cast_with(&F16_DTYPE, CastOptions { mode })
                .unwrap();
            let forward: Vec<u16> = output
                .to_vec::<F16>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect();

            assert_gradient(&forward, expected, &format!("{context} value"));

            let seed: Vec<F16> = patterns.iter().map(|&bits| F16::from_bits(bits)).collect();
            seeded(&output, Tensor::from_slice(&seed).unwrap());
            assert_gradient(&gradient(&base), expected, &format!("{context} seed"));
        }
    }
}
