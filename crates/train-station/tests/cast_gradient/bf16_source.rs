//! Gradient of a cast from a BF16 source. A cotangent returns to the source as a BF16 gradient:
//! an F32 or F64 cotangent is rounded once to BF16 (an overflow becomes infinity), an F16
//! cotangent rounds through BF16, and a complex cotangent returns its real part rounded to BF16.
//! Every expectation comes from the definitions (IEEE rounding by exact value arithmetic in
//! `half`, `re` of a complex pair), never from `cast`. Bool and integer targets are in
//! `bf16_detached`. BF16 keeps the F32 exponent range, so its overflow halfway point is
//! `2^128 - 2^119` (F32's own maximum lies above it) and a BF16 gradient has eight significant bits.
use train_station::{
    BF16_DTYPE, Bf16, C64, C64_DTYPE, C128, C128_DTYPE, CastMode, CastOptions, Dtype, F16,
    F16_DTYPE, F32_DTYPE, F64_DTYPE, SliceRange, Tensor,
};

use super::half::{BFLOAT16, BINARY16, bf16_bits, f16_bits};
use super::{BackwardOptions, MODES};

/// A differentiable target of a BF16 source. BF16 has no directional rule, so F32 and F64 go
/// through the numeric cast like the others.
#[derive(Clone, Copy, Debug)]
enum Target {
    F32,
    F64,
    F16,
    C64,
    C128,
}

const TARGETS: [Target; 5] = [
    Target::F32,
    Target::F64,
    Target::F16,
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
            Self::F16 => &F16_DTYPE,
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
            Self::F16 => Tensor::from_slice(
                &values
                    .iter()
                    .map(|&value| f16_bits(value))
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

/// A tracked BF16 leaf holding the given bfloat16 patterns.
pub(super) fn leaf(bits: &[u16], shape: &[usize]) -> Tensor {
    Tensor::from_slice(&words(bits))
        .unwrap()
        .reshape(shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn words(bits: &[u16]) -> Vec<Bf16> {
    bits.iter()
        .map(|&pattern| Bf16::from_bits(pattern))
        .collect()
}

pub(super) fn seeded(output: &Tensor, seed: Tensor) {
    output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();
}

pub(super) fn bits_of(tensor: &Tensor) -> Vec<u16> {
    tensor
        .to_vec::<Bf16>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// The published BF16 gradient of `source`: dtype and shape checked, values as bit patterns.
pub(super) fn gradient(source: &Tensor) -> Vec<u16> {
    let grad = source.grad().expect("a gradient was published");
    assert_eq!(grad.dtype().identity(), BF16_DTYPE.identity());
    assert_eq!(grad.shape(), source.shape());

    bits_of(&grad)
}

/// The BF16 value of `value`: rounded to nearest even, overflowing to infinity.
fn round(value: f64) -> f64 {
    BFLOAT16.round_f64(value)
}

/// Bit equality with the BF16 holding `expected` (already a BF16 value, infinity or NaN), except
/// that any NaN equals any NaN (a payload is not part of the contract).
fn assert_gradient(actual: &[u16], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (lane, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        let same = if want.is_nan() {
            BFLOAT16.decode(got).is_nan()
        } else if want.is_infinite() {
            got == if want < 0.0 { 0xff80 } else { 0x7f80 }
        } else {
            got == BFLOAT16.encode_exact(want)
        };

        assert!(
            same,
            "{context} lane {lane}: got {got:#06x}, want {want} ({:?})",
            BFLOAT16.decode(got)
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
    let base = leaf(&vec![bf16_pattern(1.0); lanes], &[lanes]);
    seeded(&base.cast_with(dtype, CastOptions { mode }).unwrap(), seed);
    gradient(&base)
}

fn bf16_pattern(value: f64) -> u16 {
    BFLOAT16.encode_exact(value)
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
        .map(|index| bf16_pattern(index as f64 * 0.5 - 3.0))
        .collect()
}

#[test]
fn scalar_vector_and_rank_five_return_the_real_seed_in_bf16() {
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
fn an_empty_source_publishes_an_empty_bf16_gradient() {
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

/// A BF16 leaf accepts `slice`, `expand` and `transpose` while tracked (probed at selection: the
/// half view adjoint covers BF16), so the offset case slices the tracked leaf and the rest gets zero.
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
        let base = Tensor::from_slice(&words(&source_bits(8)))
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

/// F32 values with ties, overflow, underflow, subnormals, signed zeros and nonfinites around
/// BF16, then every BF16 pattern extended by five low halves (exact, just below and above the
/// halfway point, the point itself and the largest) so every rounding neighbourhood is probed.
fn f32_probes() -> Vec<f32> {
    let mut probes = vec![
        0.0,
        -0.0,
        1.0 + 2f32.powi(-8),
        1.0 + 3.0 * 2f32.powi(-8),
        -(1.0 + 2f32.powi(-8)),
        1.0 + 2f32.powi(-9),
        1.0 + 2f32.powi(-8) + 2f32.powi(-23),
        // The largest BF16 (0x7f7f), the halfway point to infinity, its neighbours and F32's own
        // maximum, which lies above that point and so overflows.
        f32::from_bits(0x7f7f_0000),
        f32::from_bits(0x7f7f_7fff),
        f32::from_bits(0x7f7f_8000),
        f32::from_bits(0x7f7f_8001),
        f32::from_bits(0xff7f_8000),
        f32::MAX,
        f32::MIN,
        2f32.powi(-133),
        2f32.powi(-134),
        1.5 * 2f32.powi(-134),
        -(2f32.powi(-134)),
        -(1.5 * 2f32.powi(-134)),
        2f32.powi(-135),
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xffc1_2345),
    ];

    for high in 0..=u16::MAX {
        for low in [0u32, 0x7fff, 0x8000, 0x8001, 0xffff] {
            probes.push(f32::from_bits(u32::from(high) << 16 | low));
        }
    }

    probes
}

/// An F32 cotangent rounds to BF16 once, in every mode (a mode never changes a float gradient).
#[test]
fn an_f32_seed_rounds_to_bf16_in_every_mode() {
    let seeds = f32_probes();
    let expected: Vec<f64> = seeds.iter().map(|&seed| round(f64::from(seed))).collect();

    for mode in MODES {
        let actual = cast_back(&F32_DTYPE, mode, Tensor::from_slice(&seeds).unwrap());
        assert_gradient(&actual, &expected, &format!("f32 {mode:?}"));
    }
}

/// An F64 cotangent rounds straight to BF16. Three values an F32 step would move separate a
/// single rounding from a round through F32: `1 + 2^-8 + 2^-40` (up, not a tie to 1),
/// `2^128 - 2^119 - 2^80` (finite, not infinity) and `2^-134 + 2^-160` (up, not a tie to zero).
#[test]
fn an_f64_seed_rounds_to_bf16_without_an_f32_step() {
    let overflow = 2f64.powi(128) - 2f64.powi(119);
    let mut seeds = vec![
        1.0 + 2f64.powi(-8) + 2f64.powi(-40),
        -(1.0 + 2f64.powi(-8) + 2f64.powi(-40)),
        1.0 + 2f64.powi(-8),
        1.0 + 3.0 * 2f64.powi(-8),
        overflow - 2f64.powi(80),
        -(overflow - 2f64.powi(80)),
        overflow,
        overflow + 2f64.powi(80),
        2f64.powi(-134) + 2f64.powi(-160),
        -(2f64.powi(-134) + 2f64.powi(-160)),
        2f64.powi(-134),
        1e300,
        -1e300,
        1e39,
        1e-300,
        1e-50,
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

/// Every F16 pattern as a cotangent: it rounds through BF16 (F16 holds three more significant
/// bits than BF16), in every mode.
#[test]
fn every_f16_seed_pattern_rounds_through_bf16_in_every_mode() {
    let patterns: Vec<u16> = (0..=u16::MAX).collect();
    let expected: Vec<f64> = patterns
        .iter()
        .map(|&bits| round(f64::from(BINARY16.decode(bits))))
        .collect();
    let seed: Vec<F16> = patterns.iter().map(|&bits| F16::from_bits(bits)).collect();

    for mode in MODES {
        let actual = cast_back(&F16_DTYPE, mode, Tensor::from_slice(&seed).unwrap());
        assert_gradient(&actual, &expected, &format!("f16 {mode:?}"));
    }
}

#[test]
fn a_complex_seed_returns_its_real_part_rounded_to_bf16() {
    let components = [
        0.0f32,
        -0.0,
        1.5,
        -2.0,
        1.0 + 2f32.powi(-8),
        f32::from_bits(0x7f7f_0000),
        f32::from_bits(0x7f7f_8000),
        -f32::from_bits(0x7f7f_8000),
        f32::MAX,
        2f32.powi(-134),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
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

/// A C128 real part keeps its F64 value until the one rounding to BF16 at the source.
#[test]
fn a_c128_seed_rounds_once_from_its_f64_real_part() {
    let overflow = 2f64.powi(128) - 2f64.powi(119);
    let reals = [
        1.0 + 2f64.powi(-8) + 2f64.powi(-40),
        -(1.0 + 2f64.powi(-8) + 2f64.powi(-40)),
        overflow - 2f64.powi(80),
        2f64.powi(-134) + 2f64.powi(-160),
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

/// `BF16 -> through -> BF16` over every BF16 pattern as value and seed: F32, F64, C64 and C128
/// return both bit for bit; F16 rounds both (large values overflow, tiny ones vanish).
#[test]
fn a_round_trip_through_every_float_target_returns_the_expected_value_and_seed() {
    let patterns: Vec<u16> = (0..=u16::MAX).collect();
    let exact: Vec<f64> = patterns
        .iter()
        .map(|&bits| f64::from(BFLOAT16.decode(bits)))
        .collect();
    let through_f16: Vec<f64> = exact
        .iter()
        .map(|&value| round(BINARY16.round_f64(value)))
        .collect();

    for through in [&F32_DTYPE, &F64_DTYPE, &C64_DTYPE, &C128_DTYPE, &F16_DTYPE] {
        let expected = if through.identity() == F16_DTYPE.identity() {
            &through_f16
        } else {
            &exact
        };

        for mode in MODES {
            let context = format!("{} {mode:?}", through.identity().name);
            let base = leaf(&patterns, &[patterns.len()]);
            let output = base
                .cast_with(through, CastOptions { mode })
                .unwrap()
                .cast_with(&BF16_DTYPE, CastOptions { mode })
                .unwrap();

            assert_gradient(&bits_of(&output), expected, &format!("{context} value"));

            seeded(&output, Tensor::from_slice(&words(&patterns)).unwrap());
            assert_gradient(&gradient(&base), expected, &format!("{context} seed"));
        }
    }
}

/// The oracle rounds where the module says it does (the overflow halfway point and the smallest
/// subnormal's halfway point, both ties to even).
#[test]
fn the_bf16_oracle_matches_known_patterns() {
    let overflow = 2f64.powi(128) - 2f64.powi(119);
    assert_eq!(bf16_bits(1.5).to_bits(), 0x3fc0);
    assert_eq!(round(1.0 + 3.0 * 2f64.powi(-8)), 1.0 + 2f64.powi(-6));
    assert_eq!(round(overflow), f64::INFINITY);
    assert_eq!(
        round(overflow - 2f64.powi(80)),
        f64::from(BFLOAT16.decode(0x7f7f))
    );
    assert_eq!(round(2f64.powi(-134)), 0.0);
    assert_eq!(round(1.5 * 2f64.powi(-134)), 2f64.powi(-133));
}
