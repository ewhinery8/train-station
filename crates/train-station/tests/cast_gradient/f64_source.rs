//! Gradient of a cast from an F64 source. A cotangent returns to the source as an F64 gradient:
//! an F32 or half cotangent widens exactly, a complex cotangent returns its real part, and a
//! C128 cotangent keeps every F64 bit. A narrowing round trip rounds the seed. Expectations come
//! from the definitions (`f32 as f64` is exact, IEEE rounding by value arithmetic in `half`,
//! `re` of a complex pair), never from `cast`. Bool and integer targets are in `f64_detached`.
use train_station::{
    BF16_DTYPE, Bf16, C64, C64_DTYPE, C128, C128_DTYPE, CastMode, CastOptions, Dtype, F16,
    F16_DTYPE, F32_DTYPE, F64_DTYPE, SliceRange, Tensor,
};

use super::half::{BFLOAT16, BINARY16, bf16_bits, f16_bits};
use super::special::half_seed_patterns;
use super::{BackwardOptions, MODES};

/// A differentiable target of an F64 source. F32 is the directional zero-attribute rule; the
/// others go through the numeric cast.
#[derive(Clone, Copy, Debug)]
enum Target {
    F32,
    F16,
    Bf16,
    C64,
    C128,
}

const TARGETS: [Target; 5] = [
    Target::F32,
    Target::F16,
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
            Self::F16 => &F16_DTYPE,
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
            Self::F16 => Tensor::from_slice(
                &values
                    .iter()
                    .map(|&value| f16_bits(value))
                    .collect::<Vec<_>>(),
            ),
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

pub(super) fn leaf(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values)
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

/// The published F64 gradient of `source`: dtype and shape checked, values as bits.
pub(super) fn gradient(source: &Tensor) -> Vec<u64> {
    let grad = source.grad().expect("a gradient was published");
    assert_eq!(grad.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(grad.shape(), source.shape());

    grad.to_vec::<f64>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// Bit equality, except that any NaN equals any NaN (a payload is not part of the contract).
fn assert_gradient(actual: &[u64], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (lane, (&got, want)) in actual.iter().zip(expected).enumerate() {
        let same = if want.is_nan() {
            f64::from_bits(got).is_nan()
        } else {
            got == want.to_bits()
        };
        assert!(
            same,
            "{context} lane {lane}: got {got:#018x}, want {:#018x}",
            want.to_bits()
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
fn through_cast(route: Route, base: &Tensor, seed: Tensor) -> Vec<u64> {
    let output = base
        .cast_with(route.target.dtype(), CastOptions { mode: route.mode })
        .unwrap();

    assert_eq!(output.dtype().identity(), route.target.dtype().identity());
    assert_eq!(output.shape(), base.shape());

    seeded(&output, seed);
    gradient(base)
}

/// Gradient of `leaf.cast_with(dtype, mode)` seeded with `seed` (one lane per element).
fn cast_back(dtype: &Dtype, mode: CastMode, seed: Tensor) -> Vec<u64> {
    let lanes = seed.shape()[0];
    let base = leaf(&vec![1.0; lanes], &[lanes]);
    seeded(&base.cast_with(dtype, CastOptions { mode }).unwrap(), seed);
    gradient(&base)
}

/// Small dyadic seeds: exact in F16, BF16, F32, F64 and as a complex real part.
fn pattern(count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| ((index % 9) as f64 - 4.0) * 0.25)
        .collect()
}

/// Source values that F32 cannot hold, so a narrowed forward value or gradient would differ.
fn source_values(count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| 1.0 + (index as f64 + 1.0) * 2f64.powi(-40))
        .collect()
}

#[test]
fn scalar_vector_and_rank_five_return_the_real_seed_in_f64() {
    for target in TARGETS {
        for mode in MODES {
            for shape in [&[][..], &[7], &[2, 3, 2, 2, 3]] {
                let count: usize = shape.iter().product();
                let values = pattern(count);
                let actual = through_cast(
                    Route { target, mode },
                    &leaf(&source_values(count), shape),
                    target.seed(shape, &values),
                );
                assert_gradient(&actual, &values, &format!("{target:?} {mode:?} {shape:?}"));
            }
        }
    }
}

#[test]
fn an_empty_source_publishes_an_empty_f64_gradient() {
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

#[test]
fn offset_expanded_and_transposed_sources_scatter_the_gradient_to_their_leaf() {
    for target in TARGETS {
        let dtype = target.dtype();

        // An offset source: lanes 2..6 of an eight-lane buffer become the tracked leaf. (A slice
        // of a tracked F64 tensor is refused because its adjoint is F32-only, so the offset is
        // taken before tracking starts.)
        let buffer = Tensor::from_slice(&[0.5f64; 8]).unwrap();
        let base = buffer
            .slice(0, SliceRange::new(2, 6))
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let values = pattern(4);
        seeded(&base.cast(dtype).unwrap(), target.seed(&[4], &values));
        assert_gradient(&gradient(&base), &values, &format!("{target:?} offset"));

        // A broadcast column: each of the four copies of a lane adds its seed (sums are exact).
        let base = leaf(&[1.0, 2.0, 3.0], &[3, 1]);
        let view = base.expand(&[3, 4]).unwrap();
        let values = pattern(12);
        seeded(&view.cast(dtype).unwrap(), target.seed(&[3, 4], &values));
        let want: Vec<f64> = values.chunks(4).map(|row| row.iter().sum()).collect();
        assert_gradient(&gradient(&base), &want, &format!("{target:?} expand"));

        // A transposed source: the seed of a [3, 2] output returns as the [2, 3] gradient.
        let base = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let view = base.transpose(0, 1).unwrap();
        let values = pattern(6);
        seeded(&view.cast(dtype).unwrap(), target.seed(&[3, 2], &values));
        let want: Vec<f64> = (0..6)
            .map(|index| values[(index % 3) * 2 + index / 3])
            .collect();
        assert_gradient(&gradient(&base), &want, &format!("{target:?} transpose"));
    }
}

#[test]
fn a_leaf_used_by_two_casts_accumulates_both_cotangents() {
    for target in TARGETS {
        let base = leaf(&[1.0, -2.0, 3.0, 0.25], &[4]);
        let first = base.cast(target.dtype()).unwrap();
        let second = base.cast(target.dtype()).unwrap();
        let values = pattern(4);
        seeded(&first.add(&second).unwrap(), target.seed(&[4], &values));
        let want: Vec<f64> = values.iter().map(|&value| 2.0 * value).collect();
        assert_gradient(&gradient(&base), &want, &format!("{target:?} shared leaf"));
    }
}

#[test]
fn an_f32_seed_widens_exactly_in_every_mode() {
    let seeds: Vec<f32> = [
        0x7fc1_2345u32,
        0xff81_2345,
        0x7f80_0000,
        0xff80_0000,
        0,
        0x8000_0000,
        1,
        0x8000_0001,
        0x3f80_0001,
        0xc049_0fdb,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x0080_0000,
    ]
    .map(f32::from_bits)
    .to_vec();
    let expected: Vec<f64> = seeds.iter().map(|&seed| f64::from(seed)).collect();

    for mode in MODES {
        let actual = cast_back(&F32_DTYPE, mode, Tensor::from_slice(&seeds).unwrap());
        assert_gradient(&actual, &expected, &format!("f32 {mode:?}"));
    }
}

#[test]
fn a_half_seed_widens_exactly_in_every_mode() {
    for (dtype, format) in [(&F16_DTYPE, BINARY16), (&BF16_DTYPE, BFLOAT16)] {
        let patterns = half_seed_patterns(format);
        let expected: Vec<f64> = patterns
            .iter()
            .map(|&bits| f64::from(format.decode(bits)))
            .collect();

        for mode in MODES {
            let seed = if dtype.identity() == F16_DTYPE.identity() {
                Tensor::from_slice(
                    &patterns
                        .iter()
                        .map(|&bits| F16::from_bits(bits))
                        .collect::<Vec<_>>(),
                )
            } else {
                Tensor::from_slice(
                    &patterns
                        .iter()
                        .map(|&bits| Bf16::from_bits(bits))
                        .collect::<Vec<_>>(),
                )
            };

            let actual = cast_back(dtype, mode, seed.unwrap());
            assert_gradient(
                &actual,
                &expected,
                &format!("{} {mode:?}", dtype.identity().name),
            );
        }
    }
}

#[test]
fn a_complex_seed_keeps_its_real_part_whatever_its_imaginary_part() {
    let components = [
        0.0f32,
        -0.0,
        1.5,
        -2.0,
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
    let expected: Vec<f64> = pairs.iter().map(|&(re, _)| f64::from(re)).collect();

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

#[test]
fn a_c128_seed_returns_every_f64_bit_of_its_real_part() {
    let components = [
        0.0,
        -0.0,
        1.0 + 2f64.powi(-40),
        -(1.0 + 3.0 * 2f64.powi(-52)),
        std::f64::consts::PI,
        1e300,
        -1e-300,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from(f32::MAX) * 4.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let pairs: Vec<(f64, f64)> = components
        .iter()
        .flat_map(|&re| components.iter().map(move |&im| (re, im)))
        .collect();
    let expected: Vec<f64> = pairs.iter().map(|&(re, _)| re).collect();

    for mode in MODES {
        let seed: Vec<C128> = pairs.iter().map(|&(re, im)| C128::new(re, im)).collect();
        let actual = cast_back(&C128_DTYPE, mode, Tensor::from_slice(&seed).unwrap());
        assert_gradient(&actual, &expected, &format!("c128 {mode:?}"));
    }
}

/// F64 values with ties, overflow, underflow, subnormals and nonfinites around F32 and halves.
fn rounding_probes() -> Vec<f64> {
    let halfway = f64::from(f32::MAX) + 2f64.powi(103);
    vec![
        0.0,
        -0.0,
        1.0 + 2f64.powi(-24),
        1.0 + 3.0 * 2f64.powi(-24),
        -(1.0 + 2f64.powi(-24)),
        1.0 + 2f64.powi(-11),
        1.0 + 3.0 * 2f64.powi(-11),
        1.0 + 2f64.powi(-8),
        1.0 + 3.0 * 2f64.powi(-8),
        1.0 + 2f64.powi(-40),
        65504.0,
        65519.0,
        65520.0,
        -65520.0,
        2f64.powi(-24),
        2f64.powi(-25),
        1.5 * 2f64.powi(-25),
        -(2f64.powi(-26)),
        6.0e-5,
        3.0e38,
        halfway,
        halfway.next_down(),
        f64::from(f32::MIN_POSITIVE) * 0.5,
        1e300,
        -1e300,
        1e-300,
        f64::from_bits(1),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]
}

/// A narrowing round trip `F64 -> through -> F64` rounds both the forward value and the seed
/// (the cotangent is cast back through the narrow dtype) and never errors, in any mode.
#[test]
fn a_narrowing_round_trip_rounds_the_value_and_the_seed_in_every_mode() {
    type Round = fn(f64) -> f64;

    let narrowings: [(&Dtype, Round); 5] = [
        (&F32_DTYPE, |value| f64::from(value as f32)),
        (&F16_DTYPE, |value| BINARY16.round_f64(value)),
        (&BF16_DTYPE, |value| BFLOAT16.round_f64(value)),
        (&C64_DTYPE, |value| f64::from(value as f32)),
        (&C128_DTYPE, |value| value),
    ];

    let probes = rounding_probes();
    for (through, round) in narrowings {
        let expected: Vec<f64> = probes.iter().map(|&value| round(value)).collect();
        for mode in MODES {
            let base = leaf(&probes, &[probes.len()]);
            let output = base
                .cast_with(through, CastOptions { mode })
                .unwrap()
                .cast(&F64_DTYPE)
                .unwrap();
            let context = format!("{} {mode:?}", through.identity().name);
            let forward = output.to_vec::<f64>().unwrap();
            let forward_bits: Vec<u64> = forward.iter().map(|value| value.to_bits()).collect();
            assert_gradient(&forward_bits, &expected, &format!("{context} value"));

            seeded(&output, Tensor::from_slice(&probes).unwrap());
            assert_gradient(&gradient(&base), &expected, &format!("{context} seed"));
        }
    }
}

/// An F64 to F32 to F64 trip must not round through a half: the F32 control is exact on F32 values.
#[test]
fn a_wide_round_trip_returns_the_f32_exact_seed_bit_for_bit() {
    let values = [
        0.5,
        -2.0,
        3.25,
        f64::from(f32::MAX),
        f64::from(f32::MIN_POSITIVE),
    ];

    for through in [&F32_DTYPE, &C64_DTYPE, &C128_DTYPE] {
        let base = leaf(&values, &[values.len()]);
        let output = base.cast(through).unwrap().cast(&F64_DTYPE).unwrap();
        seeded(&output, Tensor::from_slice(&values).unwrap());
        assert_gradient(&gradient(&base), &values, through.identity().name);
    }
}
