//! Gradient of a cast from an F32 source on the public API. A cotangent returns to the source
//! as an F32 gradient: the real part of a complex seed, an exact widening of a half seed and a
//! rounded F64 seed. Every expectation is written here from the definitions (IEEE rounding by
//! exact value arithmetic, half decoding from its fields, `re` of a complex pair), never by
//! calling `cast`. Bool and integer targets are in `detached`. `f64_source` and `f64_detached`
//! repeat the matrix for an F64 source, whose gradient returns as F64; `f16_source` and
//! `f16_detached` repeat it for an F16 source, whose gradient returns as F16; `bf16_source` and
//! `bf16_detached` repeat it for a BF16 source, whose gradient returns as BF16; `c64_source`, `c64_seeds` and
//! `c64_detached` repeat it for a C64 source, whose gradient returns as C64 (a real cotangent with
//! an imaginary part of +0, a C128 cotangent with its imaginary part kept); `c128_source`,
//! `c128_seeds` and `c128_detached` repeat it for a C128 source, whose gradient returns as C128
//! and never rounds (a real cotangent with an imaginary part of +0, a C64 cotangent widened
//! exactly with its imaginary part kept).
mod bf16_detached;
mod bf16_source;
mod c128_detached;
mod c128_seeds;
mod c128_source;
mod c64_detached;
mod c64_seeds;
mod c64_source;
mod detached;
mod f16_detached;
mod f16_source;
mod f64_detached;
mod f64_source;
mod half;
mod special;

use train_station::{
    BF16_DTYPE, BackwardOptions, C64, C64_DTYPE, C128, C128_DTYPE, CastMode, CastOptions, Dtype,
    F16_DTYPE, F32_DTYPE, F64_DTYPE, SliceRange, Tensor,
};

const MODES: [CastMode; 3] = [CastMode::Exact, CastMode::Truncate, CastMode::Saturate];

/// A differentiable cast target and the one seed element type its output carries.
#[derive(Clone, Copy, Debug)]
enum Target {
    F64,
    F16,
    Bf16,
    C64,
    C128,
}

const TARGETS: [Target; 5] = [
    Target::F64,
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
            Self::F64 => &F64_DTYPE,
            Self::F16 => &F16_DTYPE,
            Self::Bf16 => &BF16_DTYPE,
            Self::C64 => &C64_DTYPE,
            Self::C128 => &C128_DTYPE,
        }
    }

    /// A seed of `shape` holding `values`, each exactly representable in every target.
    fn seed(self, shape: &[usize], values: &[f64]) -> Tensor {
        let flat = match self {
            Self::F64 => Tensor::from_slice(values),
            Self::F16 => Tensor::from_slice(
                &values
                    .iter()
                    .map(|&value| half::f16_bits(value))
                    .collect::<Vec<_>>(),
            ),
            Self::Bf16 => Tensor::from_slice(
                &values
                    .iter()
                    .map(|&value| half::bf16_bits(value))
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

fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn seeded(output: &Tensor, seed: Tensor) {
    output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();
}

/// The published F32 gradient of `source`: dtype and shape checked, values as bits.
fn gradient(source: &Tensor) -> Vec<u32> {
    let grad = source.grad().expect("a gradient was published");
    assert_eq!(grad.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(grad.shape(), source.shape());

    grad.to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// Bit equality, except that any NaN equals any NaN (a payload is not part of the contract).
fn assert_gradient(actual: &[u32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (lane, (&got, want)) in actual.iter().zip(expected).enumerate() {
        let same = if want.is_nan() {
            f32::from_bits(got).is_nan()
        } else {
            got == want.to_bits()
        };

        assert!(
            same,
            "{context} lane {lane}: got {:#010x}, want {:#010x}",
            got,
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
fn through_cast(route: Route, base: &Tensor, seed: Tensor) -> Vec<u32> {
    let output = base
        .cast_with(route.target.dtype(), CastOptions { mode: route.mode })
        .unwrap();

    assert_eq!(output.dtype().identity(), route.target.dtype().identity());
    assert_eq!(output.shape(), base.shape());

    seeded(&output, seed);
    gradient(base)
}

/// Small dyadic seeds: exact in F16, BF16, F32, F64 and as a complex real part.
fn pattern(count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| ((index % 9) as f64 - 4.0) * 0.25)
        .collect()
}

fn as_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&value| value as f32).collect()
}

#[test]
fn scalar_vector_and_rank_five_return_the_real_seed_in_f32() {
    for target in TARGETS {
        for mode in MODES {
            for shape in [&[][..], &[7], &[2, 3, 2, 2, 3]] {
                let count: usize = shape.iter().product();
                let source: Vec<f32> = (0..count).map(|index| index as f32 * 0.5 - 3.0).collect();
                let values = pattern(count);
                let actual = through_cast(
                    Route { target, mode },
                    &leaf(&source, shape),
                    target.seed(shape, &values),
                );
                assert_gradient(
                    &actual,
                    &as_f32(&values),
                    &format!("{target:?} {mode:?} {shape:?}"),
                );
            }
        }
    }
}

#[test]
fn an_empty_source_publishes_an_empty_f32_gradient() {
    for target in TARGETS {
        for shape in [&[0usize][..], &[3, 0], &[0, 2, 0]] {
            let route = Route {
                target,
                mode: CastMode::Exact,
            };
            let actual = through_cast(route, &leaf(&[], shape), target.seed(shape, &[]));
            assert!(actual.is_empty());
        }
    }
}

#[test]
fn offset_expanded_and_transposed_sources_scatter_the_gradient_to_their_leaf() {
    for target in TARGETS {
        let dtype = target.dtype();

        // An interior slice: lanes 2..6 of eight; the rest of the leaf has a zero gradient.
        let base = leaf(&[0.5; 8], &[8]);
        let view = base.slice(0, SliceRange::new(2, 6)).unwrap();
        let values = pattern(4);
        seeded(&view.cast(dtype).unwrap(), target.seed(&[4], &values));

        let mut want = vec![0.0; 2];
        want.extend(as_f32(&values));
        want.extend([0.0; 2]);
        assert_gradient(&gradient(&base), &want, &format!("{target:?} slice"));

        // A broadcast column: each of the four copies of a lane adds its seed (sums are exact).
        let base = leaf(&[1.0, 2.0, 3.0], &[3, 1]);
        let view = base.expand(&[3, 4]).unwrap();
        let values = pattern(12);
        seeded(&view.cast(dtype).unwrap(), target.seed(&[3, 4], &values));
        let want: Vec<f32> = values
            .chunks(4)
            .map(|row| row.iter().sum::<f64>() as f32)
            .collect();
        assert_gradient(&gradient(&base), &want, &format!("{target:?} expand"));

        // A transposed source: the seed of a [3, 2] output returns as the [2, 3] gradient.
        let base = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let view = base.transpose(0, 1).unwrap();
        let values = pattern(6);
        seeded(&view.cast(dtype).unwrap(), target.seed(&[3, 2], &values));
        let want: Vec<f32> = (0..6)
            .map(|index| values[(index % 3) * 2 + index / 3] as f32)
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
        let want: Vec<f32> = values.iter().map(|&value| 2.0 * value as f32).collect();
        assert_gradient(&gradient(&base), &want, &format!("{target:?} shared leaf"));
    }
}

#[test]
fn the_round_trip_to_f64_returns_the_f32_seed_bit_for_bit() {
    let seeds: Vec<f32> = [
        0x7fc1_2345u32,
        0xff81_2345,
        0x7f80_0000,
        0xff80_0000,
        0,
        0x8000_0000,
        1,
        0x3f80_0001,
        0xc049_0fdb,
        0x7f7f_ffff,
    ]
    .map(f32::from_bits)
    .to_vec();

    for through in [&F64_DTYPE, &C64_DTYPE, &C128_DTYPE] {
        let base = leaf(&vec![1.0; seeds.len()], &[seeds.len()]);
        let output = base.cast(through).unwrap().cast(&F32_DTYPE).unwrap();
        seeded(&output, Tensor::from_slice(&seeds).unwrap());
        assert_gradient(&gradient(&base), &seeds, through.identity().name);
    }
}
