//! Gradient of a cast from a C64 source. A cotangent returns to the source as a C64 gradient, a
//! pair of F32 components: a real cotangent (F32, F64, F16, BF16) becomes the real part with an
//! imaginary part of +0 (an F64 cotangent rounds once to F32, a half cotangent widens exactly),
//! and a C128 cotangent keeps its imaginary part, rounding each component to F32. Every
//! expectation comes from the definitions (IEEE rounding by exact value arithmetic in `half` or
//! by a language `as f32`, a NaN's fields written out), never from `cast`. Seed rounding and
//! round trips are in `c64_seeds`; Bool and integer targets are in `c64_detached`. A tracked C64
//! leaf accepts `slice`, `expand` and `transpose` (probed at selection), so no layout is a
//! boundary.
use train_station::{
    BF16_DTYPE, C64, C64_DTYPE, C128, C128_DTYPE, CastMode, CastOptions, Dtype, ErrorKind, F16,
    F16_DTYPE, F32_DTYPE, F64_DTYPE, SliceRange, Tensor,
};

use super::half::{BFLOAT16, BINARY16, bf16_bits, f16_bits};
use super::{BackwardOptions, MODES};

/// A differentiable target of a C64 source (the same dtype returns the source).
#[derive(Clone, Copy, Debug)]
pub(super) enum Target {
    F32,
    F64,
    F16,
    Bf16,
    C128,
}

pub(super) const TARGETS: [Target; 5] = [
    Target::F32,
    Target::F64,
    Target::F16,
    Target::Bf16,
    Target::C128,
];

impl Target {
    pub(super) fn dtype(self) -> &'static Dtype {
        match self {
            Self::F32 => &F32_DTYPE,
            Self::F64 => &F64_DTYPE,
            Self::F16 => &F16_DTYPE,
            Self::Bf16 => &BF16_DTYPE,
            Self::C128 => &C128_DTYPE,
        }
    }

    /// A seed of `shape` whose lane `index` holds `reals[index]`, and for C128 also
    /// `imaginaries[index]`; each value is exactly representable in every target.
    fn seed(self, shape: &[usize], parts: Parts) -> Tensor {
        let (reals, imaginaries) = (parts.reals, parts.imaginaries);
        let flat = match self {
            Self::F32 => {
                Tensor::from_slice(&reals.iter().map(|&value| value as f32).collect::<Vec<_>>())
            }
            Self::F64 => Tensor::from_slice(reals),
            Self::F16 => Tensor::from_slice(
                &reals
                    .iter()
                    .map(|&value| f16_bits(value))
                    .collect::<Vec<F16>>(),
            ),
            Self::Bf16 => Tensor::from_slice(
                &reals
                    .iter()
                    .map(|&value| bf16_bits(value))
                    .collect::<Vec<_>>(),
            ),
            Self::C128 => Tensor::from_slice(
                &reals
                    .iter()
                    .zip(imaginaries)
                    .map(|(&re, &im)| C128::new(re, im))
                    .collect::<Vec<_>>(),
            ),
        };
        flat.unwrap().reshape(shape).unwrap()
    }

    /// The gradient lanes a seed of `reals` and `imaginaries` returns: a real target drops the
    /// imaginary part to +0, C128 keeps it.
    fn gradient_of(self, parts: Parts) -> Vec<[f32; 2]> {
        parts
            .reals
            .iter()
            .zip(parts.imaginaries)
            .map(|(&re, &im)| match self {
                Self::C128 => [re as f32, im as f32],
                _ => [re as f32, 0.0],
            })
            .collect()
    }
}

/// The real and imaginary seed values, one of each per lane.
#[derive(Clone, Copy)]
pub(super) struct Parts<'a> {
    pub(super) reals: &'a [f64],
    pub(super) imaginaries: &'a [f64],
}

/// How a NaN gradient component is compared.
#[derive(Clone, Copy)]
enum Nan {
    /// Any NaN equals any NaN (a payload is not part of the contract of a real cotangent).
    Any,
    /// The sign and the top payload bits must survive (the quiet bit is forced: narrowing quiets
    /// a signaling NaN).
    Payload,
}

/// A tracked C64 leaf holding `values`.
pub(super) fn leaf(values: &[C64], shape: &[usize]) -> Tensor {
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

/// The components of a C64 tensor as F32 bit patterns, `[real, imaginary]` per element.
pub(super) fn components(tensor: &Tensor) -> Vec<[u32; 2]> {
    tensor
        .to_vec::<C64>()
        .unwrap()
        .iter()
        .map(|value| [value.re.to_bits(), value.im.to_bits()])
        .collect()
}

/// The published C64 gradient of `source`: dtype and shape checked, components as bits.
pub(super) fn gradient(source: &Tensor) -> Vec<[u32; 2]> {
    let grad = source.grad().expect("a gradient was published");
    assert_eq!(grad.dtype().identity(), C64_DTYPE.identity());
    assert_eq!(grad.shape(), source.shape());
    components(&grad)
}

fn same_component(got: u32, want: f32, nan: Nan) -> bool {
    if !want.is_nan() {
        return got == want.to_bits();
    }

    let quiet = 0x0040_0000;

    match nan {
        Nan::Any => f32::from_bits(got).is_nan(),
        Nan::Payload => {
            f32::from_bits(got).is_nan()
                && got >> 31 == want.to_bits() >> 31
                && (got & 0x007f_ffff) | quiet == (want.to_bits() & 0x007f_ffff) | quiet
        }
    }
}

/// The expected `[real, imaginary]` gradient lanes and how their NaNs are compared.
#[derive(Clone, Copy)]
pub(super) struct Expected<'a> {
    lanes: &'a [[f32; 2]],
    nan: Nan,
}

impl<'a> Expected<'a> {
    /// Any NaN equals any NaN.
    pub(super) fn any_nan(lanes: &'a [[f32; 2]]) -> Self {
        Self {
            lanes,
            nan: Nan::Any,
        }
    }

    /// A NaN keeps its sign and top payload bits.
    pub(super) fn nan_payload(lanes: &'a [[f32; 2]]) -> Self {
        Self {
            lanes,
            nan: Nan::Payload,
        }
    }
}

/// Bit equality of every component with its expectation, except for NaN as the expectation says.
pub(super) fn assert_gradient(actual: &[[u32; 2]], expected: Expected, context: &str) {
    assert_eq!(actual.len(), expected.lanes.len(), "{context}");
    for (lane, (got, want)) in actual.iter().zip(expected.lanes).enumerate() {
        for part in 0..2 {
            assert!(
                same_component(got[part], want[part], expected.nan),
                "{context} lane {lane} part {part}: got {:#010x}, want {:#010x}",
                got[part],
                want[part].to_bits()
            );
        }
    }
}

/// The F32 value an F64 value rounds to: nearest, ties to even, overflowing to infinity. A
/// NaN keeps its sign and top 23 payload bits, written from the binary64 fields.
pub(super) fn narrow(value: f64) -> f32 {
    if !value.is_nan() {
        return value as f32;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 63) as u32) << 31;
    let payload = ((bits & 0x000f_ffff_ffff_ffff) >> 29) as u32;
    f32::from_bits(sign | 0x7f80_0000 | payload | 0x0040_0000)
}

/// A differentiable target and the cast mode.
#[derive(Clone, Copy)]
pub(super) struct Route {
    pub(super) target: Target,
    pub(super) mode: CastMode,
}

/// `base.cast_with(route)` seeded with `seed`, returning the leaf's gradient.
fn through_cast(route: Route, base: &Tensor, seed: Tensor) -> Vec<[u32; 2]> {
    let output = base
        .cast_with(route.target.dtype(), CastOptions { mode: route.mode })
        .unwrap();

    assert_eq!(output.dtype().identity(), route.target.dtype().identity());
    assert_eq!(output.shape(), base.shape());

    seeded(&output, seed);
    gradient(base)
}

/// Gradient of `leaf.cast_with(dtype, mode)` seeded with `seed` (one lane per element).
pub(super) fn cast_back(dtype: &Dtype, mode: CastMode, seed: Tensor) -> Vec<[u32; 2]> {
    let lanes = seed.shape()[0];
    let base = leaf(&vec![C64::new(1.0, -1.0); lanes], &[lanes]);
    seeded(&base.cast_with(dtype, CastOptions { mode }).unwrap(), seed);
    gradient(&base)
}

/// Small dyadic seeds: exact in F16, BF16, F32 and F64.
fn pattern(count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| ((index % 9) as f64 - 4.0) * 0.25)
        .collect()
}

/// Distinct imaginary seeds, so a C128 gradient that read the wrong component would differ.
fn imaginary_pattern(count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| ((index * 5 % 11) as f64 - 5.0) * 0.125 - 0.0625)
        .collect()
}

/// Distinct source values, so a gradient that depended on the forward value would differ.
pub(super) fn source_values(count: usize) -> Vec<C64> {
    (0..count)
        .map(|index| C64::new(index as f32 * 0.5 - 3.0, 1.0 - index as f32 * 0.25))
        .collect()
}

/// Seed values for `count` lanes, and the gradient a `target` seeded with them returns.
struct Case {
    target: Target,
    reals: Vec<f64>,
    imaginaries: Vec<f64>,
}

impl Case {
    fn new(target: Target, count: usize) -> Self {
        Self {
            target,
            reals: pattern(count),
            imaginaries: imaginary_pattern(count),
        }
    }

    fn parts(&self) -> Parts<'_> {
        Parts {
            reals: &self.reals,
            imaginaries: &self.imaginaries,
        }
    }

    fn seed(&self, shape: &[usize]) -> Tensor {
        self.target.seed(shape, self.parts())
    }

    /// The gradient lanes when output lane `index` takes seed lane `order[index]`, summed over
    /// each group of `group` consecutive output lanes (a broadcast column).
    fn gradient(&self, order: &[usize], group: usize) -> Vec<[f32; 2]> {
        let pick = |values: &[f64]| -> Vec<f64> {
            order
                .chunks(group)
                .map(|lanes| lanes.iter().map(|&lane| values[lane]).sum())
                .collect()
        };
        self.target.gradient_of(Parts {
            reals: &pick(&self.reals),
            imaginaries: &pick(&self.imaginaries),
        })
    }
}

#[test]
fn scalar_vector_and_rank_five_return_the_seed_as_a_c64_gradient() {
    for target in TARGETS {
        for mode in MODES {
            for shape in [&[][..], &[7], &[2, 3, 2, 2, 3]] {
                let count: usize = shape.iter().product();
                let case = Case::new(target, count);
                let actual = through_cast(
                    Route { target, mode },
                    &leaf(&source_values(count), shape),
                    case.seed(shape),
                );

                let order: Vec<usize> = (0..count).collect();
                assert_gradient(
                    &actual,
                    Expected::any_nan(&case.gradient(&order, 1)),
                    &format!("{target:?} {mode:?} {shape:?}"),
                );
            }
        }
    }
}

#[test]
fn an_empty_source_publishes_an_empty_c64_gradient() {
    for target in TARGETS {
        for shape in [&[0usize][..], &[3, 0], &[0, 2, 0]] {
            let route = Route {
                target,
                mode: CastMode::Exact,
            };
            let case = Case::new(target, 0);
            let actual = through_cast(route, &leaf(&[], shape), case.seed(shape));
            assert!(actual.is_empty());
        }
    }
}

/// A real scalar result takes the implicit seed one and returns it as a complex gradient with a
/// +0 imaginary part; a complex result has no implicit seed and is refused.
#[test]
fn only_a_real_result_has_an_implicit_seed() {
    for target in TARGETS {
        let base = leaf(&[C64::new(2.0, 3.0)], &[]);
        let output = base.cast(target.dtype()).unwrap();

        if matches!(target, Target::C128) {
            let error = output
                .backward()
                .expect_err("a complex result needs a seed");
            assert_eq!(error.kind(), ErrorKind::Gradient, "{target:?}");
            assert!(base.grad().is_none(), "{target:?}");
        } else {
            output.backward().unwrap();
            let want = [[1.0, 0.0]];
            assert_gradient(
                &gradient(&base),
                Expected::any_nan(&want),
                &format!("{target:?}"),
            );
        }
    }
}

#[test]
fn offset_expanded_and_transposed_sources_scatter_the_gradient_to_their_leaf() {
    for target in TARGETS {
        let dtype = target.dtype();
        let name = format!("{target:?}");

        // An interior slice of the tracked leaf: lanes 2..6 of eight.
        let base = leaf(&source_values(8), &[8]);
        let view = base.slice(0, SliceRange::new(2, 6)).unwrap();
        let case = Case::new(target, 4);
        seeded(&view.cast(dtype).unwrap(), case.seed(&[4]));

        let mut want = vec![[0.0; 2]; 2];
        want.extend(case.gradient(&[0, 1, 2, 3], 1));
        want.extend([[0.0; 2]; 2]);

        assert_gradient(
            &gradient(&base),
            Expected::any_nan(&want),
            &format!("{name} slice"),
        );

        // An offset buffer: lanes 2..6 of an untracked buffer become the tracked leaf.
        let base = Tensor::from_slice(&source_values(8))
            .unwrap()
            .slice(0, SliceRange::new(2, 6))
            .unwrap()
            .requires_grad(true)
            .unwrap();
        seeded(&base.cast(dtype).unwrap(), case.seed(&[4]));

        assert_gradient(
            &gradient(&base),
            Expected::any_nan(&case.gradient(&[0, 1, 2, 3], 1)),
            &format!("{name} offset"),
        );

        // A broadcast column: each of the four copies of a lane adds its seed (sums are exact).
        let base = leaf(&source_values(3), &[3, 1]);
        let view = base.expand(&[3, 4]).unwrap();
        let case = Case::new(target, 12);
        seeded(&view.cast(dtype).unwrap(), case.seed(&[3, 4]));
        let identity: Vec<usize> = (0..12).collect();

        assert_gradient(
            &gradient(&base),
            Expected::any_nan(&case.gradient(&identity, 4)),
            &format!("{name} expand"),
        );

        // A transposed source: the seed of a [3, 2] output returns as the [2, 3] gradient.
        let base = leaf(&source_values(6), &[2, 3]);
        let view = base.transpose(0, 1).unwrap();
        let case = Case::new(target, 6);
        seeded(&view.cast(dtype).unwrap(), case.seed(&[3, 2]));
        let order: Vec<usize> = (0..6).map(|index| (index % 3) * 2 + index / 3).collect();

        assert_gradient(
            &gradient(&base),
            Expected::any_nan(&case.gradient(&order, 1)),
            &format!("{name} transpose"),
        );
    }
}

#[test]
fn a_leaf_used_by_two_casts_accumulates_both_cotangents() {
    for target in TARGETS {
        let base = leaf(&source_values(4), &[4]);
        let first = base.cast(target.dtype()).unwrap();
        let second = base.cast(target.dtype()).unwrap();
        let case = Case::new(target, 4);
        seeded(&first.add(&second).unwrap(), case.seed(&[4]));
        let doubled: Vec<[f32; 2]> = case
            .gradient(&[0, 1, 2, 3], 1)
            .iter()
            .map(|lane| [2.0 * lane[0], 2.0 * lane[1]])
            .collect();

        assert_gradient(
            &gradient(&base),
            Expected::any_nan(&doubled),
            &format!("{target:?} shared leaf"),
        );
    }
}

/// The half formats and `narrow` round where this module says they do.
#[test]
fn the_oracles_match_known_patterns() {
    assert_eq!(narrow(1.0 + 2f64.powi(-24)), 1.0);
    assert_eq!(
        narrow(1.0 + 2f64.powi(-24) + 2f64.powi(-40)),
        1.0 + 2f32.powi(-23)
    );
    assert_eq!(narrow(2f64.powi(128) - 2f64.powi(103)), f32::INFINITY);
    assert_eq!(
        narrow(2f64.powi(128) - 2f64.powi(103) - 2f64.powi(80)),
        f32::MAX
    );
    assert_eq!(narrow(2f64.powi(-150)), 0.0);
    assert_eq!(
        narrow(f64::from_bits(0xfff1_2345_6789_abcd)).to_bits(),
        0xffc9_1a2b
    );
    assert_eq!(BINARY16.round(65520.0), f32::INFINITY);
    assert_eq!(BFLOAT16.round(1.0 + 2f32.powi(-8)), 1.0);
}
