//! R03.03c12d: the scalar one-sided `clamp_min` and `clamp_max` (and in-place forms) on F32, F64,
//! F16 and BF16 against LibTorch 2.14. The tables are the bit words of the native probe
//! `r03-03c12d-probe.cpp` (ATen's own CPU kernels; oneDNN disabled) for twenty-two input classes
//! (NaN of both signs, infinities, both zeros, a subnormal, ordinary values, values that are not
//! exactly representable in a half format, the half extremes) against thirteen bounds (NaN,
//! infinities, signed zeros, f32 values that round in a half format, the half extremes) with the
//! value and four seeded gradients. Everything is selection, so every word agrees exactly except
//! a NaN, which agrees as a class. The bounds are the library's f32 attributes, widened exactly
//! for F64.
#![allow(clippy::min_ident_chars)]
#[rustfmt::skip]
mod table_bf16;
#[rustfmt::skip]
mod table_f16;
#[rustfmt::skip]
mod table_f32;
#[rustfmt::skip]
mod table_f64;

use train_station::{BackwardOptions, Bf16, ErrorKind, F16, Tensor, no_grad};

/// An element type whose bit pattern is the probe's word.
trait Word: train_station::Element + Copy {
    const NAME: &'static str;
    fn from_word(word: u64) -> Self;
    fn to_word(self) -> u64;
    fn is_nan_word(word: u64) -> bool;
}

macro_rules! word {
    ($type:ty, $name:literal, $from:expr, $to:expr, $nan:expr) => {
        impl Word for $type {
            const NAME: &'static str = $name;

            fn from_word(word: u64) -> Self {
                $from(word)
            }

            fn to_word(self) -> u64 {
                $to(self)
            }

            fn is_nan_word(word: u64) -> bool {
                $nan(word)
            }
        }
    };
}
word!(
    f32,
    "f32",
    |word| f32::from_bits(word as u32),
    |value: f32| u64::from(value.to_bits()),
    |word| { f32::from_bits(word as u32).is_nan() }
);
word!(f64, "f64", f64::from_bits, f64::to_bits, |word| {
    f64::from_bits(word).is_nan()
});
word!(
    F16,
    "f16",
    |word| F16::from_bits(word as u16),
    |value: F16| u64::from(value.to_bits()),
    |word| F16::from_bits(word as u16).to_f32().is_nan()
);
word!(
    Bf16,
    "bf16",
    |word| Bf16::from_bits(word as u16),
    |value: Bf16| u64::from(value.to_bits()),
    |word| Bf16::from_bits(word as u16).to_f32().is_nan()
);

/// The two one-sided forms: `lower` is `clamp_min`, else `clamp_max`.
#[derive(Clone, Copy)]
struct Side {
    lower: bool,
}

impl Side {
    const BOTH: [Self; 2] = [Self { lower: true }, Self { lower: false }];

    fn name(self) -> &'static str {
        if self.lower { "clamp_min" } else { "clamp_max" }
    }

    fn apply(self, tensor: &Tensor, bound: f32) -> Result<Tensor, train_station::TensorError> {
        if self.lower {
            tensor.clamp_min(bound)
        } else {
            tensor.clamp_max(bound)
        }
    }

    fn apply_in_place(
        self,
        tensor: &mut Tensor,
        bound: f32,
    ) -> Result<(), train_station::TensorError> {
        if self.lower {
            tensor.clamp_min_(bound)
        } else {
            tensor.clamp_max_(bound)
        }
    }
}

struct Tables {
    inputs: &'static [u64],
    bounds: &'static [u64],
    seeds: &'static [u64],
    value: [&'static [u64]; 2],
    grads: [[&'static [u64]; 4]; 2],
}

macro_rules! tables {
    ($module:ident) => {
        Tables {
            inputs: $module::INPUTS,
            bounds: $module::BOUNDS,
            seeds: $module::SEEDS,
            value: [$module::MIN_VALUE, $module::MAX_VALUE],
            grads: [
                [
                    $module::MIN_GRAD_0,
                    $module::MIN_GRAD_1,
                    $module::MIN_GRAD_2,
                    $module::MIN_GRAD_3,
                ],
                [
                    $module::MAX_GRAD_0,
                    $module::MAX_GRAD_1,
                    $module::MAX_GRAD_2,
                    $module::MAX_GRAD_3,
                ],
            ],
        }
    };
}

impl Tables {
    /// The f32 attribute of every bound, in order.
    fn bounds(&self) -> Vec<f32> {
        self.bounds
            .iter()
            .map(|&word| f64::from_bits(word) as f32)
            .collect()
    }
}

fn tensor<T: Word>(words: &[u64], shape: &[usize]) -> Tensor {
    let values: Vec<T> = words.iter().map(|&word| T::from_word(word)).collect();
    Tensor::from_slice(&values).unwrap().reshape(shape).unwrap()
}

fn words_of<T: Word>(tensor: &Tensor) -> Vec<u64> {
    tensor
        .contiguous()
        .unwrap()
        .to_vec::<T>()
        .unwrap()
        .into_iter()
        .map(T::to_word)
        .collect()
}

fn gradient<T: Word>(leaf: &Tensor, output: &Tensor, seed: u64) -> Vec<u64> {
    let seed = tensor::<T>(&vec![seed; output.numel()], output.shape());
    output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();
    words_of::<T>(&leaf.grad().expect("gradient"))
}

/// Differences between `actual` and `wanted`: a NaN agrees with any NaN, everything else by bits.
fn differences<T: Word>(
    label: &str,
    (actual, wanted): (&[u64], &[u64]),
    inputs: &[u64],
) -> Vec<String> {
    let width = inputs.len();
    actual
        .iter()
        .zip(wanted)
        .enumerate()
        .filter(|(_, (got, want))| {
            got != want && !(T::is_nan_word(**got) && T::is_nan_word(**want))
        })
        .map(|(index, (got, want))| {
            format!(
                "{label} bound {} input {:#x}: {got:#x} vs LibTorch {want:#x}",
                index / width,
                inputs[index % width]
            )
        })
        .collect()
}

fn grid_matches<T: Word>(tables: &Tables) -> Vec<String> {
    let mut found = Vec::new();
    let width = tables.inputs.len();

    for (slot, side) in Side::BOTH.into_iter().enumerate() {
        let mut value = Vec::new();
        let mut grads: [Vec<u64>; 4] = Default::default();

        for bound in tables.bounds() {
            let leaf = tensor::<T>(tables.inputs, &[width]);
            value.extend(words_of::<T>(&side.apply(&leaf, bound).unwrap()));

            for (grad, &seed) in grads.iter_mut().zip(tables.seeds) {
                let leaf = tensor::<T>(tables.inputs, &[width])
                    .requires_grad(true)
                    .unwrap();
                let output = side.apply(&leaf, bound).unwrap();
                grad.extend(gradient::<T>(&leaf, &output, seed));
            }
        }

        found.extend(differences::<T>(
            &format!("{} {} value", T::NAME, side.name()),
            (&value, tables.value[slot]),
            tables.inputs,
        ));

        for (index, grad) in grads.iter().enumerate() {
            found.extend(differences::<T>(
                &format!("{} {} gradient seed {index}", T::NAME, side.name()),
                (grad, tables.grads[slot][index]),
                tables.inputs,
            ));
        }
    }

    found
}

#[test]
fn values_and_seeded_gradients_match_libtorch() {
    let mut found = grid_matches::<f32>(&tables!(table_f32));
    found.extend(grid_matches::<f64>(&tables!(table_f64)));
    found.extend(grid_matches::<F16>(&tables!(table_f16)));
    found.extend(grid_matches::<Bf16>(&tables!(table_bf16)));

    assert!(
        found.is_empty(),
        "{} differences:\n{}",
        found.len(),
        found.join("\n")
    );
}

/// In place equals the functional bits, a tracked leaf is refused and left unchanged, and
/// `no_grad` accepts.
fn in_place_equals_functional<T: Word>(tables: &Tables) {
    let width = tables.inputs.len();
    for side in Side::BOTH {
        for bound in tables.bounds() {
            let label = format!("{} {} {bound:?}", T::NAME, side.name());
            let functional = words_of::<T>(
                &side
                    .apply(&tensor::<T>(tables.inputs, &[width]), bound)
                    .unwrap(),
            );

            let mut target = tensor::<T>(tables.inputs, &[width]);
            side.apply_in_place(&mut target, bound).unwrap();
            assert_eq!(words_of::<T>(&target), functional, "{label}");

            let mut leaf = tensor::<T>(tables.inputs, &[width])
                .requires_grad(true)
                .unwrap();
            assert_eq!(
                side.apply_in_place(&mut leaf, bound)
                    .expect_err("leaf")
                    .kind(),
                ErrorKind::Gradient,
                "{label}"
            );
            assert_eq!(words_of::<T>(&leaf), tables.inputs, "{label}");
            {
                let _guard = no_grad();
                side.apply_in_place(&mut leaf, bound).unwrap();
            }
            assert_eq!(words_of::<T>(&leaf), functional, "{label}");
        }
    }
}

#[test]
fn in_place_forms_equal_the_functional_forms() {
    in_place_equals_functional::<f32>(&tables!(table_f32));
    in_place_equals_functional::<f64>(&tables!(table_f64));
    in_place_equals_functional::<F16>(&tables!(table_f16));
    in_place_equals_functional::<Bf16>(&tables!(table_bf16));
}

/// Every prefix of the inputs (each vector width and tail) and a transposed view give the full
/// result's bits, and the empty shapes keep their shape.
fn layouts_follow_the_grid<T: Word>(tables: &Tables) {
    let width = tables.inputs.len();
    for side in Side::BOTH {
        for bound in tables.bounds().into_iter().take(8) {
            let label = format!("{} {} {bound:?}", T::NAME, side.name());
            let full = words_of::<T>(
                &side
                    .apply(&tensor::<T>(tables.inputs, &[width]), bound)
                    .unwrap(),
            );

            for length in 1..=width {
                let input = tensor::<T>(&tables.inputs[..length], &[length]);
                assert_eq!(
                    words_of::<T>(&side.apply(&input, bound).unwrap()),
                    full[..length],
                    "{label} prefix {length}"
                );
            }

            let columns = width / 2;
            let view = tensor::<T>(&tables.inputs[..2 * columns], &[2, columns])
                .transpose(0, 1)
                .unwrap();
            let wanted: Vec<u64> = (0..columns)
                .flat_map(|column| [full[column], full[columns + column]])
                .collect();
            assert_eq!(
                words_of::<T>(&side.apply(&view, bound).unwrap()),
                wanted,
                "{label} transposed"
            );

            let empty = tensor::<T>(&[], &[0, 3]).requires_grad(true).unwrap();
            assert_eq!(
                side.apply(&empty, bound).unwrap().shape(),
                [0, 3],
                "{label}"
            );
        }
    }
}

#[test]
fn prefixes_views_and_empty_shapes_follow_the_grid() {
    layouts_follow_the_grid::<f32>(&tables!(table_f32));
    layouts_follow_the_grid::<f64>(&tables!(table_f64));
    layouts_follow_the_grid::<F16>(&tables!(table_f16));
    layouts_follow_the_grid::<Bf16>(&tables!(table_bf16));
}

/// A finite half bound beyond the format's largest value is a `Dtype` error from either side
/// (ATen's checked Scalar conversion, as for the two-sided clamp); infinities and NaN are
/// accepted, and F32 and F64 accept every f32 bound.
#[test]
fn half_bounds_beyond_the_format_range_are_refused() {
    let half = tensor::<F16>(&[0x3800, 0x4000], &[2]);
    let brain = tensor::<Bf16>(&[0x3f00, 0x4000], &[2]);

    for side in Side::BOTH {
        for bound in [
            65504.0f32,
            -65504.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            side.apply(&half, bound).unwrap();
        }

        for bound in [65520.0f32, -65520.0, 1e5, 3.4e38, f32::MAX, f32::MIN] {
            assert_eq!(
                side.apply(&half, bound).expect_err("f16").kind(),
                ErrorKind::Dtype,
                "{} f16 {bound}",
                side.name()
            );

            let mut target = half.clone();
            assert_eq!(
                side.apply_in_place(&mut target, bound)
                    .expect_err("in place")
                    .kind(),
                ErrorKind::Dtype
            );
            side.apply(&tensor::<f64>(&[0x3fe0_0000_0000_0000], &[1]), bound)
                .unwrap();
            side.apply(&tensor::<f32>(&[0x3f00_0000], &[1]), bound)
                .unwrap();
        }

        side.apply(&brain, 3.3895e38).unwrap();
        side.apply(&brain, -65520.0).unwrap();

        for bound in [3.4e38f32, f32::MAX, f32::MIN] {
            assert_eq!(
                side.apply(&brain, bound).expect_err("bf16").kind(),
                ErrorKind::Dtype,
                "{} bf16 {bound}",
                side.name()
            );
        }
    }
}

/// A half tensor rounds the bound to its format: with `0.3f32` the F16 bound is the nearest half
/// (`0x34cd`, above `0.3f32`), so the input `0x34cd` equals the bound and its derivative is exactly
/// zero (`clamp_min` passes only `x > bound`: the unrounded `0.3f32` would pass it), while the
/// input `0x34cc` below the bound passes through `clamp_max`. An `f32` bound widens exactly for
/// F64: the f64 input `0.1` is below `0.2f32` and becomes it (an `f64` bound is kept as given;
/// see `unary_clamp_wide_bound`).
#[test]
fn bounds_round_to_the_tensor_dtype() {
    let seed = tensor::<F16>(&[0x3c00, 0x3c00], &[2]);

    for (side, inputs, wanted) in [
        (Side::BOTH[0], [0x34cd, 0x3800], [0, 0x3c00]),
        (Side::BOTH[1], [0x34cc, 0x34cd], [0x3c00, 0]),
    ] {
        let leaf = tensor::<F16>(&inputs, &[2]).requires_grad(true).unwrap();
        side.apply(&leaf, 0.3)
            .unwrap()
            .backward_with(
                BackwardOptions::new()
                    .with_seed(seed.clone())
                    .with_retain(false),
            )
            .unwrap();

        assert_eq!(
            words_of::<F16>(&leaf.grad().unwrap()),
            wanted,
            "{}",
            side.name()
        );
    }

    let wide = Tensor::from_slice(&[0.1f64]).unwrap();
    let clamped = wide.clamp_min(0.2f32).unwrap().to_vec::<f64>().unwrap()[0];
    assert_eq!(clamped.to_bits(), f64::from(0.2f32).to_bits());
}

/// The one-sided forms equal the two-sided clamp with the other bound open in value, and differ
/// in gradient only at an infinity on the kept side: `clamp_min(2)` passes the seed for `+inf`
/// where `clamp(2, +inf)` does not (it is strictly inside neither), and likewise `clamp_max` for
/// `-inf`.
#[test]
fn one_sided_gradient_keeps_the_infinity_on_the_kept_side() {
    let values = [f32::NEG_INFINITY, 0.0, 2.0, 5.0, f32::INFINITY, f32::NAN];
    let grad_of = |build: &dyn Fn(&Tensor) -> Tensor| {
        let leaf = Tensor::from_slice(&values)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        build(&leaf).sum().unwrap().backward().unwrap();
        leaf.grad().unwrap().to_vec::<f32>().unwrap()
    };

    assert_eq!(
        grad_of(&|leaf| leaf.clamp_min(2.0).unwrap()),
        [0.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    );
    assert_eq!(
        grad_of(&|leaf| leaf.clamp(2.0, f32::INFINITY).unwrap()),
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    );
    assert_eq!(
        grad_of(&|leaf| leaf.clamp_max(2.0).unwrap()),
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    );

    let two_sided = Tensor::from_slice(&values)
        .unwrap()
        .clamp(2.0, f32::INFINITY)
        .unwrap();
    let one_sided = Tensor::from_slice(&values).unwrap().clamp_min(2.0).unwrap();
    let bits = |tensor: &Tensor| -> Vec<u32> {
        tensor
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };

    assert_eq!(bits(&two_sided)[..5], bits(&one_sided)[..5]);
}
