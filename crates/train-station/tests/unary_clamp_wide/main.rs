//! R03.03c12b: scalar-bound `clamp` and `clamp_` on F64, F16 and BF16 against LibTorch 2.14. The
//! tables are the bit words of the native probe `r03-03c12b-probe.cpp` (ATen's own CPU kernels;
//! oneDNN disabled) for twenty-two input classes (NaN of both signs, infinities, both zeros, a
//! subnormal, ordinary values, values that are not exactly representable in a half format, the
//! half extremes) against twenty bound pairs (ordered, reversed, equal, NaN in either, infinite,
//! signed zero, f32 values that round in a half format) with the value and four seeded gradients.
//! Everything is selection, so every word agrees exactly except a NaN, which agrees as a class.
//! The bounds are the library's f32 attributes, widened exactly for F64.
#![allow(clippy::min_ident_chars)]
#[rustfmt::skip]
mod table_bf16;
#[rustfmt::skip]
mod table_f16;
#[rustfmt::skip]
mod table_f64;

use train_station::{
    BackwardOptions, Bf16, C64_DTYPE, C128_DTYPE, ErrorKind, F16, Tensor, U16_DTYPE, U32_DTYPE,
    U64_DTYPE, no_grad,
};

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

struct Tables {
    inputs: &'static [u64],
    bounds: &'static [u64],
    seeds: &'static [u64],
    value: &'static [u64],
    grads: [&'static [u64]; 4],
}

macro_rules! tables {
    ($module:ident) => {
        Tables {
            inputs: $module::INPUTS,
            bounds: $module::BOUNDS,
            seeds: $module::SEEDS,
            value: $module::VALUE,
            grads: [
                $module::GRAD_0,
                $module::GRAD_1,
                $module::GRAD_2,
                $module::GRAD_3,
            ],
        }
    };
}

impl Tables {
    /// The `(min, max)` f32 attributes of every bound pair, in order.
    fn pairs(&self) -> Vec<(f32, f32)> {
        self.bounds
            .chunks(2)
            .map(|pair| {
                (
                    f64::from_bits(pair[0]) as f32,
                    f64::from_bits(pair[1]) as f32,
                )
            })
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
                "{label} pair {} input {:#x}: {got:#x} vs LibTorch {want:#x}",
                index / width,
                inputs[index % width]
            )
        })
        .collect()
}

fn grid_matches<T: Word>(tables: &Tables) -> Vec<String> {
    let mut found = Vec::new();
    let width = tables.inputs.len();
    let mut value = Vec::new();
    let mut grads: [Vec<u64>; 4] = Default::default();

    for (min, max) in tables.pairs() {
        let leaf = tensor::<T>(tables.inputs, &[width]);
        value.extend(words_of::<T>(&leaf.clamp(min, max).unwrap()));

        for (slot, &seed) in grads.iter_mut().zip(tables.seeds) {
            let leaf = tensor::<T>(tables.inputs, &[width])
                .requires_grad(true)
                .unwrap();
            let output = leaf.clamp(min, max).unwrap();
            slot.extend(gradient::<T>(&leaf, &output, seed));
        }
    }

    found.extend(differences::<T>(
        &format!("{} value", T::NAME),
        (&value, tables.value),
        tables.inputs,
    ));

    for (index, grad) in grads.iter().enumerate() {
        found.extend(differences::<T>(
            &format!("{} gradient seed {index}", T::NAME),
            (grad, tables.grads[index]),
            tables.inputs,
        ));
    }

    found
}

#[test]
fn values_and_seeded_gradients_match_libtorch() {
    let mut found = grid_matches::<f64>(&tables!(table_f64));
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
    for (min, max) in tables.pairs() {
        let label = format!("{} [{min:?}, {max:?}]", T::NAME);
        let functional = words_of::<T>(
            &tensor::<T>(tables.inputs, &[width])
                .clamp(min, max)
                .unwrap(),
        );

        let mut target = tensor::<T>(tables.inputs, &[width]);
        target.clamp_(min, max).unwrap();
        assert_eq!(words_of::<T>(&target), functional, "{label}");

        let mut leaf = tensor::<T>(tables.inputs, &[width])
            .requires_grad(true)
            .unwrap();
        assert_eq!(
            leaf.clamp_(min, max).expect_err("leaf").kind(),
            ErrorKind::Gradient,
            "{label}"
        );
        assert_eq!(words_of::<T>(&leaf), tables.inputs, "{label}");
        {
            let _guard = no_grad();
            leaf.clamp_(min, max).unwrap();
        }
        assert_eq!(words_of::<T>(&leaf), functional, "{label}");
    }
}

#[test]
fn in_place_forms_equal_the_functional_forms() {
    in_place_equals_functional::<f64>(&tables!(table_f64));
    in_place_equals_functional::<F16>(&tables!(table_f16));
    in_place_equals_functional::<Bf16>(&tables!(table_bf16));
}

/// Every prefix of the inputs (each vector width and tail) and a transposed view give the full
/// result's bits, and the empty shapes keep their shape.
fn layouts_follow_the_grid<T: Word>(tables: &Tables) {
    let width = tables.inputs.len();
    for (min, max) in tables.pairs().into_iter().take(8) {
        let label = format!("{} [{min:?}, {max:?}]", T::NAME);
        let full = words_of::<T>(
            &tensor::<T>(tables.inputs, &[width])
                .clamp(min, max)
                .unwrap(),
        );
        for length in 1..=width {
            let input = tensor::<T>(&tables.inputs[..length], &[length]);
            assert_eq!(
                words_of::<T>(&input.clamp(min, max).unwrap()),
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
            words_of::<T>(&view.clamp(min, max).unwrap()),
            wanted,
            "{label} transposed"
        );

        let empty = tensor::<T>(&[], &[0, 3]).requires_grad(true).unwrap();
        let output = empty.clamp(min, max).unwrap();
        assert_eq!(output.shape(), [0, 3], "{label}");
    }
}

#[test]
fn prefixes_views_and_empty_shapes_follow_the_grid() {
    layouts_follow_the_grid::<f64>(&tables!(table_f64));
    layouts_follow_the_grid::<F16>(&tables!(table_f16));
    layouts_follow_the_grid::<Bf16>(&tables!(table_bf16));
}

/// ATen converts the Scalar bound to the half dtype with an overflow check: a finite bound beyond
/// the format's largest value is an error (probe: F16 65504 accepted, 65520, 1e5 and 3.4e38
/// refused; BF16 3.3895e38 accepted, 3.4e38 refused), infinities and NaN are accepted, and F64
/// accepts every f32 bound. The refusal comes from the functional and the in-place form alike.
#[test]
fn half_bounds_beyond_the_format_range_are_refused() {
    let half = tensor::<F16>(&[0x3800, 0x4000], &[2]);
    for bound in [65504.0f32, 1e-8, f32::INFINITY, f32::NAN] {
        half.clamp(-bound, bound).unwrap();
    }

    for bound in [65520.0f32, 1e5, 3.4e38, f32::MAX] {
        for (min, max) in [(-bound, bound), (0.0, bound), (-bound, 0.0)] {
            let error = half.clamp(min, max).expect_err("f16 overflow");
            assert_eq!(error.kind(), ErrorKind::Dtype, "f16 [{min}, {max}]");

            let mut target = half.clone();
            assert_eq!(
                target.clamp_(min, max).expect_err("in place").kind(),
                ErrorKind::Dtype
            );
        }

        tensor::<Bf16>(&[0x3f00], &[1]).clamp(-1.0, 1.0).unwrap();
        tensor::<f64>(&[0x3fe0_0000_0000_0000], &[1])
            .clamp(-bound, bound)
            .unwrap();
    }

    let brain = tensor::<Bf16>(&[0x3f00, 0x4000], &[2]);
    brain.clamp(-3.3895e38, 3.3895e38).unwrap();
    brain.clamp(-65520.0, 1e30).unwrap();

    for bound in [3.4e38f32, f32::MAX] {
        assert_eq!(
            brain
                .clamp(-bound, bound)
                .expect_err("bf16 overflow")
                .kind(),
            ErrorKind::Dtype
        );
    }
}

/// A half tensor rounds each bound to its format: with `0.3f32` the F16 bound is the nearest half
/// (`0x34cd`, above `0.3f32`), so the input `0x34cd` equals the bound and its derivative is exactly
/// zero (strictly inside only), where the unrounded `0.3f32` (below it) would pass the seed. An
/// `f32` bound widens exactly for F64: the f64 input `0.1` is below `0.1f32` and becomes it (an
/// `f64` bound is kept as given; see `unary_clamp_wide_bound`).
#[test]
fn bounds_round_to_the_tensor_dtype() {
    let leaf = tensor::<F16>(&[0x34cd, 0x3800], &[2])
        .requires_grad(true)
        .unwrap();
    let output = leaf.clamp(0.3, 1.0).unwrap();
    let seed = tensor::<F16>(&[0x3c00, 0x3c00], &[2]);
    output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();
    assert_eq!(words_of::<F16>(&leaf.grad().unwrap()), [0, 0x3c00]);

    let wide = Tensor::from_slice(&[0.1f64]).unwrap();
    let clamped = wide.clamp(0.1f32, 1.0f32).unwrap().to_vec::<f64>().unwrap()[0];
    assert_eq!(clamped.to_bits(), f64::from(0.1f32).to_bits());

    let kept = Tensor::from_slice(&[1.0f64 + 2.0f64.powi(-40)]).unwrap();
    assert_eq!(
        kept.clamp(0.0, 2.0).unwrap().to_vec::<f64>().unwrap()[0].to_bits(),
        (1.0f64 + 2.0f64.powi(-40)).to_bits()
    );
}

/// Wide unsigned integers are a supported superset of the native clamp domain. Floating
/// Scalars promote them to F32; an in-place call refuses that dtype change.
#[test]
fn unsigned_wide_integers_promote_and_complex_stays_refused() {
    for dtype in [&U16_DTYPE, &U32_DTYPE, &U64_DTYPE] {
        let input = Tensor::from_slice(&[1u8, 2]).unwrap().cast(dtype).unwrap();
        let kept = input.clamp(0, 1).unwrap();
        assert_eq!(kept.dtype(), dtype);
        assert_eq!(
            kept.cast(&train_station::U8_DTYPE)
                .unwrap()
                .to_vec::<u8>()
                .unwrap(),
            [1, 1]
        );
        assert_eq!(
            input.clamp(0.0, 1.0).unwrap().to_vec::<f32>().unwrap(),
            [1.0, 1.0]
        );

        let mut target = input.clone();
        assert_eq!(
            target.clamp_(0.0, 1.0).unwrap_err().kind(),
            ErrorKind::Dtype
        );
        assert_eq!(target.dtype(), dtype);
        assert_eq!(
            target
                .cast(&train_station::U8_DTYPE)
                .unwrap()
                .to_vec::<u8>()
                .unwrap(),
            [1, 2]
        );
    }

    for dtype in [&C64_DTYPE, &C128_DTYPE] {
        let input = Tensor::from_slice(&[1.0f32, 2.0])
            .unwrap()
            .cast(dtype)
            .unwrap();
        let label = dtype.name();
        assert_eq!(
            input.clamp(0.0, 1.0).expect_err(label).kind(),
            ErrorKind::Dtype,
            "{label}"
        );
        let mut target = input.clone();
        assert_eq!(
            target.clamp_(0.0, 1.0).expect_err(label).kind(),
            ErrorKind::Dtype,
            "{label}"
        );
    }
}
