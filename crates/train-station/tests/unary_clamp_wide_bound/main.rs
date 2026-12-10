//! R03.03c12e: `clamp`, `clamp_min` and `clamp_max` take f64 Scalar bounds (ATen's `Scalar`) on F64,
//! F32, F16 and BF16 against LibTorch 2.14. The tables are the bit words of the native probe
//! `r03-03c12e-wide-probe.cpp` (ATen's own CPU kernels; oneDNN disabled): eight double bounds an
//! f32 cannot hold (0.1, 1/3, -0.1, 1 + 2^-52, 1e300, the first double above the f32 maximum,
//! 1e-20 and a half double-rounding case), every ordered pair as `clamp` and each alone as
//! `clamp_min` and `clamp_max`, over 26 inputs (the bounds and their neighbours, NaN, infinities,
//! signed zeros). F64 compares the bound as given; the narrower formats convert it first, and a
//! finite bound beyond the format's range is refused on either side. Everything is selection, so
//! every output word agrees exactly except a NaN, which agrees as a class.
#![allow(clippy::min_ident_chars)]
#[rustfmt::skip]
mod table_bf16;
#[rustfmt::skip]
mod table_f16;
#[rustfmt::skip]
mod table_f32;
#[rustfmt::skip]
mod table_f64;

use train_station::{BackwardOptions, Bf16, ErrorKind, F16, Tensor};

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

struct Tables {
    bounds: &'static [u64],
    inputs: &'static [u64],
    status: &'static [u8],
    value: &'static [u64],
    pass: &'static [u64],
}

macro_rules! tables {
    ($module:ident) => {
        Tables {
            bounds: $module::BOUNDS,
            inputs: $module::INPUTS,
            status: $module::STATUS,
            value: $module::VALUE,
            pass: $module::PASS,
        }
    };
}

/// One probe case: both bounds over every ordered pair, then each bound as `clamp_min`, then as
/// `clamp_max`, the probe's order.
#[derive(Clone, Copy)]
enum Case {
    Both(f64, f64),
    Min(f64),
    Max(f64),
}

impl Case {
    fn all(bounds: &[u64]) -> Vec<Self> {
        let bounds: Vec<f64> = bounds.iter().map(|&word| f64::from_bits(word)).collect();
        let mut cases = Vec::new();

        for &low in &bounds {
            for &high in &bounds {
                cases.push(Self::Both(low, high));
            }
        }

        cases.extend(bounds.iter().map(|&bound| Self::Min(bound)));
        cases.extend(bounds.iter().map(|&bound| Self::Max(bound)));

        cases
    }

    fn apply(self, tensor: &Tensor) -> Result<Tensor, train_station::TensorError> {
        match self {
            Self::Both(low, high) => tensor.clamp(low, high),
            Self::Min(bound) => tensor.clamp_min(bound),
            Self::Max(bound) => tensor.clamp_max(bound),
        }
    }

    fn apply_in_place(self, tensor: &mut Tensor) -> Result<(), train_station::TensorError> {
        match self {
            Self::Both(low, high) => tensor.clamp_(low, high),
            Self::Min(bound) => tensor.clamp_min_(bound),
            Self::Max(bound) => tensor.clamp_max_(bound),
        }
    }
}

fn tensor<T: Word>(words: &[u64]) -> Tensor {
    let values: Vec<T> = words.iter().map(|&word| T::from_word(word)).collect();
    Tensor::from_slice(&values).unwrap()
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

/// The mask of inputs whose gradient is the seed (1.5) rather than zero.
fn passing<T: Word>(leaf: &Tensor, output: &Tensor, seed: u64) -> u64 {
    let seed = tensor::<T>(&vec![seed; output.numel()]);
    output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .unwrap();

    words_of::<T>(&leaf.grad().expect("gradient"))
        .iter()
        .enumerate()
        .filter(|&(_, &word)| word != T::from_word(0).to_word() && !T::is_nan_word(word))
        .fold(0, |mask, (index, _)| mask | 1 << index)
}

fn matches_libtorch<T: Word>(tables: &Tables) -> Vec<String> {
    let mut found = Vec::new();
    let width = tables.inputs.len();

    for (index, case) in Case::all(tables.bounds).into_iter().enumerate() {
        let label = format!("{} case {index}", T::NAME);
        let leaf = tensor::<T>(tables.inputs).requires_grad(true).unwrap();
        let output = case.apply(&leaf);

        if tables.status[index] == 1 {
            match output {
                Err(error) if error.kind() == ErrorKind::Dtype => {}
                Err(error) => found.push(format!("{label}: LibTorch refuses, got {error:?}")),
                Ok(_) => found.push(format!("{label}: LibTorch refuses, got a value")),
            }
            continue;
        }

        let output = output.unwrap();
        let wanted = &tables.value[index * width..][..width];

        for (slot, (&got, &want)) in words_of::<T>(&output).iter().zip(wanted).enumerate() {
            if got != want && !(T::is_nan_word(got) && T::is_nan_word(want)) {
                found.push(format!(
                    "{label} input {:#x}: {got:#x} vs LibTorch {want:#x}",
                    tables.inputs[slot]
                ));
            }
        }

        let mask = passing::<T>(&leaf, &output, seed_word::<T>());

        if mask != tables.pass[index] {
            found.push(format!(
                "{label} gradient mask {mask:#x} vs LibTorch {:#x}",
                tables.pass[index]
            ));
        }
    }

    found
}

/// The word of 1.5 in the element type.
fn seed_word<T: Word>() -> u64 {
    match T::NAME {
        "f64" => 1.5f64.to_bits(),
        "f32" => u64::from(1.5f32.to_bits()),
        "f16" => u64::from(F16::from_f32(1.5).to_bits()),
        _ => u64::from(Bf16::from_f32(1.5).to_bits()),
    }
}

#[test]
fn values_gradients_and_refusals_match_libtorch() {
    let mut found = matches_libtorch::<f64>(&tables!(table_f64));
    found.extend(matches_libtorch::<f32>(&tables!(table_f32)));
    found.extend(matches_libtorch::<F16>(&tables!(table_f16)));
    found.extend(matches_libtorch::<Bf16>(&tables!(table_bf16)));

    assert!(
        found.is_empty(),
        "{} differences:\n{}",
        found.len(),
        found.join("\n")
    );
}

/// In place equals the functional bits; a refused bound leaves the tensor unchanged.
fn in_place_equals_functional<T: Word>(tables: &Tables) {
    for (index, case) in Case::all(tables.bounds).into_iter().enumerate() {
        let label = format!("{} case {index}", T::NAME);
        let mut target = tensor::<T>(tables.inputs);
        let before = words_of::<T>(&target);

        match (case.apply(&target), case.apply_in_place(&mut target)) {
            (Ok(functional), Ok(())) => {
                assert_eq!(
                    words_of::<T>(&target),
                    words_of::<T>(&functional),
                    "{label}"
                );
            }
            (Err(first), Err(second)) => {
                assert_eq!(first.kind(), second.kind(), "{label}");
                assert_eq!(words_of::<T>(&target), before, "{label} unchanged");
            }
            _ => panic!("{label}: functional and in-place forms disagree on refusal"),
        }
    }
}

#[test]
fn in_place_equals_functional_on_every_format() {
    in_place_equals_functional::<f64>(&tables!(table_f64));
    in_place_equals_functional::<f32>(&tables!(table_f32));
    in_place_equals_functional::<F16>(&tables!(table_f16));
    in_place_equals_functional::<Bf16>(&tables!(table_bf16));
}

/// An `f32` argument widens exactly, so it keeps the old behaviour on F64; the `f64` literal is the
/// double itself, which an F64 tensor compares as given.
#[test]
fn f32_arguments_widen_and_f64_arguments_are_kept() {
    let input = Tensor::from_slice(&[0.1f64, 0.05]).unwrap();
    let widened = input.clamp_min(0.1f32).unwrap().to_vec::<f64>().unwrap();
    assert_eq!(widened, [f64::from(0.1f32), f64::from(0.1f32)]);
    let kept = input.clamp_min(0.1f64).unwrap().to_vec::<f64>().unwrap();
    assert_eq!(kept, [0.1, 0.1]);
    let untyped = input.clamp_max(0.07).unwrap().to_vec::<f64>().unwrap();
    assert_eq!(untyped, [0.07, 0.05]);

    // F32 converts the double to f32 first, as ATen does.
    let single = Tensor::from_slice(&[0.1f32]).unwrap();
    let rounded = single.clamp_min(0.1f64).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(rounded, [0.1f32]);
}

/// An integer Scalar keeps an integer dtype, any f64 bound (whole-valued or not) promotes to F32,
/// and a finite f64 bound beyond the F32 range is refused after the promotion.
#[test]
fn integer_tensors_read_the_f64_bound() {
    let input = Tensor::from_slice(&[-3i32, 0, 7]).unwrap();
    let kept = input.clamp(-1, 5).unwrap();
    assert_eq!(kept.to_vec::<i32>().unwrap(), [-1, 0, 5]);
    let whole = input.clamp(-1.0f64, 5.0f64).unwrap();
    assert_eq!(whole.to_vec::<f32>().unwrap(), [-1.0, 0.0, 5.0]);
    let promoted = input.clamp_min(0.5f64).unwrap();
    assert_eq!(promoted.to_vec::<f32>().unwrap(), [0.5, 0.5, 7.0]);
    assert!(matches!(
        input.clamp_max(1e300f64),
        Err(error) if error.kind() == ErrorKind::Dtype
    ));
}
