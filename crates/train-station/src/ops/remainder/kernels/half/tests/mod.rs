//! The half floor-remainder body: single rounding of the widened F32 remainder, bitwise agreement
//! of every forced ISA entry and worker budget with the scalar body over packed, strided, offset,
//! broadcast, high-rank and empty layouts, and the composed seeded derivative in the half.

use super::element;
use crate::dtype::{Bf16, F16, Half};
use crate::kernel::DispatchMode;
use crate::ops::{div_floor::element::FloorElement, shared::simd::Isa};
use crate::runtime::CpuExecutionOptions;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

/// The two half dtypes under one set of operations on their bit patterns.
trait Storage: Half + Copy + PartialEq + std::fmt::Debug + crate::dtype::Element {
    fn from_value(value: f32) -> Self;
    fn bits(self) -> u16;
}

macro_rules! storage {
    ($half:ty) => {
        impl Storage for $half {
            fn from_value(value: f32) -> Self {
                <$half>::from_f32(value)
            }

            fn bits(self) -> u16 {
                self.to_bits()
            }
        }
    };
}
storage!(F16);
storage!(Bf16);

fn kernels() -> Vec<&'static str> {
    let mut result = vec!["remainder_cpu_scalar"];

    for (isa, name) in [
        (Isa::Sse, "remainder_cpu_sse"),
        (Isa::Avx2, "remainder_cpu_avx2"),
        (Isa::Avx512, "remainder_cpu_avx512"),
    ] {
        if isa.host_available() {
            result.push(name);
        }
    }

    result
}

fn runtime(kernel: &str, workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// Dividends and divisors of both signs, subnormals, the range limits, ties and specials.
fn values<H: Storage>() -> Vec<H> {
    let mut result: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        0.7,
        3.0,
        -3.0,
        5.5,
        7.0,
        -7.0,
        11.0,
        0.1,
        259.0,
        -257.0,
        513.0,
        1744.0,
        -3001.0,
        8872.0,
        65504.0,
        -65504.0,
        6.0e-8,
        -6.0e-8,
        1.0e-30,
        3.0e38,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];

    let mut state = 0x2545_f491u32;
    for _ in 0..40 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let value = f32::from_bits(state);
        if value.is_finite() {
            result.push(value);
        }
    }

    result.into_iter().map(H::from_value).collect()
}

fn tensor<H: Storage>(values: &[H], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn bits<H: Storage>(tensor: &Tensor) -> Vec<u16> {
    tensor
        .to_vec::<H>()
        .unwrap()
        .into_iter()
        .map(Storage::bits)
        .collect()
}

/// The scalar body applied through the broadcast of the two logical operands.
fn reference<H: Storage>(dividends: &[H], divisors: &[H]) -> Vec<u16> {
    dividends
        .iter()
        .zip(divisors)
        .map(|(&dividend, &divisor)| element(dividend, divisor).bits())
        .collect()
}

fn check_layouts<H: Storage>() {
    let pool = values::<H>();
    let count = pool.len();
    let dividends: Vec<H> = (0..count * 5).map(|index| pool[index % count]).collect();
    let divisors: Vec<H> = (0..count * 5)
        .map(|index| pool[(index * 7 + index / count) % count])
        .collect();
    let [columns, rows] = [count, 5];
    let single = divisors[3];
    let splat = vec![single; dividends.len()];
    let row_divisors: Vec<H> = (0..dividends.len())
        .map(|i| divisors[i % columns])
        .collect();

    for kernel in kernels() {
        for workers in [1, 4] {
            runtime(kernel, workers).enter(|| {
                let left = tensor(&dividends, &[rows, columns]);
                let packed = left
                    .remainder(&tensor(&divisors, &[rows, columns]))
                    .unwrap();

                assert_eq!(
                    bits::<H>(&packed),
                    reference(&dividends, &divisors),
                    "{kernel} {workers} packed"
                );

                // No single-element class: a rank-zero or expanded divisor is the same body.
                let scalar = tensor(&[single], &[]);
                let expanded = scalar.expand(&[rows, columns]).unwrap();
                for (name, divisor) in [("rank zero", &scalar), ("expanded", &expanded)] {
                    assert_eq!(
                        bits::<H>(&left.remainder(divisor).unwrap()),
                        reference(&dividends, &splat),
                        "{kernel} {workers} {name}"
                    );
                }

                let row = tensor(&divisors[..columns], &[1, columns]);
                assert_eq!(
                    bits::<H>(&left.remainder(&row).unwrap()),
                    reference(&dividends, &row_divisors),
                    "{kernel} {workers} row"
                );

                let wide = tensor(&dividends, &[columns, rows]);
                let transposed = wide.transpose(0, 1).unwrap();
                let strided_dividends: Vec<H> = (0..rows)
                    .flat_map(|row| (0..columns).map(move |column| (row, column)))
                    .map(|(row, column)| dividends[column * rows + row])
                    .collect();
                let strided = transposed
                    .remainder(&tensor(&divisors, &[rows, columns]))
                    .unwrap();
                assert_eq!(
                    bits::<H>(&strided),
                    reference(&strided_dividends, &divisors),
                    "{kernel} {workers} transposed"
                );

                // An offset view (a narrowed leading slice) and a high-rank broadcast.
                let tail = tensor(&dividends, &[dividends.len()])
                    .narrow(0, 3, dividends.len() - 3)
                    .unwrap();
                let tail_divisors = tensor(&divisors[3..], &[divisors.len() - 3]);
                assert_eq!(
                    bits::<H>(&tail.remainder(&tail_divisors).unwrap()),
                    reference(&dividends[3..], &divisors[3..]),
                    "{kernel} {workers} offset"
                );

                let cube = tensor(&dividends[..24], &[2, 1, 3, 1, 4]);
                let line = tensor(&divisors[..4], &[4]);
                let high = cube.remainder(&line).unwrap();
                assert_eq!(high.shape(), [2, 1, 3, 1, 4]);
                let line_divisors: Vec<H> = (0..24).map(|i| divisors[i % 4]).collect();

                assert_eq!(
                    bits::<H>(&high),
                    reference(&dividends[..24], &line_divisors),
                    "{kernel} {workers} high rank"
                );

                let empty = tensor::<H>(&[], &[0, 3]);
                let none = empty.remainder(&tensor(&divisors[..3], &[3])).unwrap();
                assert_eq!(none.shape(), [0, 3]);
                assert!(bits::<H>(&none).is_empty());
            });
        }
    }
}

#[test]
fn every_isa_entry_and_worker_budget_matches_the_scalar_body_over_every_layout() {
    check_layouts::<F16>();
    check_layouts::<Bf16>();
}

/// The body is the F32 floor remainder of the widened operands narrowed once.
fn single_rounding<H: Storage>() {
    let pool = values::<H>();

    for &dividend in &pool {
        for &divisor in &pool {
            let expected =
                H::from_value(f32::floor_remainder(dividend.widen(), divisor.widen())).bits();
            let actual = element(dividend, divisor);
            let nan = actual.widen().is_nan() && f32::from_bits(u32::from(expected) << 16).is_nan();
            // The Bf16 bit pattern shifts into an F32 for the NaN test; F16 NaNs compare by bits.
            assert!(
                actual.bits() == expected || actual.widen().is_nan() || nan,
                "{:?} % {:?}",
                dividend.widen(),
                divisor.widen()
            );
        }
    }
}

#[test]
fn the_body_is_the_widened_f32_floor_remainder_narrowed_once() {
    single_rounding::<F16>();
    single_rounding::<Bf16>();
}

#[test]
fn floor_remainder_follows_the_divisor_sign_and_the_special_cases() {
    let cases: [(f32, f32, f32); 12] = [
        (7.0, 3.0, 1.0),
        (-7.0, 3.0, 2.0),
        (7.0, -3.0, -2.0),
        (-7.0, -3.0, -1.0),
        (6.0, 3.0, 0.0),
        (-6.0, 3.0, -0.0),
        (-0.0, 3.0, -0.0),
        (1.0, 0.0, f32::NAN),
        (f32::INFINITY, 3.0, f32::NAN),
        (3.0, f32::NEG_INFINITY, f32::NEG_INFINITY),
        (-3.0, f32::INFINITY, f32::INFINITY),
        (3.0, f32::INFINITY, 3.0),
    ];

    for (dividend, divisor, expected) in cases {
        let actual = element(F16::from_f32(dividend), F16::from_f32(divisor)).to_f32();
        assert!(
            actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
            "{dividend} % {divisor}: {actual}"
        );
    }

    // A tiny negative modulus rounds onto the divisor in the half.
    let tiny = element(Bf16::from_f32(-1.0e-30), Bf16::from_f32(1.0)).to_f32();
    assert_eq!(tiny, 1.0);
}

#[test]
fn the_seeded_derivative_composes_in_the_half_with_each_gradient_in_its_inputs_dtype() {
    let dividend = tensor(&[F16::from_f32(7.5), F16::from_f32(-2.0)], &[2])
        .requires_grad(true)
        .unwrap();
    // A rank-zero divisor sums its gradient over the broadcast axis in the half.
    let divisor = tensor(&[F16::from_f32(2.0)], &[])
        .requires_grad(true)
        .unwrap();

    let remainder = dividend.remainder(&divisor).unwrap();
    assert_eq!(remainder.dtype().name(), "f16");
    assert_eq!(
        bits::<F16>(&remainder),
        [F16::from_f32(1.5).bits(), F16::from_f32(-0.0).bits()]
    );

    let seed = tensor(&[F16::from_f32(1.5), F16::from_f32(-4.0)], &[2]);
    remainder
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..Default::default()
        })
        .unwrap();

    let dividend_gradient = dividend.grad().unwrap();
    assert_eq!(dividend_gradient.dtype().name(), "f16");
    assert_eq!(
        bits::<F16>(&dividend_gradient),
        [F16::from_f32(1.5).bits(), F16::from_f32(-4.0).bits()]
    );

    // -(1.5 * floor(7.5 / 2) + -4 * floor(-2 / 2)) = -(4.5 + 4) = -8.5.
    let divisor_gradient = divisor.grad().unwrap();
    assert_eq!(divisor_gradient.dtype().name(), "f16");
    assert!(divisor_gradient.shape().is_empty());
    assert_eq!(bits::<F16>(&divisor_gradient), [F16::from_f32(-8.5).bits()]);
}

#[test]
fn a_rank_zero_half_pair_keeps_its_half_gradient_dtype() {
    let dividend = Tensor::scalar(Bf16::from_f32(7.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let divisor = Tensor::scalar(Bf16::from_f32(-3.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let remainder = dividend.remainder(&divisor).unwrap();
    assert_eq!(remainder.to_vec::<Bf16>().unwrap()[0].to_f32(), -2.0);

    remainder
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(Bf16::from_f32(2.0)).unwrap()),
            ..Default::default()
        })
        .unwrap();

    for input in [&dividend, &divisor] {
        assert_eq!(input.grad().unwrap().dtype().name(), "bf16");
    }

    // -(2 * floor(7 / -3)) = 6.
    assert_eq!(
        divisor.grad().unwrap().to_vec::<Bf16>().unwrap()[0].to_f32(),
        6.0
    );
}
