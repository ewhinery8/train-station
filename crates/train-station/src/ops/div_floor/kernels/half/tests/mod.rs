//! The half floor-quotient bodies: class selection by the divisor layout, bitwise agreement of
//! every forced ISA entry and worker budget with the scalar bodies over packed, strided and
//! broadcast layouts, and the present-zero adjoints in the half dtype.

use super::{general, single_element};
use crate::dtype::{Bf16, F16, Half};
use crate::kernel::DispatchMode;
use crate::ops::shared::simd::Isa;
use crate::runtime::CpuExecutionOptions;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

/// The two half dtypes under one set of operations on their bit patterns.
trait Storage: Half + Copy + PartialEq + std::fmt::Debug {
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
    let mut result = vec!["div_floor_cpu_scalar"];
    for (isa, name) in [
        (Isa::Sse, "div_floor_cpu_sse"),
        (Isa::Avx2, "div_floor_cpu_avx2"),
        (Isa::Avx512, "div_floor_cpu_avx512"),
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

fn tensor<H: Storage + crate::dtype::Element>(values: &[H], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn bits<H: Storage + crate::dtype::Element>(tensor: &Tensor) -> Vec<u16> {
    tensor
        .to_vec::<H>()
        .unwrap()
        .into_iter()
        .map(Storage::bits)
        .collect()
}

/// The scalar body of `class`, applied through the broadcast of the two logical operands.
fn reference<H: Storage>(class: fn(H, H) -> H, dividends: &[H], divisors: &[H]) -> Vec<u16> {
    dividends
        .iter()
        .zip(divisors)
        .map(|(&dividend, &divisor)| class(dividend, divisor).bits())
        .collect()
}

fn check_layouts<H: Storage + crate::dtype::Element>() {
    let pool = values::<H>();
    // Pairs: every dividend against a rotation of the divisors, so signs and magnitudes mix.
    let count = pool.len();
    let dividends: Vec<H> = (0..count * 5).map(|index| pool[index % count]).collect();
    let divisors: Vec<H> = (0..count * 5)
        .map(|index| pool[(index * 7 + index / count) % count])
        .collect();
    let [columns, rows] = [count, 5];
    let single = divisors[3];
    let splat = vec![single; dividends.len()];
    let row_of = |index: usize| divisors[index % columns];
    let row_divisors: Vec<H> = (0..dividends.len()).map(row_of).collect();

    for kernel in kernels() {
        for workers in [1, 4] {
            runtime(kernel, workers).enter(|| {
                let left = tensor(&dividends, &[rows, columns]);
                let general_pair = left
                    .div_floor(&tensor(&divisors, &[rows, columns]))
                    .unwrap();
                assert_eq!(
                    bits::<H>(&general_pair),
                    reference(general::<H>, &dividends, &divisors),
                    "{kernel} {workers} packed"
                );

                // A rank-zero divisor and an expanded one (stride zero) take the single class.
                let scalar = tensor(&[single], &[]);
                let expanded = scalar.expand(&[rows, columns]).unwrap();
                for (name, divisor) in [("rank zero", &scalar), ("expanded", &expanded)] {
                    assert_eq!(
                        bits::<H>(&left.div_floor(divisor).unwrap()),
                        reference(single_element::<H>, &dividends, &splat),
                        "{kernel} {workers} {name}"
                    );
                }

                // A row divisor broadcast over the rows is a general divisor.
                let row = tensor(&divisors[..columns], &[1, columns]);
                assert_eq!(
                    bits::<H>(&left.div_floor(&row).unwrap()),
                    reference(general::<H>, &dividends, &row_divisors),
                    "{kernel} {workers} row"
                );

                // A transposed dividend over a packed divisor takes the strided walker.
                let wide = tensor(&dividends, &[columns, rows]);
                let transposed = wide.transpose(0, 1).unwrap();
                let strided_dividends: Vec<H> = (0..rows)
                    .flat_map(|row| (0..columns).map(move |column| (row, column)))
                    .map(|(row, column)| dividends[column * rows + row])
                    .collect();
                let strided = transposed
                    .div_floor(&tensor(&divisors, &[rows, columns]))
                    .unwrap();
                assert_eq!(
                    bits::<H>(&strided),
                    reference(general::<H>, &strided_dividends, &divisors),
                    "{kernel} {workers} transposed"
                );
            });
        }
    }
}

#[test]
fn every_isa_entry_and_worker_budget_matches_the_scalar_bodies_for_each_divisor_class() {
    check_layouts::<F16>();
    check_layouts::<Bf16>();
}

#[test]
fn the_two_classes_differ_where_half_rounding_crosses_an_integer() {
    for half in [0, 1] {
        let (differing, total) = if half == 0 {
            differences::<F16>()
        } else {
            differences::<Bf16>()
        };

        assert!(
            differing > 0 && differing < total,
            "{half}: {differing}/{total}"
        );
    }
}

fn differences<H: Storage>() -> (usize, usize) {
    let pool = values::<H>();
    let mut differing = 0;
    let mut total = 0;

    for &dividend in &pool {
        for &divisor in &pool {
            let (first, second) = (
                single_element(dividend, divisor),
                general(dividend, divisor),
            );
            let nan = first.widen().is_nan() && second.widen().is_nan();
            differing += usize::from(first.bits() != second.bits() && !nan);
            total += 1;
        }
    }

    (differing, total)
}

#[test]
fn zero_divisors_infinities_and_signed_zero_follow_the_floor_rule() {
    let cases: [(f32, f32, f32); 7] = [
        (1.0, 0.0, f32::INFINITY),
        (-1.0, 0.0, f32::NEG_INFINITY),
        (1.0, -0.0, f32::NEG_INFINITY),
        (0.0, 0.0, f32::NAN),
        (-0.0, 3.0, -0.0),
        (1.0, 3.0, 0.0),
        (-1.0, 3.0, -1.0),
    ];

    for (dividend, divisor, expected) in cases {
        for class in [single_element::<F16>, general::<F16>] {
            let actual = class(F16::from_f32(dividend), F16::from_f32(divisor)).to_f32();
            assert!(
                actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
                "{dividend} / {divisor}: {actual}"
            );
        }
    }
}

#[test]
fn requested_gradients_are_half_zeros_of_each_inputs_shape_and_a_mixed_half_pair_promotes() {
    let dividend = tensor(&[F16::from_f32(7.5), F16::from_f32(-2.0)], &[2])
        .requires_grad(true)
        .unwrap();
    let divisor = tensor(&[Bf16::from_f32(2.0)], &[1]);
    assert_eq!(dividend.div_floor(&divisor).unwrap().dtype().name(), "f32");

    let divisor = tensor(&[F16::from_f32(2.0)], &[1])
        .requires_grad(true)
        .unwrap();
    let quotient = dividend.div_floor(&divisor).unwrap();
    assert_eq!(quotient.dtype().name(), "f16");
    assert_eq!(
        bits::<F16>(&quotient),
        [F16::from_f32(3.0).bits(), F16::from_f32(-1.0).bits()]
    );

    let seed = tensor(&[F16::from_f32(f32::NAN), F16::from_f32(-4.0)], &[2]);
    quotient
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..Default::default()
        })
        .unwrap();

    for (input, shape) in [(&dividend, [2]), (&divisor, [1])] {
        let gradient = input.grad().unwrap();
        assert_eq!(gradient.dtype().name(), "f16");
        assert_eq!(gradient.shape(), shape);
        assert!(bits::<F16>(&gradient).iter().all(|&word| word == 0));
    }
}
