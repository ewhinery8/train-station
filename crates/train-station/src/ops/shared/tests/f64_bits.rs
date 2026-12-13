//! F64 elementwise, sum and cast checks that need no LibTorch: bit equality across every
//! ISA kernel, tile boundary, offset and team, and values that an F32 temporary would change.

#![allow(clippy::min_ident_chars)]

use crate::dtype::F64_DTYPE;
use crate::kernel::DispatchMode;
use crate::ops::shared::simd::Isa;
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

/// Run `body` with the named kernel and schedule forced.
fn forced<R>(kernel: &str, schedule: (&str, u32), body: impl FnOnce() -> R) -> R {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("install")
        .dispatch_mode(DispatchMode::force_schedule((kernel, "1.0.0"), schedule))
        .build()
        .expect("runtime");
    runtime.enter(body)
}

pub(in super::super) fn kernels(prefix: &str) -> Vec<String> {
    let mut names = vec![format!("{prefix}_cpu_scalar")];
    for (isa, suffix) in [(Isa::Sse, "sse"), (Isa::Avx2, "avx2")] {
        if isa.host_available() {
            names.push(format!("{prefix}_cpu_{suffix}"));
        }
    }

    names
}

/// Values 2^-40 apart from 1: distinct in F64, equal after rounding to F32.
pub(in super::super) fn collapsing(count: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..count)
        .map(|index| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let jitter = ((state >> 33) % 1024) as f64;

            match index % 7 {
                0 => 1.0 + jitter * 2f64.powi(-40),
                1 => -(1.0 + jitter * 2f64.powi(-41)),
                2 => 1e300 * (1.0 + jitter * 2f64.powi(-45)),
                3 => 1e-300 * (1.0 + jitter * 2f64.powi(-45)),
                4 => f64::from_bits(0x3E70_0000_0000_0000 | (state >> 20)),
                5 => 3.0e-40 * (1.0 + jitter * 2f64.powi(-30)),
                _ => jitter - 512.0 + 0.1,
            }
        })
        .collect()
}

pub(in super::super) fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

const SIZES: [usize; 14] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 511, 512, 513, 1025];

#[test]
fn elementwise_matches_ieee_across_isas_sizes_and_offsets() {
    type Pair = (
        &'static str,
        fn(&Tensor, &Tensor) -> Tensor,
        fn(f64, f64) -> f64,
    );

    let pairs: [Pair; 3] = [
        ("add", |a, b| a.add(b).expect("add"), |a, b| a + b),
        ("sub", |a, b| a.sub(b).expect("sub"), |a, b| a - b),
        ("mul", |a, b| a.mul(b).expect("mul"), |a, b| a * b),
    ];

    for (name, apply, expected) in pairs {
        for kernel in kernels(&format!("{name}_f64")) {
            forced(&kernel, ("serial-scalar-cleanup", 1), || {
                for &size in &SIZES {
                    for offset in [0usize, 1] {
                        let left_all = collapsing(size + offset, 11);
                        let right_all = collapsing(size + offset, 29);
                        let left = Tensor::from_slice(&left_all)
                            .expect("left")
                            .slice(0, crate::SliceRange::new(offset, size + offset))
                            .expect("left view");
                        let right = Tensor::from_slice(&right_all)
                            .expect("right")
                            .slice(0, crate::SliceRange::new(offset, size + offset))
                            .expect("right view");

                        let out = apply(&left, &right);
                        assert_eq!(out.dtype().identity(), F64_DTYPE.identity());

                        let want: Vec<f64> = left_all[offset..]
                            .iter()
                            .zip(&right_all[offset..])
                            .map(|(&a, &b)| expected(a, b))
                            .collect();

                        assert_eq!(
                            bits(&out.to_vec::<f64>().expect("values")),
                            bits(&want),
                            "{name} {kernel} n={size} offset={offset}"
                        );
                    }
                }
            });
        }
    }
}

#[test]
fn add_keeps_the_low_bits_a_float_temporary_loses() {
    let left = Tensor::from_slice(&[1.0f64, 1.0 + 2f64.powi(-40), 1e16]).expect("left");
    let right = Tensor::from_slice(&[2f64.powi(-41), 2f64.powi(-41), 1.0]).expect("right");

    let sum = left
        .add(&right)
        .expect("sum")
        .to_vec::<f64>()
        .expect("values");

    assert_eq!(sum[0], 1.0 + 2f64.powi(-41));
    assert_eq!(sum[1], 1.0 + 2f64.powi(-40) + 2f64.powi(-41));
    assert_eq!(sum[2], 1e16 + 1.0);
    assert!(
        sum[0] as f32 == 1.0f32,
        "the F32 view of this sum is exactly 1"
    );
}

#[test]
fn add_nan_rules_use_the_f64_default_nan_and_first_input() {
    let quiet_payload = f64::from_bits(0x7FF8_0000_0000_1234);
    let signaling = f64::from_bits(0xFFF0_0000_0000_0001);
    let left = Tensor::from_slice(&[quiet_payload, 1.0, f64::INFINITY, signaling]).expect("left");
    let right = Tensor::from_slice(&[f64::NAN, signaling, f64::NEG_INFINITY, quiet_payload])
        .expect("right");

    for kernel in kernels("add_f64") {
        forced(&kernel, ("serial-scalar-cleanup", 1), || {
            let sum = left
                .add(&right)
                .expect("sum")
                .to_vec::<f64>()
                .expect("values");

            assert_eq!(
                sum[0].to_bits(),
                0x7FF8_0000_0000_1234,
                "{kernel}: left NaN keeps payload"
            );
            assert_eq!(
                sum[1].to_bits(),
                0xFFF8_0000_0000_0001,
                "{kernel}: signaling right is quieted"
            );
            assert_eq!(
                sum[2].to_bits(),
                0xFFF8_0000_0000_0000,
                "{kernel}: inf - inf is the default NaN"
            );
            assert_eq!(
                sum[3].to_bits(),
                0xFFF8_0000_0000_0001,
                "{kernel}: signaling left wins and is quieted"
            );
        });
    }
}

/// Signed zeros, subnormals, infinities, quiet and signaling NaNs of both signs with distinct
/// payloads, the default NaN, and two ordinary values: 196 ordered pairs.
const MUL_SPECIAL: [u64; 14] = [
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x8000_0000_0000_0001,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_0001,
    0xfff8_0000_0000_0002,
    0x7ff0_0000_0000_0001,
    0xfff0_0000_0000_0002,
    0x7ff8_0000_0000_0000,
    0xfff8_0000_0000_0000,
    0x3ff8_0000_0000_0000,
    0xc008_0000_0000_0000,
];

/// The first NaN input in logical order, quieted; zero times infinity is the default NaN;
/// everything else is the one IEEE product.
fn mul_expected_bits(left: u64, right: u64) -> u64 {
    let nan = |bits: u64| bits << 1 > 0xffe0_0000_0000_0000;
    let infinite = |bits: u64| bits << 1 == 0xffe0_0000_0000_0000;
    let zero = |bits: u64| bits << 1 == 0;

    if nan(left) {
        left | 0x0008_0000_0000_0000
    } else if nan(right) {
        right | 0x0008_0000_0000_0000
    } else if (infinite(left) && zero(right)) || (zero(left) && infinite(right)) {
        0xfff8_0000_0000_0000
    } else {
        (f64::from_bits(left) * f64::from_bits(right)).to_bits()
    }
}

fn product_bits(left: &Tensor, right: &Tensor) -> Vec<u64> {
    bits(
        &left
            .mul(right)
            .expect("product")
            .to_vec::<f64>()
            .expect("values"),
    )
}

fn tensor_of(values: &[u64], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().map(|&value| f64::from_bits(value)), shape).expect("tensor")
}

/// A rank-one view of `values` that starts one element into its allocation.
fn offset_view(values: &[u64]) -> Tensor {
    let mut padded = vec![0x7ff8_dead_0000_0000];
    padded.extend_from_slice(values);

    tensor_of(&padded, &[values.len() + 1])
        .slice(0, crate::SliceRange::new(1, values.len() + 1))
        .expect("offset view")
}

#[test]
fn mul_nan_bits_follow_logical_order_for_every_f64_pair_isa_width_and_layout() {
    let pairs: Vec<(u64, u64)> = MUL_SPECIAL
        .iter()
        .flat_map(|&left| MUL_SPECIAL.iter().map(move |&right| (left, right)))
        .collect();

    assert_eq!(pairs.len(), 196);

    // AVX-512 is not in the shared `kernels` list; this rule is checked on it where present.
    let mut names = kernels("mul_f64");
    if Isa::Avx512.host_available() {
        names.push("mul_f64_cpu_avx512".to_string());
    }

    for kernel in names {
        let versioned = (kernel.as_str(), "1.0.0");

        let masked_tail = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .install(BuiltinCpuProvider)
            .expect("install")
            .dispatch_mode(DispatchMode::force(versioned.0, versioned.1))
            .build()
            .expect("runtime");

        let scalar_tail = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .install(BuiltinCpuProvider)
            .expect("install")
            .dispatch_mode(DispatchMode::force_schedule(
                versioned,
                ("serial-scalar-cleanup", 1),
            ))
            .build()
            .expect("runtime");

        for runtime in [&masked_tail, &scalar_tail] {
            runtime.enter(|| {
                for length in (0..=17).chain(31..=33).chain([196, 197, 211]) {
                    for start in 0..pairs.len() {
                        let window: Vec<_> = (0..length)
                            .map(|index| pairs[(index + start) % pairs.len()])
                            .collect();
                        let left: Vec<_> = window.iter().map(|pair| pair.0).collect();
                        let right: Vec<_> = window.iter().map(|pair| pair.1).collect();
                        let expected: Vec<_> = window
                            .iter()
                            .map(|&(left, right)| mul_expected_bits(left, right))
                            .collect();

                        assert_eq!(
                            product_bits(
                                &tensor_of(&left, &[length]),
                                &tensor_of(&right, &[length])
                            ),
                            expected,
                            "{kernel} length={length} start={start}"
                        );
                        assert_eq!(
                            product_bits(&offset_view(&left), &offset_view(&right)),
                            expected,
                            "{kernel} offset length={length} start={start}"
                        );
                    }
                }
            });
        }

        // The splat, row and strided classes have their own scalar-cleanup schedule names; run
        // them on the default configuration.
        masked_tail.enter(|| {
            // Scalar splat and row broadcast, with the broadcast operand first and second.
            for length in (1..=17).chain(31..=33) {
                let vector: Vec<_> = (0..length)
                    .map(|index| MUL_SPECIAL[(index * 5 + 3) % MUL_SPECIAL.len()])
                    .collect();

                for &scalar in &MUL_SPECIAL {
                    let splat = Tensor::scalar(f64::from_bits(scalar)).expect("scalar");
                    let vector_tensor = tensor_of(&vector, &[length]);

                    assert_eq!(
                        product_bits(&splat, &vector_tensor),
                        vector
                            .iter()
                            .map(|&bits| mul_expected_bits(scalar, bits))
                            .collect::<Vec<_>>(),
                        "{kernel} scalar-left length={length}"
                    );
                    assert_eq!(
                        product_bits(&vector_tensor, &splat),
                        vector
                            .iter()
                            .map(|&bits| mul_expected_bits(bits, scalar))
                            .collect::<Vec<_>>(),
                        "{kernel} scalar-right length={length}"
                    );
                }

                let rows = 3;
                let matrix: Vec<_> = (0..rows * length)
                    .map(|index| MUL_SPECIAL[(index * 7 + index / 5) % MUL_SPECIAL.len()])
                    .collect();
                let matrix_tensor = tensor_of(&matrix, &[rows, length]);
                let row_tensor = tensor_of(&vector, &[length]);

                assert_eq!(
                    product_bits(&matrix_tensor, &row_tensor),
                    (0..rows * length)
                        .map(|index| mul_expected_bits(matrix[index], vector[index % length]))
                        .collect::<Vec<_>>(),
                    "{kernel} matrix*row length={length}"
                );
                assert_eq!(
                    product_bits(&row_tensor, &matrix_tensor),
                    (0..rows * length)
                        .map(|index| mul_expected_bits(vector[index % length], matrix[index]))
                        .collect::<Vec<_>>(),
                    "{kernel} row*matrix length={length}"
                );
            }

            // A transposed (strided) operand against a packed one, in both orders.
            for rows in [1usize, 2, 3, 4, 5, 8, 9] {
                for columns in [1usize, 2, 3, 4, 5, 8, 9] {
                    let n = rows * columns;
                    let stored: Vec<_> = (0..n)
                        .map(|index| MUL_SPECIAL[(index * 3 + 2) % MUL_SPECIAL.len()])
                        .collect();
                    let packed: Vec<_> = (0..n)
                        .map(|index| MUL_SPECIAL[(index * 5 + index / 14) % MUL_SPECIAL.len()])
                        .collect();
                    let transposed = tensor_of(&stored, &[columns, rows])
                        .transpose(0, 1)
                        .expect("transpose");
                    let packed_tensor = tensor_of(&packed, &[rows, columns]);
                    let logical = |index: usize| stored[(index % columns) * rows + index / columns];

                    assert_eq!(
                        product_bits(&transposed, &packed_tensor),
                        (0..n)
                            .map(|index| mul_expected_bits(logical(index), packed[index]))
                            .collect::<Vec<_>>(),
                        "{kernel} transposed*packed {rows}x{columns}"
                    );
                    assert_eq!(
                        product_bits(&packed_tensor, &transposed),
                        (0..n)
                            .map(|index| mul_expected_bits(packed[index], logical(index)))
                            .collect::<Vec<_>>(),
                        "{kernel} packed*transposed {rows}x{columns}"
                    );
                }
            }
        });
    }
}

#[test]
fn div_by_zero_is_the_ieee_quotient_at_its_logical_position() {
    // A zero divisor of either sign is no failure: `1 / 0` is `+inf`, `1 / -0` is `-inf`;
    // every other element is the plain quotient.
    let left = Tensor::from_slice(&vec![1.0f64; 600]).expect("left");
    let mut divisor = vec![2.0f64; 600];
    divisor[530] = 0.0;
    divisor[40] = -0.0;
    let right = Tensor::from_slice(&divisor).expect("right");
    let mut expected = vec![0.5f64; 600];
    expected[530] = f64::INFINITY;
    expected[40] = f64::NEG_INFINITY;

    for kernel in kernels("div_f64") {
        forced(&kernel, ("serial-scalar-cleanup", 1), || {
            let out = left
                .div(&right)
                .expect("div")
                .to_vec::<f64>()
                .expect("values");

            assert_eq!(bits(&out), bits(&expected), "{kernel}");
        });
    }
}

#[test]
fn square_matches_a_product_and_sum_is_the_canonical_tree() {
    let values = collapsing(1500, 5);

    for kernel in kernels("square_f64") {
        forced(&kernel, ("serial-scalar-cleanup", 1), || {
            let tensor = Tensor::from_slice(&values).expect("values");
            let squared = tensor
                .square()
                .expect("square")
                .to_vec::<f64>()
                .expect("values");

            let want: Vec<f64> = values.iter().map(|value| value * value).collect();
            assert_eq!(bits(&squared), bits(&want), "{kernel}");
        });
    }

    // Exact tree by hand: lane j owns i = j mod 32 of each 512-block, folded pairwise.
    let tensor = Tensor::from_slice(&values).expect("values");
    let total = tensor.sum().expect("sum").to_vec::<f64>().expect("total")[0];

    assert_eq!(total.to_bits(), canonical_sum(&values).to_bits());
}

/// Straight-line F64 canonical sum: `W = 32`, `B = 512`, blocks combined as the aligned tree `T`.
pub(in super::super) fn canonical_sum(values: &[f64]) -> f64 {
    fn tree(sums: &[f64]) -> f64 {
        match sums.len() {
            0 => 0.0,
            1 => sums[0],
            count => {
                let mid = 1usize << (count - 1).ilog2();
                tree(&sums[..mid]) + tree(&sums[mid..])
            }
        }
    }

    let sums: Vec<f64> = values
        .chunks(512)
        .map(|block| {
            let mut lanes = [0.0f64; 32];
            for (index, value) in block.iter().enumerate() {
                lanes[index % 32] += value;
            }

            let mut width = 16;
            while width >= 1 {
                for lane in 0..width {
                    lanes[lane] += lanes[lane + width];
                }
                width /= 2;
            }

            lanes[0]
        })
        .collect();

    tree(&sums)
}
