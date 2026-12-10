//! `logaddexp` contract tests. Expectations are Decimal-generated rows (160-digit forward,
//! 60-digit logistic weights), never the kernel's own `larger + ln(1 + exp(-gap))` form.

use crate::ops::logaddexp::tests::fixtures::ROWS;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::logaddexp::{logaddexp_lanes, near_root_f32};
use crate::{
    BackwardOptions, BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, CpuThreading, Runtime,
    Tensor,
};

/// Forward ULP limit of the step contract.
const FORWARD_MAX_ULP: u32 = 1;
/// Seeded elementwise VJP ULP limit of the step contract.
const GRADIENT_MAX_ULP: u32 = 2;

fn ulp_distance(left: f32, right: f32) -> u32 {
    if left == 0.0 && right == 0.0 {
        return 0;
    }
    let map = |value: f32| {
        let bits = value.to_bits() as i32;
        if bits < 0 { i32::MIN - bits } else { bits }
    };
    map(left).abs_diff(map(right))
}

/// One caller-only runtime per ISA this host executes: scalar, SSE2, AVX2+FMA, AVX-512.
fn isas() -> Vec<(&'static str, Runtime)> {
    let host = CpuFeatures::detect();
    let build = |features: CpuFeatures| {
        Runtime::builder()
            .cpu_features(features)
            .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap()
    };
    let mut out = vec![("scalar", build(CpuFeatures::none()))];
    if host.sse2() {
        out.push(("sse2", build(CpuFeatures::none().with_sse2(true))));
    }
    if host.avx2() && host.fma() {
        let avx2 = CpuFeatures::none()
            .with_sse2(true)
            .with_avx2(true)
            .with_fma(true);
        out.push(("avx2", build(avx2)));
        if host.avx512f() {
            out.push(("avx512", build(avx2.with_avx512f(true))));
        }
    }
    out
}

fn columns() -> (Vec<f32>, Vec<f32>) {
    let left = ROWS.iter().map(|row| f32::from_bits(row[0])).collect();
    let right = ROWS.iter().map(|row| f32::from_bits(row[1])).collect();
    (left, right)
}

fn forward(runtime: &Runtime, left: &[f32], right: &[f32]) -> Vec<f32> {
    runtime.enter(|| {
        Tensor::from_slice(left)
            .unwrap()
            .logaddexp(&Tensor::from_slice(right).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    })
}

fn gradients(runtime: &Runtime, operands: (&[f32], &[f32]), seed: &[f32]) -> [Vec<f32>; 2] {
    let (left, right) = operands;
    runtime.enter(|| {
        let first = Tensor::from_slice(left)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let second = Tensor::from_slice(right)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        first
            .logaddexp(&second)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(seed).unwrap()),
                retain: false,
            })
            .unwrap();
        [
            first.grad().unwrap().to_vec::<f32>().unwrap(),
            second.grad().unwrap().to_vec::<f32>().unwrap(),
        ]
    })
}

#[test]
fn forward_matches_decimal_rows_within_one_ulp_on_every_isa() {
    let (left, right) = columns();
    for (name, runtime) in isas() {
        let got = forward(&runtime, &left, &right);
        for (row, value) in ROWS.iter().zip(&got) {
            let expected = f32::from_bits(row[2]);
            assert!(
                ulp_distance(*value, expected) <= FORWARD_MAX_ULP,
                "{name} a={:08x} b={:08x} got={:08x} expected={:08x}",
                row[0],
                row[1],
                value.to_bits(),
                row[2]
            );
        }
    }
}

/// The repair is correctly rounded except when the double-double result sits within 1e-14 of an
/// f32 midpoint; none of the rows does.
#[test]
fn near_root_repair_is_correctly_rounded_on_the_rows() {
    let mut repaired = 0;
    for row in ROWS {
        let (left, right) = (f32::from_bits(row[0]), f32::from_bits(row[1]));
        let larger = left.max(right);
        if larger < 0.0 && larger > -0.71 {
            let got = near_root_f32(left, right);
            assert_eq!(got.to_bits(), row[2], "a={:08x} b={:08x}", row[0], row[1]);
            repaired += 1;
        }
    }
    assert!(repaired >= 80, "{repaired}");
}

#[test]
fn seeded_gradients_match_decimal_weights_within_two_ulp_on_every_isa() {
    let (left, right) = columns();
    let seed = vec![1.0f32; ROWS.len()];
    for (name, runtime) in isas() {
        let [left_gradient, right_gradient] = gradients(&runtime, (&left, &right), &seed);
        for (index, row) in ROWS.iter().enumerate() {
            for (got, expected) in [
                (left_gradient[index], row[3]),
                (right_gradient[index], row[4]),
            ] {
                assert!(
                    ulp_distance(got, f32::from_bits(expected)) <= GRADIENT_MAX_ULP,
                    "{name} a={:08x} b={:08x} got={:08x} expected={:08x}",
                    row[0],
                    row[1],
                    got.to_bits(),
                    expected
                );
            }
        }
    }
}

/// Every ISA publishes the scalar bits for each row at every window length 1..=33, so tails
/// one below, at and one above each lane width (4, 8, 16) are covered, including length 17.
#[test]
fn every_isa_and_tail_length_publishes_the_scalar_bits() {
    let (left, right) = columns();
    let runtimes = isas();
    let scalar = forward(&runtimes[0].1, &left, &right);
    for (name, runtime) in &runtimes[1..] {
        for length in 1..=33 {
            for start in [0, 3, 40] {
                let end = (start + length).min(left.len());
                let got = forward(runtime, &left[start..end], &right[start..end]);
                for (offset, value) in got.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        scalar[start + offset].to_bits(),
                        "{name} length {length} start {start} row {}",
                        start + offset
                    );
                }
            }
        }
    }
}

/// The lane body and the outlined repair agree on which lanes are near the root: a register of
/// one near-root lane among ordinary lanes keeps every ordinary lane's bits.
#[test]
fn a_single_near_root_lane_does_not_change_its_neighbors() {
    let (left, right) = columns();
    let reference = forward(&isas()[0].1, &left, &right);
    for (name, runtime) in isas() {
        for (index, row) in ROWS.iter().enumerate() {
            let larger = f32::from_bits(row[0]).max(f32::from_bits(row[1]));
            if !(larger < 0.0 && larger > -0.71) {
                continue;
            }
            let mut mixed_left = vec![1.0f32; 17];
            let mut mixed_right = vec![2.0f32; 17];
            mixed_left[16] = f32::from_bits(row[0]);
            mixed_right[16] = f32::from_bits(row[1]);
            let got = forward(&runtime, &mixed_left, &mixed_right);
            assert_eq!(
                got[16].to_bits(),
                reference[index].to_bits(),
                "{name} {index}"
            );
            let ordinary = 2.0 + (-1.0f32).exp().ln_1p();
            assert!(
                got[..16]
                    .iter()
                    .all(|value| (value - ordinary).abs() < 1.0e-6)
            );
        }
    }
}

/// A requested left-only gradient computes only the left weight, and it is the Decimal weight
/// for a near-root pair whose f32 `a - b` is inexact (gap 12.6).
#[test]
fn one_sided_demand_computes_only_the_requested_gradient_near_the_root() {
    let row = ROWS.iter().find(|row| row[0] == 0xb65b_fb05).unwrap();
    let (left, right) = (f32::from_bits(row[0]), f32::from_bits(row[1]));
    for (name, runtime) in isas() {
        runtime.enter(|| {
            let first = Tensor::from_slice(&[left])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let second = Tensor::from_slice(&[right]).unwrap();
            first
                .logaddexp(&second)
                .unwrap()
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_slice(&[1.0f32]).unwrap()),
                    retain: false,
                })
                .unwrap();
            assert!(second.grad().is_none(), "{name}");
            let got = first.grad().unwrap().to_vec::<f32>().unwrap()[0];
            assert!(
                ulp_distance(got, f32::from_bits(row[3])) <= GRADIENT_MAX_ULP,
                "{name}"
            );
        });
    }
}

/// Lane bodies are the register-level contract; a scalar lane must agree with the tensor.
#[test]
fn scalar_lane_body_matches_the_published_tensor() {
    let (left, right) = columns();
    let (_, runtime) = isas().remove(0);
    let tensor = forward(&runtime, &left, &right);
    for (index, value) in tensor.iter().enumerate() {
        let lane = logaddexp_lanes(F32x1::splat(left[index]), F32x1::splat(right[index]));
        let mut out = [0.0f32];
        // SAFETY: one f32 slot for the width-one lane.
        unsafe { lane.store(out.as_mut_ptr()) };
        assert_eq!(out[0].to_bits(), value.to_bits(), "row {index}");
    }
}
