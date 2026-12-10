//! `logaddexp` contract tests. Expectations are Decimal-generated rows (160-digit forward,
//! 60-digit logistic weights), never the kernel's own `larger + ln(1 + exp(-gap))` form.

use crate::ops::logaddexp::tests::fixtures::ROWS;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::logaddexp::{
    body_f64, logaddexp_lanes, near_root_f32, near_root_f64,
};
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

/// Dump near-root pairs and the repair's f64 value to `$TS97_REPAIR_OUT`, one `a b f64_bits`
/// line each, for `evidence/ts97-logaddexp/repair_error.py` to measure the double-double error
/// against 160-digit Decimal. Pairs are the lines `a_bits b_bits ...` of `$TS97_REPAIR_IN`
/// (the exhaustive screen's candidates) when set, otherwise random roots and their neighbors.
#[test]
#[ignore = "writes the repair error audit input; explicit evidence run"]
fn dump_near_root_values_for_the_error_audit() {
    let Some(path) = std::env::var_os("TS97_REPAIR_OUT") else {
        return;
    };
    let mut pairs: Vec<(f32, f32)> = Vec::new();
    if let Some(input) = std::env::var_os("TS97_REPAIR_IN") {
        for line in std::fs::read_to_string(input).unwrap().lines() {
            let mut parts = line.split_whitespace();
            if let (Some(left), Some(right)) = (parts.next(), parts.next())
                && let (Ok(left), Ok(right)) = (
                    u32::from_str_radix(left, 16),
                    u32::from_str_radix(right, 16),
                )
            {
                pairs.push((f32::from_bits(left), f32::from_bits(right)));
            }
        }
    } else {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let larger = f32::from_bits(0x8000_0001 + (state % 0x3f33_3332) as u32);
            let partner = (-f64::from(larger).exp_m1()).ln() as f32;
            for step in 0..3u32 {
                pairs.push((larger, f32::from_bits(partner.to_bits() + step)));
            }
        }
    }
    let mut text = String::new();
    for (larger, other) in pairs {
        if larger.max(other) < 0.0 && other.is_finite() {
            text.push_str(&format!(
                "{:08x} {:08x} {:016x}\n",
                larger.to_bits(),
                other.to_bits(),
                near_root_f64(larger, other).to_bits()
            ));
        }
    }
    std::fs::write(path, text).unwrap();
}

/// Dump pairs on both sides of the near-root threshold (`|result| = |larger| / 64`) with the
/// packed f64 body's value to `$TS97_BODY_OUT`, for `evidence/ts97-logaddexp/body_error.py`.
#[test]
#[ignore = "writes the f64 body error audit input; explicit evidence run"]
fn dump_body_values_around_the_threshold_for_the_error_audit() {
    let Some(path) = std::env::var_os("TS97_BODY_OUT") else {
        return;
    };
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut text = String::new();
    for _ in 0..40_000 {
        let gap = 10f64.powf(-4.0 + 5.3 * random());
        let correction = (1.0 + (-gap).exp()).ln();
        let skew = (random() - 0.5) * 0.12;
        let larger = (-correction * (1.0 + skew)) as f32;
        let other = (f64::from(larger) - gap) as f32;
        text.push_str(&format!(
            "{:08x} {:08x} {:016x}\n",
            larger.to_bits(),
            other.to_bits(),
            body_f64(larger, other).to_bits()
        ));
    }
    std::fs::write(path, text).unwrap();
}

/// Diagnostic timing of the outlined repair: median ns per element of a 2^20-element forward on
/// the best ISA this host executes, with a fraction of the lanes held at near-root pairs
/// (gaps from 1e-4 to 20) and the rest at the ordinary pair `(1, 2)`. Explicit measurement:
/// `cargo test --release --lib ops::logaddexp::accuracy_tests::time_near_root_density --
/// --ignored --nocapture`.
#[test]
#[ignore = "diagnostic timing; explicit measurement"]
#[allow(clippy::print_stdout)] // the measurement line of a `--nocapture` run
fn time_near_root_density() {
    let count = 1usize << 20;
    let (name, runtime) = isas().pop().unwrap();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for every in [0usize, 64, 8, 1] {
        let (mut left, mut right) = (vec![1.0f32; count], vec![2.0f32; count]);
        for index in 0..count {
            if every != 0 && index % every == 0 {
                let gap = 10f64.powf(-4.0 + 5.3 * random());
                let larger = -(1.0 + (-gap).exp()).ln();
                left[index] = larger as f32;
                right[index] = (larger - gap) as f32;
            }
        }
        let mut samples = Vec::new();
        for _ in 0..9 {
            let start = std::time::Instant::now();
            std::hint::black_box(forward(&runtime, &left, &right));
            samples.push(start.elapsed().as_nanos() as f64 / count as f64);
        }
        samples.sort_by(f64::total_cmp);
        let label = if every == 0 {
            "none".to_string()
        } else {
            format!("1 in {every}")
        };
        println!(
            "{name} near-root lanes {label}: median {:.2} ns/element",
            samples[4]
        );
    }
}
