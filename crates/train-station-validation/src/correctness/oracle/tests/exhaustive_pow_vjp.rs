//! Signed smooth exponents and signed nonunit seeds; the legacy grid is separate.

use std::io::Write;

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuFeatures;
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

use super::super::eval_vjp::evaluate_vjp;
use super::super::types::SignedZeroRule;
use super::super::ulp::ulp_distance;

#[derive(Clone, Debug)]
struct SmoothInputs {
    bases: Vec<f32>,
    exponents: Vec<f32>,
    seeds: Vec<f32>,
}

impl SmoothInputs {
    fn signed() -> Self {
        let mut state = 0x0c0f_feedu32;
        let mut next = || {
            state = state.wrapping_mul(2_246_822_519).wrapping_add(326_648_991);
            state
        };

        let mut bases = Vec::with_capacity(8192);
        let mut exponents = Vec::with_capacity(8192);
        let mut seeds = Vec::with_capacity(8192);
        let seed_cycle = [0.25, -0.25, 2.0, -2.0, 4.0, -4.0, 1.0, -1.5];

        for index in 0..8192 {
            bases.push(f32::from_bits(0x3e80_0000 | (next() & 0x007f_ffff)));
            // Cast before subtraction: the negative half stays in [-8, 0).
            exponents.push(((next() % 800) as i32 - 400) as f32 / 50.0);
            seeds.push(seed_cycle[index % seed_cycle.len()]);
        }

        assert!(exponents.iter().all(|&value| (-8.0..8.0).contains(&value)));
        assert!(exponents.iter().any(|&value| value < 0.0));
        assert!(exponents.iter().any(|&value| value > 0.0));
        assert_eq!(exponents.iter().filter(|&&value| value < 0.0).count(), 4073);
        assert_eq!(seeds.iter().filter(|&&value| value != 1.0).count(), 7168);
        assert_eq!(seeds.iter().filter(|&&value| value < 0.0).count(), 4096);

        Self {
            bases,
            exponents,
            seeds,
        }
    }

    fn gradients(&self, runtime: &Runtime) -> [Vec<f32>; 2] {
        runtime.enter(|| {
            let base = Tensor::from_slice(&self.bases)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let exponent = Tensor::from_slice(&self.exponents)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            base.pow(&exponent)
                .unwrap()
                .backward_with(
                    BackwardOptions::new().with_seed(Tensor::from_slice(&self.seeds).unwrap()),
                )
                .unwrap();
            [
                base.grad().unwrap().to_vec::<f32>().unwrap(),
                exponent.grad().unwrap().to_vec::<f32>().unwrap(),
            ]
        })
    }

    fn reference(&self) -> Vec<Vec<f64>> {
        let shapes = [vec![self.bases.len()], vec![self.exponents.len()]];
        evaluate_vjp(
            "pow",
            &[self.bases.clone(), self.exponents.clone()],
            &shapes,
            &self.seeds,
            &[],
        )
        .unwrap()
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct Tally {
    pass: u64,
    fail: u64,
    nonfinite_reference: u64,
    max_ulp: u32,
}

fn score(inputs: &SmoothInputs, candidate: &[Vec<f32>; 2], oracle: &[Vec<f64>]) -> Tally {
    let mut tally = Tally::default();
    let mut examples = 0;

    for (derivative, (got, expected)) in candidate.iter().zip(oracle).enumerate() {
        assert_eq!(got.len(), inputs.bases.len());
        for (index, (&got, &reference)) in got.iter().zip(expected).enumerate() {
            if !reference.is_finite() {
                tally.nonfinite_reference += 1;
                continue;
            }
            let distance = ulp_distance(got, reference as f32, SignedZeroRule::Ignore);
            let passed = distance.is_some_and(|distance| distance <= 2);
            tally.max_ulp = tally.max_ulp.max(distance.unwrap_or(u32::MAX));

            if passed {
                tally.pass += 1;
            } else {
                tally.fail += 1;
            }

            if !passed && examples < 16 {
                writeln!(std::io::stderr(),
                    "signed VJP failure derivative={derivative} x={:08x} e={:08x} g={:08x} got={:08x} mathematical_f64={reference:e} rounded={:08x} ulp={distance:?}",
                    inputs.bases[index].to_bits(), inputs.exponents[index].to_bits(),
                    inputs.seeds[index].to_bits(), got.to_bits(), (reference as f32).to_bits()).unwrap();
                examples += 1;
            }
        }
    }

    tally
}

#[test]
fn pow_vjp_signed_smooth_nonunit_seeds_meet_two_ulp() {
    let inputs = SmoothInputs::signed();
    let oracle = inputs.reference();
    let host = CpuFeatures::detect();
    let mut failed = Vec::new();
    let mut baseline: Option<[Vec<f32>; 2]> = None;

    let available = [
        ("scalar", true),
        ("sse", host.sse2()),
        ("avx2", host.avx2() && host.fma()),
        ("avx512", host.avx512f() && host.fma()),
    ];

    let negative = inputs
        .exponents
        .iter()
        .filter(|&&value| value < 0.0)
        .count();

    for (suffix, available) in available {
        if !available {
            writeln!(
                std::io::stderr(),
                "signed VJP {suffix}: hardware-deferred, not scored"
            )
            .unwrap();
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(train_station::runtime::CpuFeatures::ALL)
            .dispatch_mode(DispatchMode::force(format!("pow_cpu_{suffix}"), "1.0.0"))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        let candidate = inputs.gradients(&runtime);

        if let Some(previous) = &baseline {
            for (left, right) in candidate.iter().zip(previous) {
                assert!(
                    left.iter()
                        .zip(right)
                        .all(|(left, right)| left.to_bits() == right.to_bits())
                );
            }
        } else {
            baseline = Some(candidate.clone());
        }

        let tally = score(&inputs, &candidate, &oracle);
        writeln!(std::io::stderr(),
            "signed VJP {suffix}: pairs={} negative_exponents={negative} nonunit_seeds=7168 signed_negative_seeds=4096 tally={tally:?}",
            inputs.bases.len()).unwrap();

        if tally.fail != 0 || tally.nonfinite_reference != 0 || tally.max_ulp > 2 {
            failed.push((suffix, tally));
        }
    }

    assert!(
        failed.is_empty(),
        "signed smooth VJP mathematical two-ULP gate: {failed:?}"
    );
}
