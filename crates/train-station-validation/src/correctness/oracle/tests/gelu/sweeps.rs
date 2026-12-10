//! ISA sweeps of the real forward and seeded-VJP gates: the negative tail, the moderate
//! range, the derivative's zero crossing, the decades and the ignored full domain.

use train_station::{BackwardOptions, Runtime, Tensor};

use super::{FORWARD_MAX_ULP, KINDS, Kind, oracle_forward, oracle_gradient};
use crate::correctness::oracle::score::ELEMENTWISE_VJP_MAX_ULP;
use crate::correctness::oracle::tests::test_support::{
    Random, Threading, isas, same_bits, sweep_knob,
};
use crate::correctness::oracle::{
    OracleStatus, SignedZeroRule, score_forward, score_vjp, ulp_distance,
};

fn stride() -> usize {
    sweep_knob("TS28_SWEEP_STRIDE", 11)
}

fn forward(runtime: &Runtime, kind: Kind, inputs: &[f32]) -> Vec<f32> {
    runtime.enter(|| {
        Tensor::from_slice(inputs)
            .unwrap()
            .gelu(kind.approximate)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    })
}

fn gradient(runtime: &Runtime, kind: Kind, inputs: &[f32], seeds: &[f32]) -> Vec<f32> {
    runtime.enter(|| {
        let input = Tensor::from_slice(inputs)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let seed = Tensor::from_slice(seeds).unwrap();

        input
            .gelu(kind.approximate)
            .unwrap()
            .backward_with(BackwardOptions::new().with_seed(seed))
            .unwrap();

        input.grad().unwrap().to_vec::<f32>().unwrap()
    })
}

/// Largest forward / gradient ULP of one batch on every ISA; every ISA must publish the
/// scalar bits, and the batch must pass the real gates.
fn gate_batch(kind: Kind, inputs: &[f32], seeds: &[f32]) -> (u32, u32) {
    let truth_forward = oracle_forward(kind, inputs);
    let truth_gradient = oracle_gradient(kind, inputs, seeds);
    let mut baseline: Option<(Vec<f32>, Vec<f32>)> = None;
    let mut worst = (0, 0);

    for (label, runtime) in isas(Threading::CallerOnly) {
        let got_forward = forward(&runtime, kind, inputs);
        let got_gradient = gradient(&runtime, kind, inputs, seeds);

        match &baseline {
            None => {
                worst = (
                    assert_lanes(kind, inputs, &truth_forward, &got_forward, FORWARD_MAX_ULP),
                    assert_lanes(
                        kind,
                        inputs,
                        &truth_gradient,
                        &got_gradient,
                        ELEMENTWISE_VJP_MAX_ULP,
                    ),
                );
                real_gates(kind, inputs, seeds, (&got_forward, &got_gradient));
                baseline = Some((got_forward, got_gradient));
            }
            Some((scalar_forward, scalar_gradient)) => {
                for lane in 0..inputs.len() {
                    assert!(
                        same_bits(got_forward[lane], scalar_forward[lane]),
                        "{} {label} forward x={:08x}",
                        kind.name,
                        inputs[lane].to_bits()
                    );
                    assert!(
                        same_bits(got_gradient[lane], scalar_gradient[lane]),
                        "{} {label} gradient x={:08x} seed={:08x}",
                        kind.name,
                        inputs[lane].to_bits(),
                        seeds[lane].to_bits()
                    );
                }
            }
        }
    }

    worst
}

/// The batch through `score_forward` and `score_vjp`. A rounding midpoint the oracle cannot
/// resolve is inconclusive, never a pass; a failure is a failure.
fn real_gates(kind: Kind, inputs: &[f32], seeds: &[f32], got: (&[f32], &[f32])) {
    let shape = [vec![inputs.len()]];
    let report = score_forward(
        "gelu",
        &[inputs.to_vec()],
        &shape,
        &kind.attributes,
        got.0,
        None,
    );
    assert_ne!(report.status(), OracleStatus::Fail, "{} forward", kind.name);

    let truth = oracle_gradient(kind, inputs, seeds);
    let mut finite = (Vec::new(), Vec::new(), Vec::new());

    for lane in 0..inputs.len() {
        if truth[lane].is_finite() && (truth[lane] as f32).is_finite() && got.1[lane].is_finite() {
            finite.0.push(inputs[lane]);
            finite.1.push(seeds[lane]);
            finite.2.push(got.1[lane]);
        }
    }

    let report = score_vjp(
        "gelu",
        &[finite.0.clone()],
        &[vec![finite.0.len()]],
        &kind.attributes,
        &finite.1,
        &[Some(finite.2)],
        &[true],
    );
    assert_eq!(
        report.status(),
        OracleStatus::Pass,
        "{} gradient",
        kind.name
    );
}

/// Per-lane limit, then the batch through the real gate. Returns the largest ULP.
fn assert_lanes(kind: Kind, inputs: &[f32], truth: &[f64], got: &[f32], limit: u32) -> u32 {
    let mut worst = 0;

    for lane in 0..got.len() {
        let expected = truth[lane] as f32;
        let distance = ulp_distance(got[lane], expected, SignedZeroRule::Ignore);
        assert!(
            distance.is_some_and(|ulp| ulp <= limit),
            "{} x={:08x} got={:08x} expect={:08x} ulp={distance:?}",
            kind.name,
            inputs[lane].to_bits(),
            got[lane].to_bits(),
            expected.to_bits(),
        );
        worst = worst.max(distance.unwrap_or(0));
    }

    worst
}

/// 65536 lanes per tensor keeps a full-density sweep inside the pool's backing limit.
const BATCH: usize = 65536;

/// Largest ULP seen on the scalar baseline, and how many lanes were checked.
struct Sweep {
    forward: u32,
    gradient: u32,
    lanes: usize,
}

impl Sweep {
    /// Within both step limits, and not an empty loop.
    fn assert_holds(&self, at_least: usize, what: &str) {
        assert!(self.lanes >= at_least, "{what}: only {} lanes", self.lanes);
        assert!(
            self.forward <= FORWARD_MAX_ULP,
            "{what}: forward {}",
            self.forward
        );
        assert!(
            self.gradient <= ELEMENTWISE_VJP_MAX_ULP,
            "{what}: gradient {}",
            self.gradient
        );
    }
}

fn sweep_bits(kind: Kind, range: std::ops::Range<u32>, step: usize, seeds: &mut Random) -> Sweep {
    let mut sweep = Sweep {
        forward: 0,
        gradient: 0,
        lanes: 0,
    };
    let mut inputs = Vec::with_capacity(BATCH);
    let flush = |inputs: &mut Vec<f32>, seeds: &mut Random, sweep: &mut Sweep| {
        if inputs.is_empty() {
            return;
        }

        let seed: Vec<f32> = (0..inputs.len())
            .map(|lane| match lane % 4 {
                0 => 1.0,
                1 => 2.5,
                2 => -3.75,
                _ => seeds.decade(-3.0, 30.0),
            })
            .collect();
        let (forward, gradient) = gate_batch(kind, inputs, &seed);

        sweep.forward = sweep.forward.max(forward);
        sweep.gradient = sweep.gradient.max(gradient);
        sweep.lanes += inputs.len();
        inputs.clear();
    };

    for bits in range.step_by(step) {
        inputs.push(f32::from_bits(bits));
        if inputs.len() == BATCH {
            flush(&mut inputs, seeds, &mut sweep);
        }
    }

    flush(&mut inputs, seeds, &mut sweep);

    sweep
}

/// Negative tail from `-5` to the f32 underflow edge, sign-magnitude bit patterns `0xc0a00000..0xc1700000`.
/// Covers the Tanh forward failure (`-5.81`), the gradient failures (`-5.94`, `-6.94`), the Erf forward
/// failure (`-6.44`) and both wrong zeros (`-7.25`, `-8.375`).
#[test]
fn negative_tail_holds_the_forward_and_vjp_gates_on_every_isa() {
    for kind in KINDS {
        let mut seeds = Random(0x28);
        let sweep = sweep_bits(kind, 0xc0a0_0000..0xc170_0000, stride(), &mut seeds);
        sweep.assert_holds(0x00d0_0000 / stride().max(1) / 2, kind.name);
    }
}

/// `x` in `[-5, -1)` and the positive side up to the point where `gelu(x) = x`.
#[test]
fn moderate_range_holds_the_gates_on_every_isa() {
    for kind in KINDS {
        let mut seeds = Random(0x29);

        for range in [0xbf80_0000..0xc0a0_0000u32, 0x3d80_0000..0x4180_0000] {
            let sweep = sweep_bits(kind, range, stride() * 4, &mut seeds);
            sweep.assert_holds(100_000 / stride().max(1), kind.name);
        }
    }
}

/// The derivative `Phi(x) + x phi(x)` (and its Tanh twin) crosses zero near `-0.7518` and `-0.7525`.
/// Every f32 within `2^16` of each root, at full density, against the f64 oracle.
#[test]
fn zero_crossing_of_the_derivative_holds_two_ulp_at_full_density() {
    for (kind, root) in [(KINDS[0], -0.752_461_4f32), (KINDS[1], -0.751_791_5f32)] {
        let centre = root.to_bits();
        let mut seeds = Random(0x30);
        let sweep = sweep_bits(kind, centre - 65536..centre + 65536, 1, &mut seeds);

        sweep.assert_holds(131_072, kind.name);
    }
}

/// Decades of magnitude on both signs, including subnormals and the huge range where the
/// result is `x`, `-0` or the saturated slope.
#[test]
fn decade_samples_hold_the_gates_on_every_isa() {
    let mut random = Random(0x31);
    for kind in KINDS {
        let mut inputs: Vec<f32> = (0..BATCH).map(|_| random.decade(-45.0, 38.0)).collect();
        inputs.extend([
            0.0,
            -0.0,
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
        ]);

        let seeds: Vec<f32> = inputs
            .iter()
            .enumerate()
            .map(|(lane, _)| {
                if lane % 2 == 0 {
                    1.0
                } else {
                    random.decade(-10.0, 38.0)
                }
            })
            .collect();

        let worst = gate_batch(kind, &inputs, &seeds);
        assert!(worst.0 <= FORWARD_MAX_ULP && worst.1 <= ELEMENTWISE_VJP_MAX_ULP);
    }
}

/// Every finite f32 and both infinities, both attributes, every ISA, forward 1 ULP and seeded
/// VJP 2 ULP against the independent oracle (seed cycle `1, 2.5, -3.75, 10^[-3, 30]`).
/// Explicit evidence run: `cargo test --release -p train-station-validation --lib
/// gelu_tests::sweeps::full_domain -- --ignored --nocapture`.
#[test]
#[ignore = "full-domain GELU sweep; explicit evidence run"]
#[allow(clippy::print_stdout)] // the evidence line of a `--nocapture` run
fn full_domain_holds_the_gates_on_every_isa() {
    for kind in KINDS {
        let mut seeds = Random(0x32);
        let mut lanes = 0;

        for range in [0x0000_0000..0x7f80_0001u32, 0x8000_0000..0xff80_0001u32] {
            let sweep = sweep_bits(kind, range, 1, &mut seeds);
            sweep.assert_holds(0x7f80_0000, kind.name);
            lanes += sweep.lanes;
            println!(
                "{} lanes {} forward max ULP {} gradient max ULP {}",
                kind.name, sweep.lanes, sweep.forward, sweep.gradient
            );
        }

        assert_eq!(lanes, 2 * 0x7f80_0001usize);
    }
}
