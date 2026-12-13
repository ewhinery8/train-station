//! Seeded VJPs of the fourteen unary trigonometric, hyperbolic and error-function ops.

#[cfg(feature = "parallel")]
use train_station::BuiltinCpuProvider;
use train_station::runtime::CpuFeatures;
use train_station::{BackwardOptions, Runtime, Tensor};

use super::GRID_SEEDS;
use crate::correctness::oracle::score::ELEMENTWISE_VJP_MAX_ULP;
use crate::correctness::oracle::tests::test_support::{
    Threading, isas, runtime_with, same_bits, sweep_knob,
};
use crate::correctness::oracle::{
    OracleStatus, SignedZeroRule, evaluate_vjp, score_vjp, ulp_distance,
};

const UNARY: &[&str] = &[
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "erf", "erfc",
];

fn stride() -> usize {
    sweep_knob("TS_TRIG_VJP_SWEEP_STRIDE", 11)
}

fn apply(op: &str, input: &Tensor) -> Tensor {
    match op {
        "sin" => input.sin(),
        "cos" => input.cos(),
        "tan" => input.tan(),
        "asin" => input.asin(),
        "acos" => input.acos(),
        "atan" => input.atan(),
        "sinh" => input.sinh(),
        "cosh" => input.cosh(),
        "tanh" => input.tanh(),
        "asinh" => input.asinh(),
        "acosh" => input.acosh(),
        "atanh" => input.atanh(),
        "erf" => input.erf(),
        "erfc" => input.erfc(),
        _ => panic!("unknown op {op}"),
    }
    .unwrap()
}

fn accepts(op: &str, input: f32) -> bool {
    match op {
        "acosh" => input >= 1.0,
        "asin" | "acos" => input.abs() <= 1.0,
        "atanh" => input.abs() < 1.0,
        _ => true,
    }
}

/// One op over paired inputs and seeds.
struct Batch<'a> {
    op: &'a str,
    inputs: &'a [f32],
    seeds: &'a [f32],
}

/// `d(op(x))` pulled back through `seeds`, as the public `backward_with` publishes it.
fn gradient(runtime: &Runtime, batch: &Batch<'_>) -> Vec<f32> {
    runtime.enter(|| {
        let input = Tensor::from_slice(batch.inputs)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let seed = Tensor::from_slice(batch.seeds).unwrap();
        apply(batch.op, &input)
            .backward_with(BackwardOptions::new().with_seed(seed))
            .unwrap();

        input.grad().unwrap().to_vec::<f32>().unwrap()
    })
}

/// `tan'` is `1 + y²` of the saved F32 output, so its expectation uses that `y`.
fn tan_expectation(runtime: &Runtime, batch: &Batch<'_>) -> Vec<f64> {
    let saved = runtime.enter(|| {
        let output = Tensor::from_slice(batch.inputs).unwrap().tan().unwrap();
        output.to_vec::<f32>().unwrap()
    });

    saved
        .iter()
        .zip(batch.seeds)
        .map(|(output, seed)| {
            let slope = f64::from(*output);
            f64::from(*seed) * (1.0 + slope * slope)
        })
        .collect()
}

fn expectation(runtime: &Runtime, batch: &Batch<'_>) -> Vec<f64> {
    if batch.op == "tan" {
        return tan_expectation(runtime, batch);
    }

    let shape = vec![batch.inputs.len()];
    evaluate_vjp(
        batch.op,
        &[batch.inputs.to_vec()],
        &[shape],
        batch.seeds,
        &[],
    )
    .expect("VJP oracle")
    .swap_remove(0)
}

/// Per-lane limit check with class and signed-zero rules, then the batch gate.
/// Returns the largest ULP distance.
fn assert_gate(batch: &Batch<'_>, truth: &[f64], got: &[f32]) -> u32 {
    let mut worst = 0;
    let mut finite = (Vec::new(), Vec::new(), Vec::new());

    for lane in 0..got.len() {
        let expected = truth[lane] as f32;
        let distance = ulp_distance(got[lane], expected, SignedZeroRule::Exact);
        let within = distance.is_some_and(|ulp| ulp <= ELEMENTWISE_VJP_MAX_ULP);

        assert!(
            within,
            "{} x={:08x} seed={:08x} got={:08x} expect={:08x} ulp={distance:?}",
            batch.op,
            batch.inputs[lane].to_bits(),
            batch.seeds[lane].to_bits(),
            got[lane].to_bits(),
            expected.to_bits(),
        );

        worst = worst.max(distance.unwrap_or(0));

        if truth[lane].is_finite() {
            finite.0.push(batch.inputs[lane]);
            finite.1.push(batch.seeds[lane]);
            finite.2.push(got[lane]);
        }
    }

    if batch.op != "tan" && !finite.0.is_empty() {
        let shape = vec![finite.0.len()];
        let report = score_vjp(
            batch.op,
            &[finite.0],
            &[shape],
            &[],
            &finite.1,
            &[Some(finite.2)],
            &[true],
        );
        assert_eq!(report.status(), OracleStatus::Pass, "{}", batch.op);
    }

    worst
}

/// Gate on `scalar`, then require every other ISA to match its bits. Returns the worst ULP.
fn gate_on_every_isa(batch: &Batch<'_>) -> u32 {
    let mut reference: Option<Vec<f32>> = None;
    let mut worst = 0;

    for (label, runtime) in isas(Threading::Default) {
        let got = gradient(&runtime, batch);
        match &reference {
            None => {
                let truth = expectation(&runtime, batch);
                worst = assert_gate(batch, &truth, &got);
                reference = Some(got);
            }
            Some(scalar) => {
                for (lane, bits) in scalar.iter().enumerate() {
                    assert!(
                        same_bits(got[lane], *bits),
                        "{} {label} lane {lane} x={:08x} seed={:08x} {:08x} vs {:08x}",
                        batch.op,
                        batch.inputs[lane].to_bits(),
                        batch.seeds[lane].to_bits(),
                        got[lane].to_bits(),
                        bits.to_bits(),
                    );
                }
            }
        }
    }

    worst
}

fn grid_inputs() -> Vec<f32> {
    let mut edge = 0x5f80_0000u32;

    while f32::from_bits(edge) * f32::from_bits(edge) == f32::INFINITY {
        edge -= 1;
    }

    let (below, above) = (f32::from_bits(edge), f32::from_bits(edge + 1));
    let mut inputs = vec![
        0.0,
        0.25,
        0.5,
        1.0,
        1.5,
        11.0,
        60.0,
        90.0,
        100.0,
        1.0e20,
        3.0e38,
        below,
        above,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::INFINITY,
    ];

    let negated: Vec<f32> = inputs.iter().map(|value| -value).collect();
    inputs.extend(negated);

    inputs
}

#[test]
fn seeded_vjps_match_f64_oracle_on_every_isa() {
    for op in UNARY {
        let mut inputs = Vec::new();
        let mut seeds = Vec::new();

        for input in grid_inputs() {
            if accepts(op, input) {
                for seed in GRID_SEEDS {
                    inputs.push(input);
                    seeds.push(seed);
                }
            }
        }

        let batch = Batch {
            op,
            inputs: &inputs,
            seeds: &seeds,
        };
        gate_on_every_isa(&batch);
    }
}

/// Lane 7 of an AVX2 vector, behind seven benign lanes, must equal the scalar value.
#[test]
fn avx2_tail_lane_matches_scalar() {
    let Some((_, avx2)) = isas(Threading::Default)
        .into_iter()
        .find(|(label, _)| *label == "avx2")
    else {
        return;
    };

    let scalar = runtime_with(CpuFeatures::none());

    for op in UNARY {
        let fill: [f32; 7] = if *op == "acosh" {
            [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 8.0]
        } else {
            [0.25, 0.5, -0.5, 0.125, 0.75, -0.25, 0.375]
        };

        let mut inputs = Vec::new();
        let mut seeds = Vec::new();

        for input in grid_inputs()
            .into_iter()
            .filter(|value| accepts(op, *value))
        {
            inputs.extend(fill);
            inputs.push(input);
            seeds.extend([1.0f32; 7]);
            seeds.push(GRID_SEEDS[4]);
        }

        let batch = Batch {
            op,
            inputs: &inputs,
            seeds: &seeds,
        };

        let wide = gradient(&avx2, &batch);
        let narrow = gradient(&scalar, &batch);

        for lane in (7..wide.len()).step_by(8) {
            assert!(same_bits(wide[lane], narrow[lane]), "{op} lane {lane}");
        }
    }
}

/// Seeds that make a representable VJP out of a subnormal or flushed F32 slope.
const TAIL_SEEDS: [f32; 6] = [f32::MAX, -f32::MAX, 1.0e30, -1.0e30, 1.0e10, -1.0e10];

fn tail_batch(op: &str, range: std::ops::Range<u32>) -> (Vec<f32>, Vec<f32>) {
    let mut inputs = Vec::new();
    let mut seeds = Vec::new();

    for bits in range.step_by(stride()) {
        let magnitude = f32::from_bits(bits);
        for input in [magnitude, -magnitude] {
            for seed in TAIL_SEEDS {
                inputs.push(input);
                seeds.push(seed);
            }
        }
    }
    assert!(accepts(op, inputs[0]));

    (inputs, seeds)
}

/// `tanh` for `x` in `[40, 52]` (slope `4e-35..4e-46`) and `erf`/`erfc` for `x` in `[8.5, 10.5]`.
#[test]
fn subnormal_slope_tails_stay_within_two_ulp() {
    let cases = [
        ("tanh", 0x4220_0000u32..0x4250_0001),
        ("erf", 0x4108_0000..0x4128_0001),
        ("erfc", 0x4108_0000..0x4128_0001),
    ];

    // Bounded pieces keep a full-density sweep inside the pool's backing limit.
    let piece = stride() as u32 * 65536;

    for (op, range) in cases {
        for start in range.clone().step_by(piece as usize) {
            let (inputs, seeds) = tail_batch(op, start..(start + piece).min(range.end));

            let batch = Batch {
                op,
                inputs: &inputs,
                seeds: &seeds,
            };
            gate_on_every_isa(&batch);
        }
    }
}

/// `1 ∓ k ulp` for `k < 2^16`: the rounded square cancels to a few bits here.
#[test]
fn inverse_vjps_hold_two_ulp_next_to_one() {
    let one = 1.0f32.to_bits();
    let below: Vec<f32> = (0..65536u32).map(|k| f32::from_bits(one - k)).collect();
    let above: Vec<f32> = (0..65536u32).map(|k| f32::from_bits(one + k)).collect();

    for op in ["asin", "acos", "atanh", "acosh"] {
        let side = if op == "acosh" { &above } else { &below };
        let signed = if op == "acosh" { 1.0 } else { -1.0 };

        let mut inputs = Vec::new();
        let mut seeds = Vec::new();
        for value in side.iter().filter(|value| accepts(op, **value)) {
            for (input, seed) in [(*value, 1.0), (*value * signed, -2.5), (*value, 1.0e-3)] {
                if accepts(op, input) {
                    inputs.push(input);
                    seeds.push(seed);
                }
            }
        }

        let batch = Batch {
            op,
            inputs: &inputs,
            seeds: &seeds,
        };
        gate_on_every_isa(&batch);
    }
}

/// Worker splits of every corrected VJP must publish the single-caller bits.
#[cfg(feature = "parallel")]
#[test]
fn team_split_vjps_match_the_caller_bits() {
    use train_station::kernel::DispatchMode;

    const GRAIN: usize = 4096;
    let length = GRAIN * 4;
    for op in UNARY {
        let extremes: [f32; 3] = match *op {
            "acosh" => [1.0, 1.0e20, 1.0 + f32::EPSILON],
            "asin" | "acos" | "atanh" => [0.99982774, -0.99987704, 0.5],
            "tanh" | "erf" | "erfc" => [45.0, -10.2025, 11.0],
            _ => [1.0e20, -1.0e20, 0.75],
        };

        let mut inputs = vec![if *op == "acosh" { 1.5 } else { 0.375f32 }; length];
        let mut seeds = vec![1.0f32; length];

        for (slot, value) in [0, GRAIN, length - 1].into_iter().zip(extremes) {
            inputs[slot] = if *op == "acosh" { value.abs() } else { value };
            seeds[slot] = 1.0e10;
        }

        let batch = Batch {
            op,
            inputs: &inputs,
            seeds: &seeds,
        };

        let team = Runtime::builder()
            .dispatch_trace_limit(16)
            .dispatch_mode(DispatchMode::force_schedule(
                (format!("{op}_cpu_avx2"), "1.0.0"),
                ("team2-scalar-cleanup", 2),
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        let got = gradient(&team, &batch);
        let caller = gradient(&runtime_with(CpuFeatures::detect()), &batch);

        for (lane, bits) in caller.iter().enumerate() {
            assert!(same_bits(got[lane], *bits), "{op} team lane {lane}");
        }

        let workers = team
            .selected_paths()
            .iter()
            .map(|path| path.workers())
            .max()
            .unwrap_or(0);

        assert_eq!(workers, 2, "{op} did not run on a two-worker team");
    }
}
