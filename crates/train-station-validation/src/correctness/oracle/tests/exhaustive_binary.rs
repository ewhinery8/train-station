//! Dense-random and edge-grid coverage for binary `pow`.

use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::super::eval::evaluate_forward;
use super::super::eval_vjp::evaluate_vjp;
use super::super::exhaustive::ChunkScore;
use super::super::exhaustive_unary::score_element;
use super::super::types::SignedZeroRule;
use super::super::ulp::score_ulp;

/// Subnormals, signed zeros, infinities, NaN, overflow thresholds, and integral exponents.
pub(in super::super) fn binary_edge_grid() -> Vec<(f32, f32)> {
    let mut values = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.5,
        2.0,
        -0.5,
        -2.0,
        0.25,
        4.0,
        3.0,
        -3.0,
        10.0,
        0.1,
        1.5,
        -1.5,
        127.0,
        128.0,
        -126.0,
        -149.0,
        -150.0,
        f32::MAX,
        -f32::MAX,
        f32::from_bits(0x3f80_0001),
        f32::from_bits(0x3f7f_ffff),
    ];

    for power in -12..=12 {
        values.push(2.0f32.powi(power));
    }

    let mut pairs = Vec::new();
    for base in &values {
        for exponent in &values {
            pairs.push((*base, *exponent));
        }
    }

    for base in [1.001f32, 1.5, 2.5, 3.0, 0.7, 10.0, 0.01] {
        for exponent in [64.0, 80.0, 96.5, 120.0, -64.0, -90.0, 72.25] {
            pairs.push((base, exponent));
            pairs.push((-base, exponent));
        }
    }

    pairs
}

fn dense_random(count: usize) -> Vec<(f32, f32)> {
    let mut state = 0xA5A5_F00Du32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f32::from_bits(state)
    };

    (0..count).map(|_| (next(), next())).collect()
}

fn score_pow(runtime: &Runtime, pairs: &[(f32, f32)], score: &mut ChunkScore) {
    let mut bases = Vec::with_capacity(4096);
    let mut exponents = Vec::with_capacity(4096);

    for chunk in pairs.chunks(4096) {
        bases.clear();
        exponents.clear();
        bases.extend(chunk.iter().map(|pair| pair.0));
        exponents.extend(chunk.iter().map(|pair| pair.1));

        let candidate = runtime.enter(|| {
            Tensor::from_slice(&bases)
                .unwrap()
                .pow(&Tensor::from_slice(&exponents).unwrap())
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        });

        let shapes = [vec![chunk.len()], vec![chunk.len()]];
        let oracle = evaluate_forward("pow", &[bases.clone(), exponents.clone()], &shapes, &[])
            .expect("pow oracle");

        for (index, value) in candidate.iter().enumerate() {
            score_element(
                *value,
                (oracle.values[index], oracle.uncertainty[index]),
                (1, bases[index]),
                score,
            );
        }
    }
}

struct VjpTally {
    pass: u64,
    fail: u64,
    inconclusive: u64,
    max_ulp: u32,
}

fn score_smooth_vjp(runtime: &Runtime, pairs: &[(f32, f32)]) -> VjpTally {
    let bases: Vec<f32> = pairs.iter().map(|pair| pair.0).collect();
    let exponents: Vec<f32> = pairs.iter().map(|pair| pair.1).collect();
    let seed = vec![1.0f32; pairs.len()];
    let shapes = [vec![pairs.len()], vec![pairs.len()]];

    let oracle = evaluate_vjp(
        "pow",
        &[bases.clone(), exponents.clone()],
        &shapes,
        &seed,
        &[],
    )
    .expect("pow vjp oracle");

    let (base_grad, exponent_grad) = runtime.enter(|| {
        let base = Tensor::from_slice(&bases)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let exponent = Tensor::from_slice(&exponents)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        base.pow(&exponent)
            .unwrap()
            .backward_with(
                train_station::BackwardOptions::new().with_seed(Tensor::from_slice(&seed).unwrap()),
            )
            .unwrap();
        (
            base.grad().unwrap().to_vec::<f32>().unwrap(),
            exponent.grad().unwrap().to_vec::<f32>().unwrap(),
        )
    });

    let mut tally = VjpTally {
        pass: 0,
        fail: 0,
        inconclusive: 0,
        max_ulp: 0,
    };

    for (candidate, reference) in [base_grad.as_slice(), exponent_grad.as_slice()]
        .into_iter()
        .zip(oracle.iter())
    {
        let mut finite_candidate = Vec::new();
        let mut finite_oracle = Vec::new();

        for (got, expected) in candidate.iter().zip(reference) {
            if !expected.is_finite() {
                tally.inconclusive += 1;
                continue;
            }
            finite_candidate.push(*got);
            finite_oracle.push(*expected);
        }

        if finite_oracle.is_empty() {
            continue;
        }

        let (_status, max_ulp, hist) =
            score_ulp(&finite_candidate, &finite_oracle, SignedZeroRule::Ignore, 2);
        tally.max_ulp = tally.max_ulp.max(max_ulp);
        let scored = hist.exact + hist.one + hist.two + hist.up_to_four + hist.above_four;
        let passed = hist.exact + hist.one + hist.two;
        tally.pass += passed;
        tally.fail += scored - passed;
        let class_fail = finite_oracle.len() as u64 - scored;
        tally.fail += class_fail;
    }

    tally
}

// Historical population: unsigned wrap produces large positive exponents.
// Preserve its exact generator and unit seeds as a labeled legacy control.
fn legacy_unsigned_pairs() -> Vec<(f32, f32)> {
    let mut state = 0x0C0F_FEEDu32;
    let mut next = || {
        state = state.wrapping_mul(2_246_822_519).wrapping_add(326_648_991);
        state
    };
    let mut pairs = Vec::new();
    while pairs.len() < 8192 {
        let base_bits = 0x3e80_0000 | (next() & 0x007f_ffff);
        let exponent_bits = (next() % 800).wrapping_sub(400) as f32 / 50.0;
        let base = f32::from_bits(base_bits);
        if base > 0.0 && base.is_finite() && exponent_bits.is_finite() {
            pairs.push((base, exponent_bits));
        }
    }
    pairs
}

fn verdict(score: &ChunkScore) -> (u64, u64, u64) {
    let hist = score.histogram;
    let pass = hist.exact + hist.one;
    let fail = hist.two + hist.up_to_four + hist.above_four + score.class_failures;
    (pass, fail, score.unresolved)
}

/// Prints the grid line used as part-A evidence (`--nocapture`).
#[allow(clippy::print_stdout)]
#[test]
fn pow_dense_random_and_binary_edge_grid_meet_one_ulp() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let mut pairs = binary_edge_grid();
    let edge_count = pairs.len();
    let random = dense_random(1 << 16);
    pairs.extend(random);

    let mut score = ChunkScore::default();
    score_pow(&runtime, &pairs, &mut score);
    let (pass, fail, inconclusive) = verdict(&score);

    println!(
        "pow forward pairs={} edge={} pass={} fail={} inconclusive={} max_ulp={} class_failures={}",
        pairs.len(),
        edge_count,
        pass,
        fail,
        inconclusive,
        score.max_ulp,
        score.class_failures
    );

    assert_eq!(fail, 0, "max_ulp {}", score.max_ulp);
    assert!(score.max_ulp <= 1, "{}", score.max_ulp);
}

/// Dense random plus the shared edge grid, including quadrant boundaries. Not 2^64.
#[allow(clippy::print_stdout)]
#[test]
fn atan2_dense_random_and_edge_grid_meet_one_ulp() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let mut pairs = binary_edge_grid();
    let edge_count = pairs.len();
    pairs.extend(dense_random(1 << 16));

    let mut score = ChunkScore::default();
    score_atan2(&runtime, &pairs, &mut score);
    let (pass, fail, inconclusive) = verdict(&score);

    println!(
        "atan2 forward pairs={} edge={} pass={} fail={} inconclusive={} max_ulp={} class_failures={}",
        pairs.len(),
        edge_count,
        pass,
        fail,
        inconclusive,
        score.max_ulp,
        score.class_failures
    );

    assert_eq!(fail, 0, "max_ulp {}", score.max_ulp);
    assert!(score.max_ulp <= 1, "{}", score.max_ulp);
}

fn score_atan2(runtime: &Runtime, pairs: &[(f32, f32)], score: &mut ChunkScore) {
    let mut ys = Vec::with_capacity(4096);
    let mut xs = Vec::with_capacity(4096);
    for chunk in pairs.chunks(4096) {
        ys.clear();
        xs.clear();
        ys.extend(chunk.iter().map(|pair| pair.0));
        xs.extend(chunk.iter().map(|pair| pair.1));

        let candidate = runtime.enter(|| {
            Tensor::from_slice(&ys)
                .unwrap()
                .atan2(&Tensor::from_slice(&xs).unwrap())
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        });

        let shapes = [vec![chunk.len()], vec![chunk.len()]];
        let oracle = evaluate_forward("atan2", &[ys.clone(), xs.clone()], &shapes, &[])
            .expect("atan2 oracle");

        for (index, value) in candidate.iter().enumerate() {
            score_element(
                *value,
                (oracle.values[index], oracle.uncertainty[index]),
                (1, ys[index]),
                score,
            );
        }
    }
}

#[allow(clippy::print_stdout)]
#[test]
fn pow_vjp_legacy_unsigned_unit_seed_points_meet_two_ulp() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let pairs = legacy_unsigned_pairs();
    let tally = score_smooth_vjp(&runtime, &pairs);

    println!(
        "pow vjp legacy unsigned exponent/unit seed pass={} fail={} inconclusive={} max_ulp={}",
        tally.pass, tally.fail, tally.inconclusive, tally.max_ulp
    );

    assert_eq!(tally.fail, 0);
    assert!(tally.max_ulp <= 2);
}
