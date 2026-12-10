//! The `logaddexp` sweeps through the public Tensor API on every ISA, each batch scored by
//! the real `score_forward` / `score_vjp` gates against the independent oracle, plus the
//! explicit evidence runs (exhaustive smallest-result search, Decimal audit dump).
//!
//! `TS97_SWEEP_SCALE=<n>` multiplies the sweep densities for closing evidence.

use super::super::score::ELEMENTWISE_VJP_MAX_ULP;
use super::super::{OracleStatus, SignedZeroRule, score_forward, score_vjp, ulp_distance};
use crate::correctness::oracle::tests::logaddexp::{
    FORWARD_MAX_ULP, SEARCH_LOWER, SEARCH_UPPER, forward, gradients, oracle_forward,
    oracle_gradients, root_partner, scale, step,
};
use crate::correctness::oracle::tests::logaddexp_rows::ROWS;
use crate::correctness::oracle::tests::test_support::{Random, Threading, isas, same_bits};

const BATCH: usize = 65_536;

struct Gates {
    forward: u32,
    gradient: u32,
    lanes: usize,
}

impl Gates {
    #[allow(clippy::print_stdout)] // the evidence line of a `--nocapture` run
    fn assert_holds(&self, at_least: usize, what: &str) {
        println!(
            "{what}: lanes {} forward max ULP {} gradient max ULP {}",
            self.lanes, self.forward, self.gradient
        );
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

/// Every ISA publishes the scalar bits; the scalar batch holds both ULP limits per lane and
/// passes the real `score_forward` / `score_vjp` gates.
fn gate_batch(left: &[f32], right: &[f32], seed: &[f32]) -> (u32, u32) {
    let truth = oracle_forward(left, right);
    let truth_gradient = oracle_gradients(left, right, seed);
    let mut baseline: Option<(Vec<f32>, [Vec<f32>; 2])> = None;
    let mut worst = (0, 0);

    for (label, runtime) in isas(Threading::CallerOnly) {
        let got = forward(&runtime, left, right);
        let got_gradient = gradients(&runtime, (left, right), seed);

        let Some((scalar, scalar_gradient)) = &baseline else {
            for lane in 0..left.len() {
                let distance = ulp_distance(got[lane], truth[lane] as f32, SignedZeroRule::Ignore);
                assert!(
                    distance.is_some_and(|ulp| ulp <= FORWARD_MAX_ULP),
                    "a={:08x} b={:08x} got={:08x} truth={:08x} ulp={distance:?}",
                    left[lane].to_bits(),
                    right[lane].to_bits(),
                    got[lane].to_bits(),
                    (truth[lane] as f32).to_bits()
                );
                worst.0 = worst.0.max(distance.unwrap_or(0));

                for slot in 0..2 {
                    let expected = truth_gradient[slot][lane] as f32;
                    let distance =
                        ulp_distance(got_gradient[slot][lane], expected, SignedZeroRule::Ignore);
                    assert!(
                        distance.is_some_and(|ulp| ulp <= ELEMENTWISE_VJP_MAX_ULP),
                        "slot {slot} a={:08x} b={:08x} seed={:08x} got={:08x} expect={:08x} ulp={distance:?}",
                        left[lane].to_bits(),
                        right[lane].to_bits(),
                        seed[lane].to_bits(),
                        got_gradient[slot][lane].to_bits(),
                        expected.to_bits()
                    );
                    worst.1 = worst.1.max(distance.unwrap_or(0));
                }
            }

            real_gates(left, right, seed, (&got, &got_gradient));
            baseline = Some((got, got_gradient));
            continue;
        };

        for lane in 0..left.len() {
            assert!(
                same_bits(got[lane], scalar[lane]),
                "{label} forward a={:08x} b={:08x}",
                left[lane].to_bits(),
                right[lane].to_bits()
            );
            for slot in 0..2 {
                assert!(
                    same_bits(got_gradient[slot][lane], scalar_gradient[slot][lane]),
                    "{label} gradient slot {slot} a={:08x} b={:08x} seed={:08x}",
                    left[lane].to_bits(),
                    right[lane].to_bits(),
                    seed[lane].to_bits()
                );
            }
        }
    }

    worst
}

fn real_gates(left: &[f32], right: &[f32], seed: &[f32], got: (&[f32], &[Vec<f32>; 2])) {
    let shapes = [vec![left.len()], vec![left.len()]];
    let inputs = [left.to_vec(), right.to_vec()];

    let report = score_forward("logaddexp", &inputs, &shapes, &[], got.0, None);
    assert_ne!(report.status(), OracleStatus::Fail, "forward");

    let report = score_vjp(
        "logaddexp",
        &inputs,
        &shapes,
        &[],
        seed,
        &[Some(got.1[0].clone()), Some(got.1[1].clone())],
        &[true, true],
    );
    assert_eq!(report.status(), OracleStatus::Pass, "gradient");
}

fn seeds_for(count: usize, random: &mut Random) -> Vec<f32> {
    (0..count)
        .map(|lane| match lane % 4 {
            0 => 1.0,
            1 => 2.5,
            2 => -3.75,
            _ => random.decade(-3.0, 30.0),
        })
        .collect()
}

fn sweep(pairs: impl Iterator<Item = (f32, f32)>, random: &mut Random) -> Gates {
    let mut gates = Gates {
        forward: 0,
        gradient: 0,
        lanes: 0,
    };
    let (mut left, mut right) = (Vec::with_capacity(BATCH), Vec::with_capacity(BATCH));

    let flush =
        |left: &mut Vec<f32>, right: &mut Vec<f32>, random: &mut Random, gates: &mut Gates| {
            if left.is_empty() {
                return;
            }

            let seed = seeds_for(left.len(), random);
            let (forward, gradient) = gate_batch(left, right, &seed);
            gates.forward = gates.forward.max(forward);
            gates.gradient = gates.gradient.max(gradient);
            gates.lanes += left.len();
            left.clear();
            right.clear();
        };

    for (first, second) in pairs {
        left.push(first);
        right.push(second);
        if left.len() == BATCH {
            flush(&mut left, &mut right, random, &mut gates);
        }
    }
    flush(&mut left, &mut right, random, &mut gates);

    gates
}

/// The rows, on every ISA, through the real gates, with unit and non-unit seeds.
#[test]
fn decimal_rows_hold_the_gates_on_every_isa() {
    let left: Vec<f32> = ROWS.iter().map(|row| f32::from_bits(row[0])).collect();
    let right: Vec<f32> = ROWS.iter().map(|row| f32::from_bits(row[1])).collect();
    let mut random = Random(0x97);
    let seed = seeds_for(left.len(), &mut random);
    let worst = gate_batch(&left, &right, &seed);
    assert!(worst.0 <= FORWARD_MAX_ULP && worst.1 <= ELEMENTWISE_VJP_MAX_ULP);
}

/// Root pairs for 1500 gaps from `1e-4` to `20` (log-spaced), each with representable neighbors
/// of both operands: the cancellation band the 9 October review left unexamined.
#[test]
fn gap_sweep_around_the_zero_crossing_holds_the_gates_on_every_isa() {
    let gaps = 1500 * scale();
    let pairs = (0..gaps).flat_map(|index| {
        let fraction = index as f64 / (gaps - 1) as f64;
        let gap = 1.0e-4 * (20.0f64 / 1.0e-4).powf(fraction);
        let larger = (-(1.0 + (-gap).exp()).ln()) as f32;
        let smaller = (f64::from(larger) - gap) as f32;
        (-3..=3).flat_map(move |first| {
            (-3..=3).map(move |second| (step(larger, first), step(smaller, second)))
        })
    });

    let gates = sweep(pairs, &mut Random(0x971));
    gates.assert_holds(gaps * 49, "gap sweep");
}

/// A large targeted search: uniform random negative `larger` operands, the f32 nearest the
/// root partner and neighbors in both operands.
#[test]
fn root_partner_search_holds_the_gates_on_every_isa() {
    let count = 40_000 * scale();
    let mut random = Random(0x972);
    let span = u64::from(SEARCH_UPPER - SEARCH_LOWER);
    let pairs: Vec<(f32, f32)> = (0..count)
        .flat_map(|_| {
            let larger = f32::from_bits(SEARCH_LOWER + (random.next() % span) as u32);
            let partner = root_partner(larger);
            (-4..=4).map(move |offset| (larger, step(partner, offset)))
        })
        .collect();

    let lanes = pairs.len();
    let gates = sweep(pairs.into_iter(), &mut random);
    gates.assert_holds(lanes, "root partner search");
}

/// Equal operands from `-ln 2 - 2^16` ULP to `-ln 2 + 2^16` ULP: the cancellation the 6 October
/// review reported, with its 2094 ULP neighborhood.
#[test]
fn equal_operands_around_minus_ln2_hold_the_gates_on_every_isa() {
    let center = (-std::f32::consts::LN_2).to_bits() as i64;
    let pairs = (-65_536i64 * scale() as i64..=65_536 * scale() as i64).map(|offset| {
        let value = f32::from_bits((center + offset) as u32);
        (value, value)
    });

    let gates = sweep(pairs, &mut Random(0x973));
    gates.assert_holds(131_073, "equal operands");
}

/// Ordinary and extreme pairs: both signs, decades from `1e-12` to `1e4`, subnormals and
/// large gaps, where the f64 body alone is used.
#[test]
fn ordinary_pairs_hold_the_gates_on_every_isa() {
    let mut random = Random(0x974);

    let pairs: Vec<(f32, f32)> = (0..60_000 * scale())
        .map(|_| match random.next() % 4 {
            0 => (random.decade(-12.0, 4.0), random.decade(-12.0, 4.0)),
            1 => {
                let value = random.decade(-12.0, 2.0);
                (value, value * (1.0 + (random.unit() as f32 - 0.5) * 1.0e-3))
            }
            2 => (random.decade(-45.0, -30.0), random.decade(-2.0, 2.0)),
            _ => (random.decade(-1.0, 3.0), random.decade(-1.0, 3.0) - 200.0),
        })
        .collect();

    let lanes = pairs.len();
    let gates = sweep(pairs.into_iter(), &mut random);
    gates.assert_holds(lanes, "ordinary pairs");
}

/// For every negative f32 `larger` in `[-0.7, 0)` and the f32 nearest its root partner (and
/// two neighbors each way), the smallest `|result| / |larger|` found by the independent oracle.
/// Over all f32 pairs this is the bound the near-root repair is built for. Explicit evidence run:
/// `cargo test --release -p train-station-validation --lib logaddexp_sweeps::smallest_result
/// -- --ignored --nocapture`.
#[test]
#[ignore = "exhaustive search over every negative larger operand; explicit evidence run"]
#[allow(clippy::print_stdout)] // the evidence line of a `--nocapture` run
fn smallest_result_over_every_negative_larger_operand() {
    let threads = 24u32;
    let total = SEARCH_UPPER - SEARCH_LOWER + 1;
    let chunk = total.div_ceil(threads);

    let results: Vec<(f64, u32, u32, f64, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|index| {
                scope.spawn(move || {
                    let start = SEARCH_LOWER + index * chunk;
                    let end = (start + chunk).min(SEARCH_UPPER + 1);
                    let mut best = (f64::INFINITY, 0, 0, 0.0);
                    let mut screened = 0;

                    for bits in start..end {
                        let larger = f32::from_bits(bits);
                        let partner = root_partner(larger);
                        for offset in -2..=2 {
                            let other = step(partner, offset);
                            if other > larger {
                                continue;
                            }
                            let estimate = (f64::from(larger).exp_m1() + f64::from(other).exp())
                                .ln_1p()
                                .abs()
                                / f64::from(larger).abs();
                            if estimate > 1.0e-12 {
                                continue;
                            }
                            screened += 1;
                            let (value, _) = super::super::logaddexp_ref::logaddexp_certified(
                                f64::from(larger),
                                f64::from(other),
                            );
                            let ratio = value.abs() / f64::from(larger).abs();
                            if ratio < best.0 {
                                best = (ratio, bits, other.to_bits(), value);
                            }
                        }
                    }

                    (best.0, best.1, best.2, best.3, screened)
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    });

    let best = results
        .iter()
        .copied()
        .min_by(|left, right| left.0.total_cmp(&right.0))
        .unwrap();
    let screened: usize = results.iter().map(|row| row.4).sum();

    println!(
        "larger lanes {total}, candidates below 1e-12 {screened}, smallest |result|/|larger| {:e} at larger={:08x} other={:08x} result={:e}",
        best.0, best.1, best.2, best.3
    );

    assert!(best.0 > 1.0e-17 && best.0 < 1.5e-17, "{best:?}");
}

/// Dump random near-root and ordinary pairs with the scalar kernel's bits and the oracle's f64
/// value to `$TS97_AUDIT_OUT`, one `a b kernel oracle_f64_bits` line per pair, for
/// `evidence/ts97-logaddexp/audit.py` to check against 160-digit Decimal.
#[test]
#[ignore = "writes the Decimal audit input; explicit evidence run"]
fn dump_pairs_for_the_decimal_audit() {
    let Some(path) = std::env::var_os("TS97_AUDIT_OUT") else {
        return;
    };

    let mut random = Random(0x975);
    let span = u64::from(SEARCH_UPPER - SEARCH_LOWER);
    let mut left = Vec::new();
    let mut right = Vec::new();

    for _ in 0..20_000 * scale() {
        let larger = f32::from_bits(SEARCH_LOWER + (random.next() % span) as u32);
        left.push(larger);
        right.push(step(root_partner(larger), (random.next() % 9) as i32 - 4));
    }

    for _ in 0..5_000 * scale() {
        left.push(random.decade(-12.0, 4.0));
        right.push(random.decade(-12.0, 4.0));
    }

    let (_, runtime) = isas(Threading::CallerOnly).remove(0);
    let got = forward(&runtime, &left, &right);
    let truth = oracle_forward(&left, &right);
    let mut text = String::new();
    for lane in 0..left.len() {
        text.push_str(&format!(
            "{:08x} {:08x} {:08x} {:016x}\n",
            left[lane].to_bits(),
            right[lane].to_bits(),
            got[lane].to_bits(),
            truth[lane].to_bits()
        ));
    }

    std::fs::write(path, text).unwrap();
}
