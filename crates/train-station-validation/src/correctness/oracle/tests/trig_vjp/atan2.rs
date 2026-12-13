//! Seeded `atan2` partials: the two-operand VJP gate and its worker-team bit identity.

#[cfg(feature = "parallel")]
use train_station::BuiltinCpuProvider;
#[cfg(feature = "parallel")]
use train_station::runtime::CpuFeatures;
use train_station::{BackwardOptions, Runtime, Tensor};

use super::GRID_SEEDS;
use crate::correctness::oracle::score::ELEMENTWISE_VJP_MAX_ULP;
#[cfg(feature = "parallel")]
use crate::correctness::oracle::tests::test_support::runtime_with;
use crate::correctness::oracle::tests::test_support::{Random, Threading, isas, same_bits};
use crate::correctness::oracle::{
    OracleStatus, SignedZeroRule, evaluate_vjp, score_vjp, ulp_distance,
};

fn atan2_gradients(runtime: &Runtime, pairs: &[[f32; 3]]) -> [Vec<f32>; 2] {
    let column = |index: usize| -> Vec<f32> { pairs.iter().map(|row| row[index]).collect() };

    runtime.enter(|| {
        let ordinate = Tensor::from_slice(&column(1))
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let abscissa = Tensor::from_slice(&column(2))
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let seed = Tensor::from_slice(&column(0)).unwrap();
        ordinate
            .atan2(&abscissa)
            .unwrap()
            .backward_with(BackwardOptions::new().with_seed(seed))
            .unwrap();

        [
            ordinate.grad().unwrap().to_vec::<f32>().unwrap(),
            abscissa.grad().unwrap().to_vec::<f32>().unwrap(),
        ]
    })
}

/// `[seed, y, x]` rows: random decades (wide path included), near-equal operands, the
/// extreme-ratio quotients next to the compensated path's floor, and nonunit seeds.
fn atan2_pairs(count: usize) -> Vec<[f32; 3]> {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut rows = Vec::with_capacity(count);

    while rows.len() < count {
        let (ordinate, abscissa) = match random.next() % 4 {
            0 => {
                let ordinate = random.decade(-20.0, 20.0);
                let jitter = 1.0 + (random.unit() as f32 - 0.5) * 1.0e-3;
                (ordinate, ordinate * jitter)
            }
            1 => {
                let large = random.decade(-3.0, 18.0);
                let small = random.decade(-44.0, -1.0);
                if random.next() & 1 == 1 {
                    (large, small)
                } else {
                    (small, large)
                }
            }
            _ => (random.decade(-20.0, 20.0), random.decade(-20.0, 20.0)),
        };

        let seed = match random.next() % 5 {
            0 => 1.0,
            1 => random.decade(-1.0, 0.0),
            2 => random.decade(0.0, 3.0),
            3 => random.decade(-30.0, 30.0),
            _ => 2.0,
        };

        rows.push([seed, ordinate, abscissa]);
    }
    rows
}

fn atan2_edge_pairs() -> Vec<[f32; 3]> {
    let values = [
        0.0,
        -0.0,
        1.0,
        0.5,
        3.0e38,
        1.0e20,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NAN,
    ];

    let mut signed: Vec<f32> = values.to_vec();
    signed.extend(values.iter().map(|value| -value));
    let mut rows = Vec::new();

    for seed in GRID_SEEDS {
        for ordinate in &signed {
            for abscissa in &signed {
                rows.push([seed, *ordinate, *abscissa]);
            }
        }
    }

    rows.push([
        f32::from_bits(0xbcaf_6580),
        f32::from_bits(0x4838_3dbb),
        f32::from_bits(0x45e6_60cc),
    ]);

    rows
}

/// ATen's `atan2_backward` in f32 for a NaN, an infinite or an origin lane: `(seed * numerator) *
/// recip` with `recip = 1 / (x * x + y * y)` and a zero denominator masked to a zero reciprocal
/// (a signed zero at the origin and for the slot an infinite operand leaves finite, NaN for the
/// other slot and for a NaN operand).
fn aten_singular_partial(seed: f32, ordinate: f32, abscissa: f32, slot: usize) -> f32 {
    let denominator = abscissa * abscissa + ordinate * ordinate;
    let reciprocal = if denominator == 0.0 {
        0.0
    } else {
        1.0 / denominator
    };
    let numerator = if slot == 0 { abscissa } else { -ordinate };
    seed * numerator * reciprocal
}

/// Both partials: class and zero sign per lane, then the batch gate on finite oracle lanes.
fn assert_atan2_gate(pairs: &[[f32; 3]], got: &[Vec<f32>; 2]) -> u32 {
    let column = |index: usize| -> Vec<f32> { pairs.iter().map(|row| row[index]).collect() };
    let (seeds, ordinates, abscissas) = (column(0), column(1), column(2));
    let shapes = [vec![pairs.len()], vec![pairs.len()]];

    let truth = evaluate_vjp(
        "atan2",
        &[ordinates.clone(), abscissas.clone()],
        &shapes,
        &seeds,
        &[],
    )
    .expect("atan2 oracle");

    let mut worst = 0;
    let mut kept = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for lane in 0..pairs.len() {
        let singular = !ordinates[lane].is_finite()
            || !abscissas[lane].is_finite()
            || (ordinates[lane] == 0.0 && abscissas[lane] == 0.0);

        for slot in 0..2 {
            let expected = if singular {
                aten_singular_partial(seeds[lane], ordinates[lane], abscissas[lane], slot)
            } else {
                truth[slot][lane] as f32
            };

            // The oracle's broadcast sum starts at `+0`, so zero signs are checked below.
            let distance = ulp_distance(got[slot][lane], expected, SignedZeroRule::Ignore);

            assert!(
                distance.is_some_and(|ulp| ulp <= ELEMENTWISE_VJP_MAX_ULP),
                "atan2 slot {slot} seed={:08x} y={:08x} x={:08x} got={:08x} expect={:08x} ulp={distance:?}",
                seeds[lane].to_bits(),
                ordinates[lane].to_bits(),
                abscissas[lane].to_bits(),
                got[slot][lane].to_bits(),
                expected.to_bits(),
            );

            worst = worst.max(distance.unwrap_or(0));

            if expected == 0.0 {
                let numerator = if slot == 0 {
                    abscissas[lane]
                } else {
                    -ordinates[lane]
                };
                let negative = seeds[lane].is_sign_negative() != numerator.is_sign_negative();

                assert_eq!(
                    got[slot][lane].is_sign_negative(),
                    negative,
                    "atan2 slot {slot} zero sign seed={:08x} y={:08x} x={:08x}",
                    seeds[lane].to_bits(),
                    ordinates[lane].to_bits(),
                    abscissas[lane].to_bits(),
                );
            }
        }

        if !singular && truth[0][lane].is_finite() && truth[1][lane].is_finite() {
            kept.0.push(ordinates[lane]);
            kept.1.push(abscissas[lane]);
            kept.2.push(seeds[lane]);
            kept.3.push(got[0][lane]);
            kept.4.push(got[1][lane]);
        }
    }

    let shape = vec![kept.0.len()];
    let report = score_vjp(
        "atan2",
        &[kept.0, kept.1],
        &[shape.clone(), shape],
        &[],
        &kept.2,
        &[Some(kept.3), Some(kept.4)],
        &[true, true],
    );
    assert_eq!(report.status(), OracleStatus::Pass, "atan2");

    worst
}

/// The ternary `atan2` partials split like the unary ones: slots 0, one grain, and the last.
#[cfg(feature = "parallel")]
#[test]
fn team_split_atan2_matches_the_caller_bits() {
    use train_station::kernel::DispatchMode;

    let mut pairs = atan2_pairs(4096 * 4);
    let last = pairs.len() - 1;
    pairs[0] = [2.0, 3.0e38, 3.0e38];
    pairs[4096] = [1.0e10, 1.0e-30, 2.0];
    pairs[last] = [
        -3.0,
        f32::from_bits(0x4838_3dbb),
        f32::from_bits(0x45e6_60cc),
    ];

    let team = Runtime::builder()
        .dispatch_trace_limit(16)
        .dispatch_mode(DispatchMode::force_schedule(
            ("atan2_cpu_avx2", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let got = atan2_gradients(&team, &pairs);
    let caller = atan2_gradients(&runtime_with(CpuFeatures::detect()), &pairs);

    for slot in 0..2 {
        for lane in 0..pairs.len() {
            assert!(
                same_bits(got[slot][lane], caller[slot][lane]),
                "atan2 team {slot}/{lane}"
            );
        }
    }

    let workers = team
        .selected_paths()
        .iter()
        .map(|path| path.workers())
        .max();

    assert_eq!(workers, Some(2), "atan2 did not run on a two-worker team");
}

#[test]
fn atan2_seeded_partials_hold_two_ulp_on_every_isa() {
    let mut pairs = atan2_edge_pairs();
    pairs.extend(atan2_pairs(1 << 20));
    let mut reference: Option<[Vec<f32>; 2]> = None;

    for (label, runtime) in isas(Threading::Default) {
        let got = atan2_gradients(&runtime, &pairs);

        match &reference {
            None => {
                assert_atan2_gate(&pairs, &got);
                reference = Some(got);
            }
            Some(scalar) => {
                for slot in 0..2 {
                    for lane in 0..pairs.len() {
                        assert!(
                            same_bits(got[slot][lane], scalar[slot][lane]),
                            "atan2 {label} slot {slot} lane {lane} {:08x?}",
                            pairs[lane].map(f32::to_bits),
                        );
                    }
                }
            }
        }
    }
}
