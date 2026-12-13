//! Load-bearing interval containment and planted-fault checks for new training families.
#![allow(clippy::print_stdout)]
use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

use super::super::OracleStatus;
use super::super::training_bounds::{evaluate, forward, gradients};
use super::super::training_interval::Interval;
use crate::contract::{AttentionWords, CrossEntropyWords, NormalizationWords};
use crate::worker::{CandidateCall, CandidateRegistry};

fn runtime() -> Runtime {
    Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(1)
                .with_threading(CpuThreading::CallerOnly),
        )
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn outward_operations_retain_exact_points_and_widen_nonrepresentable_or_tiny_residuals() {
    let exact = Interval::point(1.0).add(Interval::point(2.0));
    assert_eq!((exact.lo, exact.hi), (3.0, 3.0));

    let half_ulp = Interval::point(1.0).add(Interval::point(f64::from_bits(970u64 << 52)));
    assert_eq!((half_ulp.lo, half_ulp.hi), (1.0, 1.0f64.next_up()));

    let third = Interval::point(1.0).div(Interval::point(3.0));
    assert_eq!(
        (third.lo.to_bits(), third.hi.to_bits()),
        (0x3fd5_5555_5555_5555, 0x3fd5_5555_5555_5556)
    );

    let root = Interval::point(2.0).sqrt();
    assert_eq!(
        (root.lo.to_bits(), root.hi.to_bits()),
        (0x3ff6_a09e_667f_3bcc, 0x3ff6_a09e_667f_3bcd)
    );

    let tiny = Interval::point(f64::from_bits(1)).mul(Interval::point(0.5));
    assert!(tiny.lo < 0.0 && tiny.hi > 0.0);

    let logarithm = Interval::point(2.0).log();
    let rounded = f64::from_bits(0x3fe6_2e42_fefa_39ef);
    assert!(logarithm.lo <= rounded && logarithm.hi >= rounded.next_up());

    assert_eq!(Interval::point(1.0).log().lo, 0.0);
    assert_eq!(Interval::point(0.0).exp().lo, 1.0);
    assert!(Interval::point(-104.0).exp().hi <= f64::from(f32::from_bits(2)));
}

fn check(
    family: &str,
    attributes: &[u8],
    (values, shapes, track): (Vec<Vec<f32>>, Vec<Vec<usize>>, &[bool]),
) {
    let inputs: Vec<_> = values
        .iter()
        .zip(&shapes)
        .enumerate()
        .map(|(slot, (values, shape))| {
            let input = if family.strip_suffix("_primitives").unwrap_or(family) == "cross_entropy"
                && slot == 1
            {
                Tensor::from_iter(values.iter().map(|&value| value as i64), shape).unwrap()
            } else {
                Tensor::from_iter(values.iter().copied(), shape).unwrap()
            };

            if track[slot] {
                input.requires_grad(true).unwrap()
            } else {
                input
            }
        })
        .collect();

    let output = CandidateRegistry::seed()
        .unwrap()
        .invoke(CandidateCall {
            name: family,
            version: "1.0.0",
            attributes,
            inputs: &inputs,
        })
        .unwrap()
        .remove(0);

    let output = if let Some(prepared) =
        crate::contract::PreparedTrainingPrimitives::new(family, attributes, &inputs).unwrap()
    {
        let prepared_output = prepared.apply(&inputs).unwrap().remove(0);
        assert!(
            output
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .eq(prepared_output
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())),
            "prepared constants must preserve source graph bits"
        );
        prepared_output
    } else {
        output
    };

    let actual = output.to_vec::<f32>().unwrap();
    let case = (family, values.as_slice(), shapes.as_slice(), attributes);
    let bounds = evaluate(case, None).unwrap();
    let width = bounds
        .output
        .iter()
        .map(|bound| bound.hi - bound.lo)
        .filter(|value| value.is_finite())
        .fold(0.0f64, f64::max);

    assert_eq!(
        forward(case, (&actual, None)).status(),
        OracleStatus::Pass,
        "{family}"
    );

    let forward_fault = fault_lane(&actual, &bounds.output);
    if let Some((lane, value)) = forward_fault {
        let mut fault = actual.clone();
        fault[lane] = value;
        assert_eq!(
            forward(case, (&fault, None)).status(),
            OracleStatus::Fail,
            "{family} planted forward fault"
        );
    }

    let seed: Vec<_> = (0..output.numel())
        .map(|index| ((index % 7) as f32 - 3.0) * 0.125)
        .collect();

    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(Tensor::from_iter(seed.iter().copied(), output.shape()).unwrap())
                .with_retain(false),
        )
        .unwrap();

    let actual_gradients: Vec<_> = inputs
        .iter()
        .map(|input| {
            input
                .grad()
                .map(|gradient| gradient.to_vec::<f32>().unwrap())
        })
        .collect();

    assert_eq!(
        gradients(case, (&seed, &actual_gradients, track)).status(),
        OracleStatus::Pass,
        "{family} VJP"
    );

    let gradient_bounds = evaluate(case, Some(&seed)).unwrap();
    let mut faults = 0;
    let mut gradient_empty = 0;
    let mut gradient_nonfinite = 0;

    for (slot, actual) in actual_gradients.iter().enumerate() {
        if let Some(actual) = actual {
            if let Some((lane, value)) = fault_lane(actual, &gradient_bounds.gradients[slot]) {
                let mut fault = actual_gradients.clone();
                fault[slot].as_mut().unwrap()[lane] = value;
                assert_eq!(
                    gradients(case, (&seed, &fault, track)).status(),
                    OracleStatus::Fail,
                    "{family} planted VJP slot{slot}"
                );
                faults += 1;
            } else if actual.is_empty() {
                gradient_empty += 1;
            } else {
                gradient_nonfinite += 1;
            }
        }
    }

    let forward_fault_state = if forward_fault.is_some() {
        "executed"
    } else if actual.is_empty() {
        "empty"
    } else {
        "no_finite_lane"
    };

    println!(
        "training-interval family={family} forward={} gradient_slots={} planted={} forward_fault={forward_fault_state} gradient_empty={gradient_empty} gradient_no_finite_lane={gradient_nonfinite} maximum_forward_diameter={width:e}",
        actual.len(),
        actual_gradients
            .iter()
            .filter(|slot| slot.is_some())
            .count(),
        faults + usize::from(forward_fault.is_some())
    );
}

fn fault_lane(actual: &[f32], bounds: &[Interval]) -> Option<(usize, f32)> {
    let lane = actual.iter().position(|value| value.is_finite())?;
    let bound = bounds[lane];
    assert!(bound.lo.is_finite() && bound.hi.is_finite());

    let proposed = (bound.hi + (bound.hi - bound.lo).abs().max(0.125)) as f32;
    let value = if f64::from(proposed) > bound.hi {
        proposed
    } else {
        (bound.hi as f32).next_up()
    };

    assert!(
        f64::from(value) > bound.hi,
        "planted word must be outside the actual lane enclosure"
    );

    Some((lane, value))
}

#[test]
fn independent_bounds_reject_faults_in_actual_normalization_and_loss_outputs_and_vjps() {
    runtime().enter(|| {
        let values = vec![
            vec![1.0, 3.0, 2.0, 6.0],
            vec![0.75, -1.25],
            vec![0.125, -0.25],
        ];
        let shapes = vec![vec![2, 2], vec![2], vec![2]];
        check(
            "layer_norm",
            &NormalizationWords([1, 3, 1e-5f64.to_bits()]).encode(),
            (values, shapes, &[true; 3]),
        );
        check(
            "rms_norm",
            &NormalizationWords([1, 1, 1e-5f64.to_bits()]).encode(),
            (
                vec![vec![1.0, 3.0, 2.0, 6.0], vec![0.75, -1.25]],
                vec![vec![2, 2], vec![2]],
                &[true; 2],
            ),
        );

        let logits = (0..21)
            .map(|index| ((index * 7 % 31) as f32 - 15.0) * 0.0625)
            .collect();
        check(
            "cross_entropy",
            &CrossEntropyWords([1, (-100i64) as u64, 0.2f64.to_bits()]).encode(),
            (
                vec![logits, vec![0.0, -100.0, 3.0]],
                vec![vec![3, 7], vec![3]],
                &[true, false],
            ),
        );
    });
}

#[test]
fn sparse_large_offset_and_point_interval_contract_are_visible_without_a_ulp_budget() {
    runtime().enter(|| {
        let mut sparse = vec![1e8f32; 10_000];
        sparse[9_999] += 8.0;

        check(
            "layer_norm",
            &NormalizationWords([1, 0, 1e-5f64.to_bits()]).encode(),
            (vec![sparse], vec![vec![1, 10_000]], &[true]),
        );

        let values = vec![vec![-1.0f32, 1.0]];
        let shapes = vec![vec![2]];
        let attributes = NormalizationWords([1, 0, 0.0f64.to_bits()]).encode();
        let case = (
            "layer_norm",
            values.as_slice(),
            shapes.as_slice(),
            attributes.as_slice(),
        );
        let bounds = evaluate(case, None).unwrap();
        assert!(bounds.output.iter().all(|bound| bound.lo == bound.hi));
        assert_eq!(
            forward(case, (&[-1.0f32.next_down(), 1.0], None)).status(),
            OracleStatus::Fail
        );
    });
}

#[test]
fn attention_interval_gate_covers_all_seeded_slots_and_rejects_each_planted_fault() {
    runtime().enter(|| {
        let shapes: Vec<Vec<usize>> = vec![vec![3, 5], vec![7, 5], vec![7, 4], vec![1, 7]];
        let values = shapes
            .iter()
            .enumerate()
            .map(|(slot, shape)| {
                (0..shape.iter().product())
                    .map(|index| ((index * (slot + 3) % 17) as f32 - 8.0) * 0.0625)
                    .collect()
            })
            .collect();

        check(
            "scaled_dot_product_attention",
            &AttentionWords([2, 2, 0.5f64.to_bits()]).encode(),
            (values, shapes, &[true; 4]),
        );
    });
}

#[test]
fn nonfinite_inputs_and_finite_publication_overflow_have_independent_class_gates() {
    let uncertain = Interval { lo: 0.0, hi: 1.0 }.mul(Interval::point(f64::INFINITY));
    assert_eq!(
        (uncertain.lo, uncertain.hi),
        (f64::NEG_INFINITY, f64::INFINITY)
    );

    let negative = Interval { lo: -2.0, hi: -1.0 }.mul(Interval::point(f64::INFINITY));
    assert_eq!(
        (negative.lo, negative.hi),
        (f64::NEG_INFINITY, f64::NEG_INFINITY)
    );

    let reciprocal = Interval::point(1.0).div(Interval::point(f64::INFINITY));
    assert_eq!((reciprocal.lo, reciprocal.hi), (0.0, 0.0));

    runtime().enter(|| {
        check(
            "rms_norm",
            &NormalizationWords([1, 0, 0.0f64.to_bits()]).encode(),
            (vec![vec![1.0, f32::INFINITY]], vec![vec![1, 2]], &[true]),
        );

        for family in ["layer_norm", "rms_norm"] {
            for constant in [0.0, 1.0] {
                check(
                    family,
                    &NormalizationWords([1, 0, 0.0f64.to_bits()]).encode(),
                    (vec![vec![constant; 3]], vec![vec![1, 3]], &[true]),
                );
            }

            for exceptional in [f32::INFINITY, f32::NAN] {
                check(
                    family,
                    &NormalizationWords([1, 1, 1e-5f64.to_bits()]).encode(),
                    (
                        vec![vec![-0.9375, -0.5, -0.0625], vec![exceptional, 1.0, 1.0]],
                        vec![vec![1, 3], vec![3]],
                        &[true, true],
                    ),
                );
            }
        }

        for exceptional in [f32::NEG_INFINITY, f32::NAN] {
            check(
                "layer_norm",
                &NormalizationWords([1, 2, 1e-5f64.to_bits()]).encode(),
                (
                    vec![vec![-0.9375, -0.5, -0.0625], vec![exceptional, 0.0, 0.0]],
                    vec![vec![1, 3], vec![3]],
                    &[true, true],
                ),
            );
        }

        let values = vec![vec![0.0f32, 0.0, 0.0, 1.0], vec![f32::MAX; 4]];
        let shapes = vec![vec![4], vec![4]];
        let attributes = NormalizationWords([1, 1, 0.0f64.to_bits()]).encode();
        let input = Tensor::from_iter(values[0].iter().copied(), &shapes[0]).unwrap();
        let weight = Tensor::from_iter(values[1].iter().copied(), &shapes[1]).unwrap();

        let actual = input
            .layer_norm_eps(&[4], Some(&weight), None, 0.0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        assert_eq!(actual[3], f32::INFINITY);
        assert_eq!(
            forward(
                ("layer_norm", &values, &shapes, &attributes),
                (&actual, None)
            )
            .status(),
            OracleStatus::Pass
        );

        let values = vec![vec![1.0f32; 6], vec![1.0f32; 2]];
        let shapes = vec![vec![3, 2], vec![2]];
        let input = Tensor::from_iter(values[0].iter().copied(), &shapes[0]).unwrap();
        let weight = Tensor::from_iter(values[1].iter().copied(), &shapes[1])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = input.rms_norm_eps(&[2], Some(&weight), 0.0).unwrap();
        let seed = vec![f32::MAX; 6];
        output
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::from_iter(seed.iter().copied(), &[3, 2]).unwrap())
                    .with_retain(false),
            )
            .unwrap();

        let actual = weight.grad().unwrap().to_vec::<f32>().unwrap();
        assert_eq!(actual, [f32::INFINITY; 2]);
        assert_eq!(
            gradients(
                ("rms_norm", &values, &shapes, &attributes),
                (&seed, &[None, Some(actual)], &[false, true])
            )
            .status(),
            OracleStatus::Pass
        );
    });
}

#[test]
fn ordinary_primitive_graph_bounds_check_actual_source_and_seeded_slots() {
    runtime().enter(|| {
        check(
            "layer_norm_primitives",
            &NormalizationWords([1, 3, 1e-5f64.to_bits()]).encode(),
            (
                vec![
                    vec![1.0, 3.0, 2.0, 6.0],
                    vec![0.75, -1.25],
                    vec![0.125, -0.25],
                ],
                vec![vec![2, 2], vec![2], vec![2]],
                &[true; 3],
            ),
        );
        check(
            "rms_norm_primitives",
            &NormalizationWords([1, 1, 1e-5f64.to_bits()]).encode(),
            (
                vec![vec![1.0, 3.0, 2.0, 6.0], vec![0.75, -1.25]],
                vec![vec![2, 2], vec![2]],
                &[true; 2],
            ),
        );

        for smoothing in [0.0f64, 0.2] {
            let logits = (0..21)
                .map(|index| ((index * 7 % 31) as f32 - 15.0) * 0.0625)
                .collect();

            check(
                "cross_entropy_primitives",
                &CrossEntropyWords([1, (-100i64) as u64, smoothing.to_bits()]).encode(),
                (
                    vec![logits, vec![0.0, 2.0, 3.0]],
                    vec![vec![3, 7], vec![3]],
                    &[true, false],
                ),
            );
        }

        let shapes: Vec<Vec<usize>> = vec![vec![3, 5], vec![7, 5], vec![7, 4], vec![1, 7]];
        let values = shapes
            .iter()
            .enumerate()
            .map(|(slot, shape)| {
                (0..shape.iter().product())
                    .map(|index| ((index * (slot + 3) % 17) as f32 - 8.0) * 0.0625)
                    .collect()
            })
            .collect();

        check(
            "scaled_dot_product_attention_primitives",
            &AttentionWords([2, 2, 0.5f64.to_bits()]).encode(),
            (values, shapes, &[true; 4]),
        );
    });
}
