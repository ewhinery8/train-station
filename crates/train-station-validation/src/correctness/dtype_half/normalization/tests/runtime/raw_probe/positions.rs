//! Matched input/seed row permutations preserve the independent affine cotangent.

use super::*;

fn reordered(mut scenario: Scenario, order: [usize; 4]) -> Scenario {
    let fixture = dense(&scenario);
    let mut bases = fixture.bases().to_vec();
    let source = &bases[0];

    bases[0] = StorageBase::typed(
        source.id(),
        source.dtype(),
        (
            source.shape().to_vec(),
            order
                .iter()
                .flat_map(|&row| source.bytes()[row * 8..row * 8 + 8].iter().copied())
                .collect(),
        ),
    );

    scenario.seed = order
        .iter()
        .flat_map(|&row| scenario.seed[row * 4..row * 4 + 4].iter().copied())
        .collect();
    scenario.fixture = Fixture::new(bases, fixture.tensors().to_vec());
    scenario.gradients = expected(&scenario, "layer_norm");

    scenario
}

#[test]
#[ignore = "requires assigned isolated candidate/reference workers and source-matched native shim"]
#[allow(clippy::print_stdout)]
fn n10_native_layer_norm_row_positions_expose_half_affine_accumulation_conflict() {
    let orders = [[0, 1, 2, 3], [3, 2, 1, 0], [1, 2, 3, 0], [0, 2, 1, 3]];
    let mut failures = Vec::new();
    let mut checked = 0;
    for threads in [1, 4] {
        for capability in ["default", "avx2"] {
            let settings = WorkerSettings::new(
                threads,
                MathMode::Strict,
                crate::worker::ProtocolLimits::DEFAULT,
            );

            let mut candidate = worker(WorkerRole::Candidate, settings, capability);
            let mut native = worker(WorkerRole::Reference, settings, capability);

            for brain in [false, true] {
                for suffix in ["rank_five", "expanded_rank_five"] {
                    let name = format!("half_{}_{suffix}", if brain { "bf16" } else { "f16" });
                    let mut canonical_affine = None;
                    let mut native_affine = Vec::new();
                    for order in orders {
                        let scenario = reordered(
                            scenarios("layer_norm", brain)
                                .into_iter()
                                .find(|scenario| scenario.name == name)
                                .unwrap(),
                            order,
                        );
                        let fixture = scenario.fixture.encode().unwrap();
                        let request = CaseRequest::new(
                            &name,
                            ("layer_norm", "1.0.0"),
                            (scenario.attributes.clone(), fixture.clone()),
                        )
                        .with_run_kind(RunKind::Vjp)
                        .with_seed(EncodedTensor::new(
                            scenario.output.shape().to_vec(),
                            scenario
                                .seed
                                .iter()
                                .flat_map(|value| value.to_le_bytes())
                                .collect(),
                        ));

                        let WorkerOutcome::Checked { grads: actual, .. } =
                            candidate.execute(&request).unwrap()
                        else {
                            panic!("candidate VJP");
                        };
                        let WorkerOutcome::Checked {
                            grads: reference, ..
                        } = native.execute(&request).unwrap()
                        else {
                            panic!("native VJP");
                        };

                        let candidate_statuses = statuses("layer_norm", &scenario, &actual);
                        let native_statuses = statuses("layer_norm", &scenario, &reference);

                        if candidate_statuses.iter().any(|&status| status != "pass") {
                            failures
                                .push(format!("{name} {order:?} candidate {candidate_statuses:?}"));
                        }

                        for (role, slots) in [("candidate", &actual), ("native", &reference)] {
                            if slots.len() != scenario.gradients.len()
                                || !slots
                                    .iter()
                                    .zip(&scenario.gradients)
                                    .all(|(slot, expected)| {
                                        matches!(slot, GradSlot::Defined(value)
                                        if value.shape() == expected.shape()
                                            && value.bytes().len() == expected.bytes().len())
                                    })
                            {
                                failures.push(format!("{name} {order:?} {role} storage shapes"));
                            }
                        }

                        let affine = scenario.gradients[1].bytes().to_vec();
                        if canonical_affine
                            .as_ref()
                            .is_some_and(|first| *first != affine)
                        {
                            failures
                                .push(format!("{name} {order:?} changed independent affine sum"));
                        }

                        canonical_affine = Some(affine);
                        native_affine.push(words(&reference)[1].clone());

                        let independent: Vec<_> = scenario
                            .gradients
                            .iter()
                            .cloned()
                            .map(GradSlot::Defined)
                            .collect();

                        println!(
                            "N10_NORM_POSITION scenario={name} order={order:?} threads={threads} native_capability={capability} fixture={fixture:02x?} attributes={:02x?} seed={:?} expected={:?} candidate={:?} native={:?} candidate_independent={candidate_statuses:?} native_independent={native_statuses:?}",
                            scenario.attributes,
                            scenario
                                .seed
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                            words(&independent),
                            words(&actual),
                            words(&reference),
                        );

                        checked += 1;
                    }

                    if !native_affine.iter().any(|form| *form != native_affine[0]) {
                        failures.push(format!("{name} threads{threads} {capability}: no native position counterexample"));
                    }
                }
            }

            candidate.shutdown().unwrap();
            native.shutdown().unwrap();
        }
    }

    assert_eq!(checked, 64);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
