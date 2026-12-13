use train_station::{BackwardOptions, Tensor};

use crate::worker::{CaseRequest, TimingScope, TimingTicket};

fn request(fusion: u32) -> CaseRequest {
    CaseRequest::new(
        format!("workload-deferred-chain-fusion{fusion}-policy-proof"),
        ("graph_probe", "1.0.0"),
        (
            [24u32, 1, 16, fusion]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            vec![],
        ),
    )
    .with_timing(TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(1))
}

#[test]
fn immutable_chain_binding_preserves_seeded_rounding_under_both_fusion_policies() {
    for enabled in [false, true] {
        let request = request(u32::from(enabled));
        assert_eq!(super::fusion_policy(&request).unwrap(), Some(enabled));

        let runtime = super::runtime_for_request(&request, (false, None, None)).unwrap();
        runtime.enter(|| {
            runtime.with_dispatch_trace(256, || {
                let _record = train_station::enable_grad();
                let values: Vec<_> = (0..16).map(|index| (index as f32 - 8.0) / 8.0).collect();
                let seed: Vec<_> = (0..16)
                    .map(|index| ((index % 7) as f32 - 3.0) / 8.0)
                    .collect();

                let input = Tensor::from_slice(&values)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();

                let mut output = input.clone();
                let mut expected = values;
                for stage in 0..16 {
                    output = if stage % 2 == 0 {
                        for value in &mut expected {
                            *value += 1.0 / 64.0;
                        }
                        output.add_scalar(1.0 / 64.0).unwrap()
                    } else {
                        for value in &mut expected {
                            *value *= 63.0 / 64.0;
                        }
                        output.mul_scalar(63.0 / 64.0).unwrap()
                    };
                }

                assert_eq!(
                    output
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>(),
                    expected.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                );

                let interpreted = runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "interpreted_tile");

                // Automatic capture deliberately declines this frozen tiny input.
                assert!(!interpreted);
                output
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(Tensor::from_slice(&seed).unwrap())
                            .with_retain(false),
                    )
                    .unwrap();

                let mut expected = seed;
                for _ in 0..8 {
                    for value in &mut expected {
                        *value *= 63.0 / 64.0;
                    }
                }

                assert_eq!(
                    input
                        .grad()
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>(),
                    expected.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                );
            })
        });
    }
    assert!(super::fusion_policy(&request(2)).is_err());
}

#[test]
fn tuning_fixture_arms_share_an_explicit_policy_without_online_replay() {
    let mut policies = Vec::new();
    for force in ["arm-tuning-control", "arm-tuning-existing"] {
        let runtime =
            super::runtime_for_force(1, Some(&crate::worker::ForcePath::new(force, "1.0.0")))
                .unwrap();
        let policy = runtime.tuning_policy();
        assert_eq!(policy.mode(), train_station::runtime::TuningMode::Explicit);
        assert_eq!(policy.gate_issued_bytes(), 1);
        assert_eq!(policy.gate_flops(), 1);
        policies.push(policy);
    }

    assert_eq!(policies[0], policies[1]);
}

#[test]
fn rotating_slot_budget_is_bound_to_the_immutable_request() {
    let request = CaseRequest::new(
        "rotating-budget",
        ("graph_probe", "1.0.0"),
        (
            [32u32, 1, 0, 0, 16, 6, 1 << 30]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            vec![],
        ),
    )
    .with_timing(TimingTicket::new(TimingScope::ForwardWarm, 1, 1).with_tracking(0));

    let policy = super::rotating_policy(&request).unwrap().unwrap();
    assert_eq!(policy.backing_limit(), 1 << 30);
    assert_eq!(policy.cache_limit(), 64 << 20);

    let runtime = super::runtime_for_request(&request, (false, None, None)).unwrap();
    assert_eq!(runtime.memory_policy(), policy);
}
