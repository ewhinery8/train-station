//! B3f mechanism proofs use real independent workers and persist strict replay receipts.

use std::collections::BTreeSet;
use std::path::PathBuf;

use train_station::CpuThreading;

use super::super::frozen::{seed_fixture, staged, values_fixture, words};
use super::super::practical;
use super::lifecycle_tests;
use crate::Fixture;
use crate::worker::stages::Stage;
use crate::worker::{TimingScope, TimingTicket};

#[test]
fn memory_and_handoff_timing_admit_repeated_cold_calls_but_proofs_remain_single_call() {
    use crate::worker::RunKind;

    let requests = [
        super::super::lifecycle::memory((0, 0), (true, true), "memory").unwrap(),
        super::super::lifecycle::handoff(("workload-ingest", 16), 1, 1).unwrap(),
    ];

    for original in requests {
        let ticket = original.timing().unwrap();
        let stages = crate::worker::stages::StageSet::decode(
            original.fixture(),
            ticket,
            super::super::frozen::LIMITS,
        )
        .unwrap();
        stages.validate_request(&original).unwrap();

        let repeated = original.clone().with_timing(
            TimingTicket::new(TimingScope::ForwardCold, 3, ticket.workers()).with_tracking(0),
        );
        assert!(stages.validate_request(&repeated).is_err());
        assert!(
            stages
                .validate_request(&original.clone().with_timing(ticket.with_warmup(2)))
                .is_err()
        );

        let timed = repeated.with_run_kind(RunKind::Forward).with_timing(
            TimingTicket::new(TimingScope::ForwardCold, 3, ticket.workers())
                .with_warmup(2)
                .with_tracking(0),
        );
        stages.validate_request(&timed).unwrap();

        assert!(
            stages
                .validate_request(
                    &timed.with_timing(
                        TimingTicket::new(TimingScope::ForwardWarm, 3, ticket.workers())
                            .with_tracking(0),
                    )
                )
                .is_err()
        );
    }
}

#[test]
fn functional_item_six_frozen_cells_require_retained_warm_parent_only_lifecycles() {
    let mut ids = BTreeSet::new();

    for slabs in [false, true] {
        for count in [1, 8, 64] {
            let request = super::super::iteration::functional_request(slabs, count).unwrap();
            assert!(ids.insert(request.case_id().to_owned()));

            let ticket = request.timing().unwrap();
            let stages = crate::worker::stages::StageSet::decode(
                request.fixture(),
                ticket,
                super::super::frozen::LIMITS,
            )
            .unwrap();
            stages.validate_request(&request).unwrap();

            let malformed = request
                .clone()
                .with_timing(TimingTicket::new(TimingScope::ForwardCold, 2, 1).with_tracking(0));
            assert!(stages.validate_request(&malformed).is_err());
            assert_eq!(stages.stages()[0].inputs().tensors()[0].leaf_id(), None);
        }
    }

    assert_eq!(ids.len(), 6);
}

#[test]
fn functional_item_independent_oracle_rejects_wrong_seed_axis_and_implicit_slot() {
    use crate::worker::EncodedTensor;

    for slabs in [false, true] {
        for count in [1, 8, 64] {
            let request = super::super::iteration::functional_request(slabs, count).unwrap();
            let mut packet = vec![1i64, i64::from(slabs), i64::from(count), 512, 512, 0, 0];
            packet.resize(7 + 512 * 512, 0);

            for index in 0..count as usize {
                let bits = i64::from((index as f32 + 2.0).to_bits());
                if slabs {
                    for row in 0..512 {
                        packet[7 + row * 512 + index * 7] = bits;
                    }
                } else {
                    packet[7 + index * 4093] = bits;
                }
            }

            let validate = |packet: &[i64]| {
                let output = EncodedTensor::new(
                    vec![packet.len() as u64],
                    packet.iter().flat_map(|word| word.to_le_bytes()).collect(),
                );
                super::super::lifecycle_oracle::validate(&request, &[output])
            };
            validate(&packet).unwrap();

            for (offset, wrong) in [
                (5, 1),
                (7, i64::from(3.0f32.to_bits())),
                (8, i64::from(2.0f32.to_bits())),
            ] {
                let mut changed = packet.clone();
                changed[offset] = wrong;
                assert!(validate(&changed).is_err());
            }
        }
    }
}

#[test]
#[ignore = "requires FR_CANDIDATE, FR_NATIVE_WORKER and FR_PYTHON with the rebuilt native shim"]
fn functional_item_three_roles_complete_six_retained_requests_and_strictly_replay() {
    let requests: Vec<_> = [false, true]
        .into_iter()
        .flat_map(|slabs| {
            [1, 8, 64].into_iter().map(move |count| {
                super::super::iteration::functional_request(slabs, count).unwrap()
            })
        })
        .collect();

    lifecycle_tests::run(&requests, "b3-functional-item");
}

#[test]
#[ignore = "requires FR_CANDIDATE, FR_NATIVE_WORKER and FR_PYTHON with the rebuilt native shim"]
fn historical_graph_three_roles_complete_five_frozen_mechanisms_and_strictly_replay() {
    let mut requests = Vec::new();

    for recipe in [
        vec![6, 0],
        vec![6, 2],
        vec![8, 1, 1],
        vec![9, 0, 1],
        vec![9, 0, 2],
    ] {
        let fixture = super::super::frozen::literal_fixture(
            &[vec![2, 2], vec![2, 2]],
            ("f32", 0),
            |index, ordinal| (index as f64 + 1.0 + ordinal as f64) / 2.0,
        );

        requests.push(
            staged(
                (
                    format!(
                        "b3-historical-graph-{}-{}-{}",
                        recipe[0],
                        recipe[1],
                        recipe.get(2).copied().unwrap_or(0)
                    ),
                    "graph_probe",
                ),
                Stage::new(words(&recipe), fixture, None),
                (
                    CpuThreading::CallerOnly,
                    TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
                        .with_warmup(1)
                        .with_tracking(0),
                ),
            )
            .unwrap(),
        );
    }

    lifecycle_tests::run(&requests, "b3-historical-graph");
}

#[test]
fn practical_smokes_bind_each_frozen_mechanism_and_both_forward_lifecycles() {
    let requests = practical::smoke_requests().unwrap();
    assert_eq!(requests.len(), 28);

    for request in requests {
        let ticket = request.timing().unwrap();
        let stages = crate::worker::stages::StageSet::decode(
            request.fixture(),
            ticket,
            super::super::frozen::LIMITS,
        )
        .unwrap();
        stages.validate_request(&request).unwrap();

        let malformed = request
            .clone()
            .with_timing(TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(0));
        assert!(stages.validate_request(&malformed).is_err());
    }
}

#[test]
#[ignore = "requires FR_CANDIDATE, FR_NATIVE_WORKER and FR_PYTHON with the rebuilt native shim"]
fn practical_three_roles_complete_each_mechanism_and_strictly_replay() {
    lifecycle_tests::run(&practical::smoke_requests().unwrap(), "b3f-practical");
}

#[test]
#[ignore = "requires FR_CANDIDATE, FR_NATIVE_WORKER and FR_PYTHON with the rebuilt native shim"]
fn construction_three_roles_complete_owned_import_builder_and_fills_and_strictly_replay() {
    let mut requests = Vec::new();

    for mode in 0..=4 {
        for scope in [TimingScope::ForwardCold, TimingScope::ForwardWarm] {
            requests.push(crate::worker::construction_smoke_request(mode, 16, scope));
        }
    }

    lifecycle_tests::run(&requests, "b3f-construction");
}

#[test]
#[ignore = "requires FR_CANDIDATE, FR_NATIVE_WORKER and FR_PYTHON with the rebuilt native shim"]
fn fusion_binding_three_roles_complete_seeded_and_forward_controls_and_strictly_replay() {
    let mut requests = Vec::new();

    for fusion in [0, 1] {
        for scope in [
            TimingScope::ForwardCold,
            TimingScope::ForwardWarm,
            TimingScope::ForwardBackward,
        ] {
            let backward = scope == TimingScope::ForwardBackward;
            let ticket = TimingTicket::new(scope, 1, 1).with_tracking(u8::from(backward));

            requests.push(
                staged(
                    (
                        format!("b3f-fusion{fusion}-{}", scope.as_str()),
                        "graph_probe",
                    ),
                    Stage::new(
                        words(&[24, 1, 16, fusion]),
                        values_fixture(&[vec![16]], ("f32", u8::from(backward)), false),
                        backward.then(|| seed_fixture(&[16], "f32")),
                    ),
                    (CpuThreading::CallerOnly, ticket),
                )
                .unwrap(),
            );
        }
    }

    lifecycle_tests::run(&requests, "b3f-fusion");
}

#[test]
#[ignore = "requires three rebuilt role artifacts and FR_WORKLOAD_FIXTURES from the native-only exporter"]
fn warm_workload_three_roles_complete_twelve_prepared_families_and_strictly_replay() {
    let directory = PathBuf::from(
        std::env::var_os("FR_WORKLOAD_FIXTURES").expect("native-conditioned workload export"),
    );

    super::super::workloads::summary(&directory).unwrap();
    super::super::workloads::sources(&directory).unwrap();

    let manifest = std::fs::read_to_string(directory.join("requests.tsv")).unwrap();
    let mut kinds = BTreeSet::new();
    let mut requests = Vec::new();

    for line in manifest.lines().skip(1) {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 11);

        if matches!(fields[2], "Mlp" | "RmsProp" | "Adagrad")
            || !kinds.insert(fields[2].to_string())
        {
            continue;
        }

        let source = super::super::workloads::frame(&directory, &fields).unwrap();
        requests.push(
            staged(
                (format!("{}-prepared-warm", source.case_id()), "graph_probe"),
                Stage::new(
                    source.attributes().to_vec(),
                    Fixture::decode_with(source.fixture(), super::super::frozen::LIMITS).unwrap(),
                    None,
                ),
                (
                    CpuThreading::CallerOnly,
                    TimingTicket::new(TimingScope::ForwardWarm, 2, 1).with_tracking(0),
                ),
            )
            .unwrap(),
        );
    }

    assert_eq!(requests.len(), 12);
    lifecycle_tests::run(&requests, "b3f-warm-workloads");
}

#[test]
#[ignore = "requires FR_WORKLOAD_FIXTURES from the complete native-only conditioned exporter"]
fn package_d_conditioned_export_resolves_all_frozen_work_and_memory_cells() {
    let directory = PathBuf::from(
        std::env::var_os("FR_WORKLOAD_FIXTURES").expect("native-conditioned workload export"),
    );

    super::super::workloads::summary(&directory).unwrap();
    super::super::workloads::sources(&directory).unwrap();

    let mut census = super::super::census::Census::default();
    super::super::package_d::resolve(&directory, &mut census).unwrap();
    assert!(!census.unresolved.contains_key("workload-package-D"));

    let rows: Vec<_> = census
        .rows
        .values()
        .filter(|row| row.aliases.contains("workload-package-D"))
        .collect();

    assert_eq!(rows.len(), 142);
    assert_eq!(
        rows.iter()
            .filter(|row| row.case_id.contains("-memory-v1-"))
            .count(),
        42
    );
    assert!(rows.iter().all(|row| !row.completed));
}
