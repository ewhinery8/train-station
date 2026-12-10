//! Candidate-only completed lifecycle clocks using the existing paired collector.

use std::path::PathBuf;

use train_station_validation::worker::{
    CaseRequest, IsolatedWorker, TimingScope, TimingTicket, WorkerOutcome, WorkerRole,
};

use crate::common::leaf_lifecycle;

use super::{candidate_path, spawn, timing};

fn panel() -> Vec<(String, CaseRequest)> {
    use TimingScope::{ForwardCold, ForwardWarm};

    let rows = [
        ("warm", 1, 0, 0, 1, ForwardWarm),
        ("warm", 17, 0, 0, 4, ForwardWarm),
        ("warm", 65537, 0, 0, 1, ForwardWarm),
        ("warm", 65537, 1, 0, 4, ForwardWarm),
        ("warm", 65537, 2, 0, 1, ForwardWarm),
        ("unwind", 17, 3, 0, 1, ForwardWarm),
        ("unwind", 17, 4, 0, 4, ForwardWarm),
        ("refusal", 17, 5, 0, 1, ForwardWarm),
        ("refusal", 17, 6, 0, 4, ForwardWarm),
        ("refusal", 17, 7, 0, 1, ForwardWarm),
        ("absent", 17, 1, 1, 1, ForwardWarm),
        ("zero", 17, 1, 2, 4, ForwardWarm),
        ("reset", 17, 1, 3, 1, ForwardWarm),
        ("empty", 0, 0, 0, 1, ForwardWarm),
        ("cold", 17, 0, 0, 1, ForwardCold),
        ("cold", 65537, 1, 0, 4, ForwardCold),
        ("cold", 17, 2, 0, 1, ForwardCold),
        ("churn-small", 17, 1, 0, 1, ForwardWarm),
        ("churn-large", 65537, 1, 0, 4, ForwardWarm),
        ("churn-small", 17, 1, 0, 4, ForwardWarm),
        ("churn-large", 65537, 1, 0, 1, ForwardWarm),
    ];

    rows.into_iter()
        .map(|(phase, length, mode, state, workers, scope)| {
            let request = leaf_lifecycle::timed(
                &leaf_lifecycle::request(length, mode, state),
                scope,
                workers,
            );
            (
                format!("{phase}-{}-workers{workers}", request.case_id()),
                request,
            )
        })
        .collect()
}

fn observe(worker: &mut IsolatedWorker, request: &CaseRequest) -> (Vec<u8>, u32) {
    let (mut outputs, paths) = match worker.execute(request).unwrap() {
        WorkerOutcome::Checked {
            outputs,
            grads,
            paths,
        } if grads.is_empty() => (outputs, paths),
        other => panic!("leaf lifecycle did not produce checked values: {other:?}"),
    };

    assert_eq!(outputs.len(), 1);
    let admitted = paths.iter().map(|path| path.workers()).max().unwrap_or(0);

    (outputs.remove(0).bytes().to_vec(), admitted)
}

#[test]
fn lifecycle_frozen_panel_keeps_literal_inputs_and_exact_states() {
    let panel = panel();
    assert_eq!(panel.len(), 21);

    for (_, request) in panel {
        let fixture = train_station_validation::Fixture::decode(request.fixture()).unwrap();
        let length = fixture.bases()[0].shape()[0];

        for (input, base) in fixture.bases().iter().enumerate() {
            assert_eq!(
                base.bytes(),
                leaf_lifecycle::bytes(&leaf_lifecycle::values(length, input))
            );
        }

        let words: Vec<_> = request
            .attributes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(
            leaf_lifecycle::expected(length, words[1], words[2]).len(),
            (6 * length + 7) * 4
        );
    }
}

#[test]
#[ignore = "optimized candidate correctness; run before isolated lifecycle timing"]
fn lifecycle_release_panel_reproduces_exact_states_and_rejects_unprepared_worker() {
    let old =
        PathBuf::from(std::env::var_os("TS98_LIFECYCLE_UNPREPARED").expect("unprepared worker"));

    {
        let mut worker = spawn(&candidate_path(), WorkerRole::Candidate, 1);
        let mut maximum_admitted = 0;

        for length in [0, 1, 17, 65537] {
            for mode in 0..8 {
                for state in 0..4 {
                    let request = leaf_lifecycle::request(length, mode, state);
                    let (actual, admitted) = observe(&mut worker, &request);
                    assert_eq!(actual, leaf_lifecycle::expected(length, mode, state));
                    maximum_admitted = maximum_admitted.max(admitted);
                }
            }
        }

        worker.shutdown().unwrap();
        println!(
            "lifecycle_release_verified_paths\tordinary_auto_runtime=true\tmaximum_admitted={maximum_admitted}"
        );
    }

    let mut old = spawn(&old, WorkerRole::Candidate, 1);
    for scope in [TimingScope::ForwardCold, TimingScope::ForwardWarm] {
        let request = leaf_lifecycle::timed(&leaf_lifecycle::request(17, 1, 0), scope, 1);
        let outcome = old.execute(&request).unwrap();
        assert!(matches!(outcome, WorkerOutcome::Failure { .. }));
        println!("lifecycle_initial_unsupported\t{scope:?}\t{outcome:?}");
    }

    old.shutdown().unwrap();
    println!("lifecycle_release_cells\t128\tordinary_auto_runtime=true");
}

#[test]
#[ignore = "five fresh-process candidate-only paired rounds; run alone after correctness"]
fn lifecycle_paired_prepared_baseline_and_initial_controls() {
    let prepared = PathBuf::from(
        std::env::var_os("TS98_LIFECYCLE_PREPARED").expect("pre-H7 prepared baseline"),
    );
    let initial =
        PathBuf::from(std::env::var_os("TS98_LIFECYCLE_INITIAL").expect("task-initial controls"));

    let mut pairs = 0;
    for round in 0..5 {
        let mut current = spawn(&candidate_path(), WorkerRole::Candidate, 4);
        let mut previous = spawn(&prepared, WorkerRole::Candidate, 4);
        let mut initial = spawn(&initial, WorkerRole::Candidate, 4);

        for (name, request) in panel() {
            let (before, after) = if round % 2 == 0 {
                (
                    timing::elapsed(&mut previous, &request),
                    timing::elapsed(&mut current, &request),
                )
            } else {
                let after = timing::elapsed(&mut current, &request);
                (timing::elapsed(&mut previous, &request), after)
            };
            println!("lifecycle_pair\t{round}\t{name}\t{after}\t{before}\tnative=unsupported");
            pairs += 1;
        }

        for opcode in [5, 12] {
            for workers in [1, 4] {
                let request = timing::control(opcode, workers);
                let (before, after) = if round % 2 == 0 {
                    (
                        timing::elapsed(&mut initial, &request),
                        timing::elapsed(&mut current, &request),
                    )
                } else {
                    let after = timing::elapsed(&mut current, &request);
                    (timing::elapsed(&mut initial, &request), after)
                };
                println!(
                    "lifecycle_initial_pair\t{round}\t{}\t{after}\t{before}",
                    request.case_id()
                );
                pairs += 1;
            }
        }

        current.shutdown().unwrap();
        previous.shutdown().unwrap();
        initial.shutdown().unwrap();
    }

    assert_eq!(pairs, 125);
    println!("lifecycle_pairs\tcount={pairs}\tprepared=105\tinitial_controls=20");
}

#[test]
#[cfg(target_os = "linux")]
#[ignore = "separate post-run RSS observation; exact pool accounting is a distinct lib gate"]
fn lifecycle_size_owner_churn_has_bounded_post_run_resident_growth() {
    let mut worker = spawn(&candidate_path(), WorkerRole::Candidate, 4);
    let requests = panel();

    for (_, request) in &requests {
        timing::block(&mut worker, request);
    }

    let initial = super::timing::resident_bytes(&worker);
    let mut maximum = initial;

    for _ in 0..32 {
        for (_, request) in &requests {
            let ticket = request.timing().unwrap();
            let request = request.clone().with_timing(
                TimingTicket::new(ticket.scope(), 4, ticket.workers())
                    .with_warmup(ticket.warmup())
                    .with_tracking(0)
                    .with_shape(
                        (ticket.rank_a(), ticket.dims_a()),
                        (ticket.rank_b(), ticket.dims_b()),
                    ),
            );

            timing::block(&mut worker, &request);
        }

        maximum = maximum.max(super::timing::resident_bytes(&worker));
    }

    assert!(
        maximum <= initial + 8 * 1024 * 1024,
        "post-run RSS growth exceeds frozen8MiB bound"
    );

    println!(
        "lifecycle_rss\tinitial={initial}\tmaximum={maximum}\tfinal={}\trequests={}",
        super::timing::resident_bytes(&worker),
        33 * requests.len()
    );

    worker.shutdown().unwrap();
}
