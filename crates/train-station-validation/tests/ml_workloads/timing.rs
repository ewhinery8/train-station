//! Matched completed four-update clocks through the existing worker timing protocol.

use std::path::PathBuf;

use train_station_validation::worker::{
    CaseRequest, IsolatedWorker, TimedFacts, TimingScope, TimingTicket, WorkerOutcome, WorkerRole,
};

use super::{candidate_path, data, reference_path, rows, spawn};

fn request(row: &rows::Row, skip_reset: bool, workers: u32) -> CaseRequest {
    let mut spec = row.spec.clone();
    match &mut spec.workload {
        train_station_validation::ml_workload::Workload::Mlp(mlp) => {
            mlp.skip_zero_grad = skip_reset
        }
        train_station_validation::ml_workload::Workload::Cnn(_)
        | train_station_validation::ml_workload::Workload::Transformer(_) => {
            assert!(!skip_reset, "CNN/transformer always clears gradients");
        }
        _ => panic!("MLP/CNN/transformer timing row"),
    }
    let data = data::generate(&spec, rows::SEEDS[0], row.plan);
    let request = CaseRequest::new(
        format!("{}-skip{skip_reset}-workers{workers}", row.name),
        ("graph_probe", "1.0.0"),
        (
            train_station_validation::ml_workload::words_to_bytes(&spec.to_words().unwrap()),
            data.timing_fixture().encode().unwrap(),
        ),
    )
    .with_timing(
        TimingTicket::new(TimingScope::ForwardWarm, 4, workers)
            .with_tracking(0)
            .with_warmup(8),
    );
    train_station_validation::worker::prepare_workload_timing(&request).unwrap()
}

fn with_calls(request: &CaseRequest, iterations: u32) -> CaseRequest {
    let ticket = request.timing().unwrap();
    request.clone().with_timing(
        TimingTicket::new(ticket.scope(), iterations, ticket.workers())
            .with_warmup(ticket.warmup())
            .with_tracking(ticket.tracking())
            .with_shape(
                (ticket.rank_a(), ticket.dims_a()),
                (ticket.rank_b(), ticket.dims_b()),
            ),
    )
}

pub(super) fn block(worker: &mut IsolatedWorker, request: &CaseRequest) -> TimedFacts {
    let WorkerOutcome::Timed { facts, paths, .. } = worker.execute(request).unwrap() else {
        panic!("worker did not complete timing {}", request.case_id());
    };
    let ticket = request.timing().unwrap();
    assert!(facts.kernel_ns() > 0 && facts.output_bytes() > 0);
    assert_eq!(facts.iterations(), ticket.iterations());
    assert!(facts.fence_observed() && !facts.work_skipped() && !facts.reused_ready());
    assert!(!facts.debug_build() && !facts.materialized_inside());
    assert_eq!(facts.worker_budget(), ticket.workers());
    // Prepared workload timing leaves dispatch tracing off; legacy controls capture separately.
    if worker.configuration().role() == WorkerRole::Reference {
        assert!(paths.is_empty());
    } else if !request.fixture().starts_with(b"TSPF") {
        assert!(
            !paths.is_empty(),
            "legacy controls capture selected paths separately"
        );
    }
    println!(
        "mlp_timing_path\t{}\trole={:?}\tbudget={}\tadmitted={}\tbytes={}\tkernel_ns={}\titerations={}\twarmup={}\tpaths={paths:?}",
        request.case_id(),
        worker.configuration().role(),
        facts.worker_budget(),
        facts.admitted_workers(),
        facts.output_bytes(),
        facts.kernel_ns(),
        facts.iterations(),
        request.timing().unwrap().warmup()
    );
    facts
}

// Existing collector contract: 20ms minimum, twofold fitting headroom, 2^22 ceiling.
pub(super) fn elapsed(worker: &mut IsolatedWorker, request: &CaseRequest) -> f64 {
    const MINIMUM_NS: u64 = 20_000_000;
    const MAXIMUM_CALLS: u32 = 1 << 22;
    let mut iterations = request.timing().unwrap().iterations();
    for _ in 0..5 {
        let probe = block(worker, &with_calls(request, iterations));
        let per_call = (probe.kernel_ns() as f64 / f64::from(probe.iterations())).max(1.0);
        let fitted = (((2 * MINIMUM_NS) as f64 / per_call).ceil() as u32).min(MAXIMUM_CALLS);
        if probe.kernel_ns() >= MINIMUM_NS {
            let measured = block(worker, &with_calls(request, fitted.max(iterations)));
            if measured.kernel_ns() >= MINIMUM_NS {
                println!(
                    "mlp_timing_accepted\t{}\trole={:?}\tblock_ns={}\titerations={}",
                    request.case_id(),
                    worker.configuration().role(),
                    measured.kernel_ns(),
                    measured.iterations()
                );
                return measured.kernel_ns() as f64 / f64::from(measured.iterations());
            }
            iterations = fitted.max(iterations.saturating_mul(2)).min(MAXIMUM_CALLS);
        } else {
            println!(
                "mlp_timing_rejected\t{}\trole={:?}\tblock_ns={}\treason=below20ms",
                request.case_id(),
                worker.configuration().role(),
                probe.kernel_ns()
            );
            iterations = fitted.max(iterations.saturating_mul(2)).min(MAXIMUM_CALLS);
        }
    }
    panic!("20ms timing floor not reached for {}", request.case_id());
}

pub(super) fn control(opcode: u32, workers: u32) -> CaseRequest {
    CaseRequest::new(
        format!("control-opcode{opcode}-workers{workers}"),
        ("graph_probe", "1.0.0"),
        (
            [opcode, 0].into_iter().flat_map(u32::to_le_bytes).collect(),
            Vec::new(),
        ),
    )
    .with_timing(
        TimingTicket::new(TimingScope::ForwardWarm, 32, workers)
            .with_tracking(0)
            .with_warmup(4)
            .with_shape((1, [17, 1, 1]), (0, [1, 1, 1])),
    )
}

#[test]
fn literal_timing_rows_preserve_all_input_bytes_and_four_update_shapes() {
    let panel: Vec<_> = rows::rows()
        .into_iter()
        .filter(|row| {
            matches!(row.name, "mlp_gelu" | "mlp_accumulate_unequal")
                || row.name.starts_with("transformer_")
                || row.name.starts_with("cnn_")
        })
        .collect();
    assert_eq!(panel.len(), 19);
    for row in panel {
        let data = data::generate(&row.spec, rows::SEEDS[0], row.plan);
        let fixture = data.timing_fixture();
        assert!(fixture.bases().len() > 8);
        for (base, input) in fixture.bases().iter().zip(data.inputs()) {
            assert_eq!(base.shape(), input.base_shape);
            assert_eq!(base.dtype(), input.dtype);
            assert_eq!(base.bytes(), input.bytes);
        }
        let resets = if row.kind() == rows::Kind::Mlp {
            &[false, true][..]
        } else {
            &[false][..]
        };
        for &skip_reset in resets {
            let request = request(&row, skip_reset, 1);
            let envelope = request.fixture();
            assert_eq!(&envelope[..4], b"TSPF");
            let attributes_end = 24 + request.attributes().len();
            let length = u32::from_le_bytes(
                envelope[attributes_end..attributes_end + 4]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let start = attributes_end + 4;
            let decoded =
                train_station_validation::Fixture::decode(&envelope[start..start + length])
                    .unwrap();
            assert_eq!(decoded, fixture);
            assert_eq!(request.timing().unwrap().tracking(), 0);
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn resident_bytes(worker: &IsolatedWorker) -> u64 {
    let status = std::fs::read_to_string(format!("/proc/{}/smaps_rollup", worker.id())).unwrap();
    let rss = status
        .lines()
        .find_map(|line| line.strip_prefix("Rss:"))
        .expect("smaps RSS");
    let mut words = rss.split_whitespace();
    let kib: u64 = words.next().unwrap().parse().unwrap();
    assert_eq!(words.next(), Some("kB"));
    kib * 1024
}

#[test]
#[cfg(target_os = "linux")]
#[ignore = "actual independent release worker memory; separate from acceptance clocks"]
fn complete_update_live_workers_have_bounded_post_run_retention() {
    for row in rows::rows()
        .into_iter()
        .filter(|row| super::package_d::selected(row.name))
    {
        for role in [WorkerRole::Candidate, WorkerRole::Reference] {
            let path = if role == WorkerRole::Candidate {
                candidate_path()
            } else {
                reference_path()
            };
            let mut worker = spawn(&path, role, 4);
            let resets = if row.kind() == rows::Kind::Mlp {
                &[false, true][..]
            } else {
                &[false][..]
            };
            for &skip in resets {
                let request = with_calls(&request(&row, skip, 4), 128);
                block(&mut worker, &request);
                let initial = resident_bytes(&worker);
                let mut maximum = initial;
                for _ in 0..40 {
                    block(&mut worker, &request);
                    maximum = maximum.max(resident_bytes(&worker));
                }
                assert!(
                    maximum <= initial + 8 * 1024 * 1024,
                    "sustained post-run RSS growth exceeds 8MiB"
                );
                println!(
                    "mlp_retention\trole={role:?}\tskip={skip}\ttimed_sessions={}\twarmup_sessions={}\tinitial_rss={initial}\tmaximum_rss={maximum}\tfinal_rss={}",
                    41 * 128,
                    41 * 8,
                    resident_bytes(&worker)
                );
            }
            worker.shutdown().unwrap();
        }
    }
}

#[test]
#[ignore = "historical unprepared worker negative control; independent of usable timing baselines"]
fn unprepared_worker_rejects_complete_update_timing() {
    let path =
        PathBuf::from(std::env::var_os("TS98_MLP_UNPREPARED").expect("historical unprepared path"));
    let row = rows::rows()
        .into_iter()
        .find(|row| row.name == "mlp_gelu")
        .unwrap();
    let mut worker = spawn(&path, WorkerRole::Candidate, 1);
    let unsupported = worker.execute(&request(&row, false, 1)).unwrap();
    assert!(
        matches!(unsupported, WorkerOutcome::Failure { .. }),
        "unprepared worker has no literal complete-update timing route"
    );
    println!("mlp_task_initial_unsupported\t{unsupported:?}");
    worker.shutdown().unwrap();
}

fn paired_cases() -> (Vec<(CaseRequest, bool)>, Vec<CaseRequest>) {
    let selected: Vec<_> = rows::selected()
        .into_iter()
        .filter(|row| matches!(row.name, "mlp_gelu" | "mlp_accumulate_unequal"))
        .collect();
    let mut updates = Vec::new();
    let mut controls = Vec::new();
    for row in &selected {
        for workers in [1, 4] {
            for skip_reset in [false, true] {
                updates.push((request(row, skip_reset, workers), !skip_reset));
            }
        }
    }
    for opcode in [5, 12] {
        for workers in [1, 4] {
            controls.push(control(opcode, workers));
        }
    }
    if let Some(case_id) = std::env::var_os("TS98_MLP_TIMING_CASE") {
        let case_id = case_id.to_str().expect("timing case must be UTF-8");
        updates.retain(|(request, _)| request.case_id() == case_id);
        controls.retain(|request| request.case_id() == case_id);
        assert_eq!(
            updates.len() + controls.len(),
            1,
            "unknown timing case: {case_id}"
        );
    } else {
        assert_eq!(updates.len(), 8, "freeze both complete-update rows");
    }
    (updates, controls)
}

#[test]
#[ignore = "five fresh-process paired release rounds; run alone after correctness gates"]
fn complete_update_paired_incumbent_native_controls() {
    let (updates, controls) = paired_cases();
    let update_paths = (!updates.is_empty()).then(|| {
        (
            PathBuf::from(std::env::var_os("TS98_MLP_INCUMBENT").expect("prepared incumbent path")),
            reference_path(),
        )
    });
    let initial_path = (!controls.is_empty()).then(|| {
        PathBuf::from(std::env::var_os("TS98_MLP_TASK_INITIAL").expect("task-initial control path"))
    });
    let mut update_pairs = 0;
    let mut control_pairs = 0;
    for round in 0..5 {
        let mut current = spawn(&candidate_path(), WorkerRole::Candidate, 4);
        if let Some((incumbent, reference)) = &update_paths {
            let mut previous = spawn(incumbent, WorkerRole::Candidate, 4);
            let mut native = spawn(reference, WorkerRole::Reference, 4);
            for (request, incumbent_matched) in &updates {
                let (before, after, reference) = if round % 2 == 0 {
                    (
                        elapsed(&mut previous, request),
                        elapsed(&mut current, request),
                        elapsed(&mut native, request),
                    )
                } else {
                    let reference = elapsed(&mut native, request);
                    let after = elapsed(&mut current, request);
                    (elapsed(&mut previous, request), after, reference)
                };
                println!(
                    "mlp_update_pair\t{round}\t{}\t{after}\t{before}\t{reference}\tnative_matched=true\tincumbent_matched={incumbent_matched}",
                    request.case_id()
                );
                update_pairs += 1;
            }
            previous.shutdown().unwrap();
            native.shutdown().unwrap();
        }
        if let Some(path) = &initial_path {
            let mut task_initial = spawn(path, WorkerRole::Candidate, 4);
            for request in &controls {
                let (before, after) = if round % 2 == 0 {
                    (
                        elapsed(&mut task_initial, request),
                        elapsed(&mut current, request),
                    )
                } else {
                    let after = elapsed(&mut current, request);
                    (elapsed(&mut task_initial, request), after)
                };
                println!(
                    "mlp_initial_control_pair\t{round}\t{}\t{after}\t{before}",
                    request.case_id()
                );
                control_pairs += 1;
            }
            task_initial.shutdown().unwrap();
        }
        current.shutdown().unwrap();
    }
    assert_eq!(update_pairs, 5 * updates.len());
    assert_eq!(control_pairs, 5 * controls.len());
    let pairs = update_pairs + control_pairs;
    println!(
        "mlp_update_pairs\tcount={pairs}\tfull_update={update_pairs}\tinitial_controls={control_pairs}"
    );
}
