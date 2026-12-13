//! Matched completed four-update clocks through the existing worker timing protocol.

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
fn complete_update_live_workers_have_bounded_post_run_retention() {
    for row in rows::rows()
        .into_iter()
        .filter(|row| super::lifecycle_export::selected(row.name))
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
                // RSS between blocks swings with allocator reuse (about 12 MiB for the wide CNN
                // rows) and returns to its floor. Retention is growth of that floor or of the
                // peak from the first half of the run to the second, not the swing itself.
                let samples: Vec<u64> = (0..40)
                    .map(|_| {
                        block(&mut worker, &request);
                        resident_bytes(&worker)
                    })
                    .collect();
                let (early, late) = samples.split_at(samples.len() / 2);
                let floor = |half: &[u64]| *half.iter().min().unwrap();
                let peak = |half: &[u64]| *half.iter().max().unwrap();
                const MIB: u64 = 1024 * 1024;
                assert!(
                    floor(late) <= floor(early) + 4 * MIB && peak(late) <= peak(early) + 8 * MIB,
                    "post-run RSS grows across blocks: row {} role {role:?} skip {skip} \
                     early floor {} peak {}, late floor {} peak {}",
                    row.name,
                    floor(early),
                    peak(early),
                    floor(late),
                    peak(late)
                );
                println!(
                    "retention\trow={}\trole={role:?}\tskip={skip}\tinitial_rss={initial}\tearly_floor={}\tearly_peak={}\tlate_floor={}\tlate_peak={}",
                    row.name,
                    floor(early),
                    peak(early),
                    floor(late),
                    peak(late)
                );
            }
            worker.shutdown().unwrap();
        }
    }
}
