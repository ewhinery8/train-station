//! Exact ordinary workload fixtures exported after the existing native-only conditioning gate.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use train_station::io::Sha256;
use train_station_validation::ml_workload::words_to_bytes;
use train_station_validation::worker::{
    CaseRequest, IsolatedWorker, ProtocolLimits, TimingScope, TimingTicket, WorkerRole,
};

use super::budget::conditioning_ratio;
use super::data::generate;
use super::rows::{Row, SEEDS};
use super::{Prepared, reference_only_runs, reference_path, rows, spawn};

#[test]
#[ignore = "exports frozen B3 workload fixtures using the pinned native-only conditioning phase"]
fn export_frozen_workload_requests_after_native_only_conditioning() {
    let output = PathBuf::from(
        std::env::var_os("B3_WORKLOAD_EXPORT").expect("B3_WORKLOAD_EXPORT selects scratch output"),
    );
    std::fs::create_dir(&output).unwrap();

    let default = rows::rows();
    let selected = rows::selected();
    let kinds = selected
        .iter()
        .map(|row| format!("{:?}", row.kind()))
        .collect::<BTreeSet<_>>();

    let mut summary = format!(
        "format\tb3-workload-export-v1\ndefault_rows\t{}\nselected_rows\t{}\nselected_kinds\t{}\n",
        default.len(),
        selected.len(),
        kinds.len()
    );

    summary.push_str(&format!(
        "native_worker\t{}\nnative_worker_sha256\t{}\n",
        reference_path().canonicalize().unwrap().display(),
        file_hash(&reference_path())
    ));

    std::fs::write(output.join("summary.tsv"), summary).unwrap();
    let mut rows_manifest = String::from(
        "definition_id\trow\tkind\tseed\tworkers\tframe\tsha256\treference_f32\treference_f32_sha256\treference_f64_shadow\treference_f64_sha256\n",
    );

    let mut package_d = super::package_d::Export::new(&output);
    let mut reference = spawn(&reference_path(), WorkerRole::Reference, 1);
    let mut requests = 0;

    for row in selected {
        let prepared = prepare_reference(&mut reference, row);
        package_d.append(&mut reference, &prepared);
        let fixture = prepared.data.timing_fixture().encode().unwrap();
        let attributes = words_to_bytes(&prepared.row.spec.to_words().unwrap());
        let reference32 = format!("{}-reference-f32.bin", prepared.row.name);
        let shadow64 = format!("{}-reference-f64-shadow.bin", prepared.row.name);

        std::fs::write(
            output.join(&reference32),
            prepared
                .reference
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        std::fs::write(
            output.join(&shadow64),
            prepared
                .shadow
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();

        for workers in [1, 4] {
            let case_id = format!(
                "workload-compositions-{}-seed{}-w{workers}",
                prepared.row.name, prepared.seed
            );

            let request = CaseRequest::new(
                case_id,
                ("graph_probe", "1.0.0"),
                (attributes.clone(), fixture.clone()),
            )
            .with_timing(TimingTicket::new(TimingScope::ForwardCold, 1, workers).with_tracking(0));

            let frame = format!("{}-w{workers}.bin", prepared.row.name);
            let bytes = request
                .encode(ProtocolLimits::scaled(512 * 1024 * 1024))
                .unwrap();
            std::fs::write(output.join(&frame), &bytes).unwrap();

            rows_manifest.push_str(&format!("workload-compositions\t{}\t{:?}\t{}\t{workers}\t{frame}\t{}\t{reference32}\t{}\t{shadow64}\t{}\n", prepared.row.name, prepared.row.kind(), prepared.seed, hash(&bytes), file_hash(&output.join(&reference32)), file_hash(&output.join(&shadow64))));
            requests += 1;
        }
    }

    package_d.finish();
    let exit = reference.finish().unwrap();
    assert!(!exit.stderr_truncated());

    std::fs::write(
        output.join("native-exit.tsv"),
        format!("pid\tcode\n{}\t{}\n", exit.pid(), exit.code()),
    )
    .unwrap();
    std::fs::write(output.join("requests.tsv"), rows_manifest).unwrap();
    freeze_sources(&output);

    println!(
        "B3 workload exporter: {requests} immutable requests, {} selected kinds, no candidate observation; {}",
        kinds.len(),
        output.display()
    );
}

fn freeze_sources(output: &Path) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut sources = vec![];

    for relative in [
        "crates/train-station-validation/tests/ml_workloads",
        "crates/train-station-validation/src/ml_workload",
        "crates/train-station-validation/native",
        "crates/train-station-validation/src/worker/native",
        "crates/train-station-validation/src/worker/ffi",
    ] {
        collect(&root.join(relative), &mut sources);
    }

    sources.sort();
    let mut manifest = String::from("source\tsha256\n");

    for path in sources {
        manifest.push_str(&format!(
            "{}\t{}\n",
            path.strip_prefix(&root).unwrap().display(),
            file_hash(&path)
        ));
    }

    std::fs::write(output.join("sources.tsv"), manifest).unwrap();
}

fn collect(directory: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect(&path, files);
        } else if matches!(
            path.extension().and_then(|value| value.to_str()),
            Some("rs" | "cpp" | "hpp" | "h" | "inc")
        ) {
            files.push(path);
        }
    }
}

pub(super) fn file_hash(path: &Path) -> String {
    hash(&std::fs::read(path).unwrap())
}

pub(super) fn hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub(super) fn prepare_reference(reference_worker: &mut IsolatedWorker, row: Row) -> Prepared {
    let layout = row.spec.layout();

    for seed in SEEDS {
        let data = generate(&row.spec, seed, row.plan);
        let (reference, shadow) =
            reference_only_runs(reference_worker, row.name, (&row.spec, &data));

        let guard = row
            .conditioning_epsilon()
            .map_or(Ok(f64::INFINITY), |epsilon| {
                conditioning_ratio(&layout, &shadow, epsilon)
            });

        if let Err(offender) = &guard {
            println!(
                "data failure: {} seed {seed} fails the conditioning guard: {offender}",
                row.name
            );
            continue;
        }

        return Prepared {
            smallest_gradient: guard.ok().filter(|ratio| ratio.is_finite()),
            row,
            data,
            seed,
            layout,
            reference,
            shadow,
        };
    }

    panic!(
        "harness_error: no pre-registered seed of {} passes the guard",
        row.name
    );
}
