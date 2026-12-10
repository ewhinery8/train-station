//! Exact-bit native normalization captures consumed by the rational lane certifier.
use std::path::{Path, PathBuf};
use std::process::Command;

use train_station_validation::contract::NormalizationWords;
use train_station_validation::support_ledger::workspace_root;
use train_station_validation::worker::{
    EncodedTensor, GradSlot, IsolatedWorker, RunKind, WorkerOutcome, WorkerRole, WorkerSettings,
    file_sha256,
};
use train_station_validation::{
    CaseRequest, Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};

#[path = "../common/mod.rs"]
mod common;

#[test]
#[ignore = "requires frozen release workers, rebuilt native shim, and TS90_CERTIFICATE_CAPTURE"]
fn capture_exact_normalization_counterexamples() {
    // Ignored certificate capture must compile in debug but reject debug authority.
    common::require_release("certificate authority requires release");

    let destination = std::env::var_os("TS90_CERTIFICATE_CAPTURE").expect("capture path");
    let candidate_path = std::env::var_os("TS90_CANDIDATE_WORKER")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_train-station-candidate")));
    let reference_path = std::env::var_os("TS90_REFERENCE_WORKER")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_train-station-reference")));

    let mut candidate = common::worker(
        &candidate_path,
        WorkerRole::Candidate,
        WorkerSettings::DEFAULT,
    );
    let mut reference = common::worker(
        &reference_path,
        WorkerRole::Reference,
        WorkerSettings::DEFAULT,
    );

    let cases = [
        (
            "layer-offset",
            "layer_norm",
            vec![1e8f32, 1e8f32 + 8.0],
            vec![-0.25, 1.75],
            0.0f64,
        ),
        (
            "layer-large-constant",
            "layer_norm",
            vec![1e38; 4],
            vec![-0.5, 0.125, 0.25, -0.75],
            1e-5,
        ),
        (
            "rms-large",
            "rms_norm",
            vec![1e20, -1e20],
            vec![1.0, -1.0],
            0.0,
        ),
        (
            "rms-subnormal",
            "rms_norm",
            vec![f32::from_bits(1), f32::from_bits(0x8000_0001)],
            vec![1.0, -1.0],
            0.0,
        ),
    ];

    let mut rows = Vec::new();
    for (id, family, inputs, seed, epsilon) in cases {
        let request = request((id, family), (&inputs, &seed), epsilon);
        let (candidate_forward, candidate_gradient) = execute(&mut candidate, &request, 1);
        let (native_forward, native_gradient) = execute(&mut reference, &request, 1);
        rows.push(format!("{{\"id\":{id:?},\"family\":{family:?},\"input_bits\":{:?},\"seed_bits\":{:?},\"epsilon_bits\":{},\"candidate_forward_bits\":{candidate_forward:?},\"candidate_gradient_bits\":{candidate_gradient:?},\"native_forward_bits\":{native_forward:?},\"native_gradient_bits\":{native_gradient:?}}}", words(&inputs), words(&seed), epsilon.to_bits()));
    }

    let capture = capture(
        rows,
        (&candidate_path, &reference_path),
        (&mut candidate, &mut reference),
    );
    std::fs::write(destination, capture).unwrap();
}

fn capture(
    rows: Vec<String>,
    (candidate_path, reference_path): (&Path, &Path),
    (candidate, reference): (&mut IsolatedWorker, &mut IsolatedWorker),
) -> String {
    let shim = PathBuf::from(
        std::env::var_os("TRAIN_STATION_REFERENCE_NATIVE_DIR").expect("shim directory"),
    )
    .join("libtrain_station_reference.so");

    let candidate_maps = candidate
        .loader_maps()
        .expect("actual candidate loader maps");
    assert!(
        !candidate_maps.lines().any(|line| [
            "libtorch",
            "libc10",
            "libcaffe2",
            "libtrain_station_reference"
        ]
        .iter()
        .any(|name| line.contains(name))),
        "candidate must remain independent of Torch/reference shim"
    );

    let reference_maps = reference
        .loader_maps()
        .expect("actual reference loader maps");
    let observed_shims: std::collections::BTreeSet<_> = reference_maps
        .lines()
        .filter_map(|line| line.split_whitespace().last())
        .filter(|path| path.ends_with("/libtrain_station_reference.so"))
        .map(|path| PathBuf::from(path).canonicalize().unwrap())
        .collect();

    assert_eq!(
        observed_shims.len(),
        1,
        "exactly one actually mapped reference shim"
    );

    let observed_shim = observed_shims.into_iter().next().unwrap();
    assert_eq!(
        observed_shim,
        shim.canonicalize().unwrap(),
        "actual loaded shim differs from requested build"
    );

    candidate.shutdown().unwrap();
    reference.shutdown().unwrap();

    let artifacts = [
        ("candidate", candidate_path),
        ("reference", reference_path),
        ("shim", observed_shim.as_path()),
    ]
    .iter()
    .map(|(role, path)| identity(Some(role), path))
    .collect::<Vec<_>>()
    .join(",");

    let root = workspace_root();
    let mut sources = Vec::new();
    for directory in [
        "crates/train-station/src",
        "crates/train-station-validation/src",
        "crates/train-station-validation/native",
        "crates/train-station-validation/tests",
    ] {
        collect_sources(&root.join(directory), &mut sources);
    }

    sources.sort();
    let sources = sources
        .iter()
        .map(|path| identity(None, path))
        .collect::<Vec<_>>()
        .join(",");

    let revision = command("git", &["rev-parse", "HEAD"]);

    format!(
        "{{\"profile\":\"release\",\"source_identity\":{:?},\"artifacts\":[{artifacts}],\"source_files\":[{sources}],\"candidate_loader_maps\":{candidate_maps:?},\"reference_loader_maps\":{reference_maps:?},\"actual_reference_shim\":{observed_shim:?},\"rows\":[{}]}}\n",
        format!("HEAD={}; exact dirty source manifest", revision.trim()),
        rows.join(",")
    )
}

fn collect_sources(directory: &Path, output: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_sources(&path, output);
        } else if path.extension().is_some_and(|extension| {
            matches!(extension.to_str(), Some("rs" | "cpp" | "hpp" | "h" | "inc"))
        }) {
            output.push(path);
        }
    }
}

fn command(program: &str, arguments: &[&str]) -> String {
    let output = Command::new(program).args(arguments).output().unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap()
}

fn identity(role: Option<&&str>, path: &Path) -> String {
    let path = path.canonicalize().unwrap();
    let hash = file_sha256(&path).unwrap();
    let role = role.map_or(String::new(), |role| format!("\"role\":{role:?},"));

    format!(
        "{{{role}\"path\":{:?},\"sha256\":{hash:?}}}",
        path.to_str().unwrap()
    )
}

fn words(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn request(
    (id, family): (&str, &str),
    (inputs, seed): (&[f32], &[f32]),
    epsilon: f64,
) -> CaseRequest {
    let layout = TensorLayout {
        shape: vec![inputs.len()],
        byte_strides: vec![4],
        byte_offset: 0,
    };
    let tensor = FixtureTensor::new(
        "input",
        layout,
        TensorIdentity {
            base_id: "input".into(),
            leaf_id: Some("input".into()),
            view_recipe: ViewRecipe::Identity,
        },
    );

    let bytes = |values: &[f32]| {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };

    let fixture = Fixture::new(
        vec![StorageBase::new("input", vec![inputs.len()], bytes(inputs))],
        vec![tensor],
    );

    CaseRequest::new(
        id,
        (family, "1.0.0"),
        (
            NormalizationWords([1, 0, epsilon.to_bits()]).encode(),
            fixture.encode().unwrap(),
        ),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(EncodedTensor::new(vec![inputs.len() as u64], bytes(seed)))
}

fn execute(
    worker: &mut IsolatedWorker,
    request: &CaseRequest,
    slots: usize,
) -> (Vec<u32>, Vec<u32>) {
    match worker.execute(request).unwrap() {
        WorkerOutcome::Checked { outputs, grads, .. } => {
            assert_eq!(outputs.len(), 1);
            assert_eq!(grads.len(), slots);
            assert!(
                grads[1..]
                    .iter()
                    .all(|gradient| matches!(gradient, GradSlot::Unused))
            );

            let decode = |tensor: &EncodedTensor| {
                tensor
                    .bytes()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| u32::from_le_bytes(*bytes))
                    .collect()
            };

            let GradSlot::Defined(gradient) = &grads[0] else {
                panic!("missing seeded gradient")
            };

            (decode(&outputs[0]), decode(gradient))
        }
        other => panic!("unexpected worker result: {other:?}"),
    }
}

mod ce_certificates;
