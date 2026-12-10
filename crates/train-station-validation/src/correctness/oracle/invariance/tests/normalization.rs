//! Paired actual-execution regression for normalization fixture eligibility.
use super::super::{GradBaseline, enumerate_force_configs_with, run_invariance};
use crate::correctness::oracle::OracleStatus;
use crate::correctness::{SeedCase, seed_cases_for};
use crate::fixture::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};
use crate::worker::{
    BackendKind, CaseRequest, EncodedTensor, IsolatedWorker, RunKind, WorkerConfiguration,
    WorkerOutcome, WorkerRole, WorkerSettings,
};

fn worker() -> IsolatedWorker {
    let Some(path) = std::env::var_os("TS90_CANDIDATE_WORKER") else {
        return crate::correctness::oracle::invariance::tests::force_work::open_worker();
    };

    let config = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();
    let mut worker = IsolatedWorker::spawn(std::path::Path::new(&path), config).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();
    worker
}

fn reversed_weight(case: &SeedCase) -> SeedCase {
    let mut case = case.clone();
    let mut bases = case.fixture.bases().to_vec();
    let old = &bases[1];
    let bytes = old
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .rev()
        .flat_map(|word| *word)
        .collect();
    bases[1] = StorageBase::new(old.id(), old.shape().to_vec(), bytes);

    let mut tensors = case.fixture.tensors().to_vec();
    let old = &tensors[1];
    tensors[1] = FixtureTensor::new(
        old.name(),
        TensorLayout {
            shape: old.shape().to_vec(),
            byte_strides: vec![-4],
            byte_offset: (old.shape()[0] - 1) * 4,
        },
        TensorIdentity {
            base_id: old.base_id().to_string(),
            leaf_id: old.leaf_id().map(str::to_string),
            view_recipe: ViewRecipe::Reverse { dim: 0 },
        },
    );

    case.fixture = Fixture::new(bases, tensors);

    case
}

fn prove(worker: &mut IsolatedWorker, case: &SeedCase) {
    let request = CaseRequest::new(
        "norm-alias-guard",
        (&case.family, "1.0.0"),
        (case.attributes.clone(), case.fixture.encode().unwrap()),
    );

    let outputs = match worker.execute(&request).unwrap() {
        WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs) => outputs,
        other => panic!("{other:?}"),
    };

    let seed = EncodedTensor::new(
        outputs[0].shape().to_vec(),
        case.seed
            .as_ref()
            .unwrap()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    );

    let WorkerOutcome::Checked { grads, .. } = worker
        .execute(
            &request
                .clone()
                .with_run_kind(RunKind::Vjp)
                .with_seed(seed.clone()),
        )
        .unwrap()
    else {
        panic!("normalization seeded VJP")
    };

    let report = run_invariance(
        worker,
        &outputs,
        &request,
        &case.family,
        4,
        Some(GradBaseline {
            slots: &grads,
            seed: &seed,
        }),
    )
    .unwrap();

    assert_eq!(report.status(), OracleStatus::Pass, "{report:?}");
    assert_eq!(report.ineligible(), 0);
    assert_eq!(report.bitwise_mismatches(), 0);
    assert!(report.configs_compared() >= 1);
}

#[test]
fn normalization_alias_guards_preserve_packed_and_strided_seeded_execution() {
    let mut worker = worker();

    for (family, demand) in [
        ("layer_norm", "affine_demand7"),
        ("rms_norm", "affine_demand3"),
    ] {
        let cases = seed_cases_for(family, false).unwrap();
        let packed = cases
            .iter()
            .find(|case| case.derivative_order == 1 && case.scenario == demand)
            .unwrap();
        let strided = cases
            .iter()
            .find(|case| case.derivative_order == 1 && case.scenario == "strided")
            .unwrap();

        let affine_strided = reversed_weight(packed);

        assert_eq!(
            packed.fixture.import().unwrap()[1].to_vec::<f32>().unwrap(),
            affine_strided.fixture.import().unwrap()[1]
                .to_vec::<f32>()
                .unwrap()
        );

        for (case, vector_legal) in [(packed, true), (strided, false), (&affine_strided, false)] {
            let configs =
                enumerate_force_configs_with(family, 4, &case.fixture, &case.attributes).unwrap();
            assert!(
                configs
                    .iter()
                    .any(|config| config.name == format!("{family}_cpu_scalar"))
            );

            for suffix in ["sse", "avx2", "avx512"] {
                assert_eq!(
                    configs
                        .iter()
                        .any(|config| config.name == format!("{family}_cpu_{suffix}")),
                    vector_legal,
                    "{family} {suffix}: {configs:?}"
                );
            }

            prove(&mut worker, case);
        }
    }

    worker.shutdown().unwrap();
}
