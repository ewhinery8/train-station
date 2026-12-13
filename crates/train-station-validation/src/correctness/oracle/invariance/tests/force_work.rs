//! Tests that every advertised force configuration is enumerated and compared.

use super::super::coverage_missing;
use super::super::{advertised_labels, enumerate_force_configs, ledger_gaps};
use crate::correctness::oracle::run_invariance;
use crate::fixture::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};
use crate::worker::{
    BackendKind, CaseRequest, IsolatedWorker, WorkerConfiguration, WorkerOutcome, WorkerRole,
    WorkerSettings,
};

fn tensor(name: &str, extent: usize, bytes: Vec<u8>) -> (StorageBase, FixtureTensor) {
    (
        StorageBase::new(name, vec![extent], bytes),
        FixtureTensor::new(
            name,
            TensorLayout {
                shape: vec![extent],
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ),
    )
}

fn packed(extent: usize) -> Fixture {
    let bytes: Vec<u8> = (0..extent).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let (left_base, left) = tensor("left", extent, bytes.clone());
    let (right_base, right) = tensor("right", extent, bytes);
    Fixture::new(vec![left_base, right_base], vec![left, right])
}

#[test]
fn tiny_fixture_does_not_request_large_teams() {
    let configs = enumerate_force_configs("add", fault::worker_limit(), &packed(16)).unwrap();
    assert!(
        configs.iter().all(|config| config
            .configuration
            .as_deref()
            .is_none_or(|name| !name.contains("team"))),
        "{configs:?}"
    );
    assert!(configs.iter().all(|config| {
        config
            .configuration
            .as_deref()
            .is_none_or(|name| !name.contains("narrower-vector"))
    }));
}

#[test]
fn omitted_configuration_fails_the_coverage_ledger() {
    let required = advertised_labels("sum", fault::worker_limit()).unwrap();

    let omitted = required
        .iter()
        .find(|name| {
            name.contains(if cfg!(feature = "parallel") {
                "team"
            } else {
                "serial"
            })
        })
        .cloned()
        .expect("an available sum kernel advertises a configuration");

    let compared: Vec<String> = required
        .iter()
        .filter(|name| **name != omitted)
        .cloned()
        .collect();
    let gaps = ledger_gaps(&required, &compared);

    assert_eq!(gaps, vec![omitted]);
}

#[test]
fn tiny_scalar_power_passes_invariance() {
    let mut worker = open_worker();
    let fixture = unary(1);
    let configs = enumerate_force_configs("pow_scalar", fault::worker_limit(), &fixture).unwrap();

    assert!(
        configs.iter().all(|config| config
            .configuration
            .as_deref()
            .is_none_or(|name| !name.contains("team"))),
        "{configs:?}"
    );

    let report = run_family_attrs(&mut worker, "pow_scalar", &fixture, &2.0f32.to_le_bytes());
    assert_eq!(
        report.status(),
        crate::correctness::oracle::OracleStatus::Pass
    );
    assert_eq!(report.ineligible(), 0, "{report:?}");
    assert_eq!(
        report.hardware_deferred() > 0,
        !train_station::runtime::CpuFeatures::detect().avx512f()
    );
}

#[test]
fn large_fixture_requests_the_same_team_names() {
    let limit = fault::worker_limit();
    let configs = enumerate_force_configs("add", limit, &packed(1 << 16)).unwrap();

    assert_eq!(
        configs
            .iter()
            .any(|config| config.configuration.as_deref() == Some("team4-scalar-cleanup")),
        limit == 4
    );
}

/// Each family's available catalog names are forced once. Families that share a
/// schedule vocabulary are still run separately so the comparison executes that
/// family's kernel, not only a sibling's.
#[test]
fn each_available_advertised_configuration_is_compared() {
    let mut worker = open_worker();
    let limit = fault::worker_limit();
    for (family, fixture) in family_fixtures() {
        let missing = coverage_missing(family, &fixture, limit).unwrap();
        assert!(
            missing.is_empty(),
            "{family} assigned fixture dropped {missing:?}"
        );

        let configs = enumerate_force_configs(family, limit, &fixture).unwrap();
        let required: Vec<String> = configs
            .iter()
            .filter(|config| config.available)
            .filter_map(|config| config.configuration.clone())
            .collect();

        assert!(!required.is_empty(), "{family} advertised no configuration");

        let report = run_family(&mut worker, family, &fixture);
        assert_eq!(
            report.status(),
            crate::correctness::oracle::OracleStatus::Pass,
            "{family}: {report:?}"
        );
        assert_eq!(report.bitwise_mismatches(), 0, "{family}: {report:?}");
        assert_eq!(report.ineligible(), 0, "{family}: {report:?}");

        for name in &required {
            assert!(
                report
                    .compared_configurations()
                    .iter()
                    .any(|label| label.contains(name)),
                "{family} did not compare {name}: {report:?}"
            );
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn hyperbolic_advertised_configurations_fit_worker_stacks() {
    let mut worker = open_worker();

    for family in ["sinh", "cosh", "asinh"] {
        for extent in [1 << 16, (1 << 16) + 1, 1 << 18] {
            let fixture = unary(extent);
            assert!(coverage_missing(family, &fixture, 4).unwrap().is_empty());

            let report = run_family(&mut worker, family, &fixture);
            assert_eq!(
                report.status(),
                crate::correctness::oracle::OracleStatus::Pass
            );
            assert_eq!(report.ineligible(), 0, "{family}/{extent}: {report:?}");
            assert!(
                report.configs_compared() > 0,
                "{family}/{extent}: {report:?}"
            );
        }
    }
}

fn family_fixtures() -> Vec<(&'static str, Fixture)> {
    const BINARY: &[&str] = &[
        "add",
        "mul",
        "sub",
        "div",
        "pow",
        "fmod",
        "atan2",
        "logaddexp",
        "maximum",
        "minimum",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
    ];

    const UNARY: &[&str] = &[
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "sqrt",
        "rsqrt",
        "reciprocal",
        "abs",
        "neg",
        "sign",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "erf",
        "erfc",
        "square",
        "sum",
        "isfinite",
        "isnan",
        "isinf",
    ];

    let mut fixtures = Vec::new();

    for family in BINARY {
        fixtures.push((*family, packed(1 << 18)));
    }

    for family in UNARY {
        let fixture = if *family == "atanh" {
            unary_half(1 << 18)
        } else {
            unary(1 << 18)
        };
        fixtures.push((*family, fixture));
    }

    for family in ["logical_and", "logical_or"] {
        fixtures.push((family, packed_bool(1 << 20)));
    }

    fixtures.push(("logical_not", unary_bool(1 << 20)));
    fixtures.push(("matmul", matrix(128)));
    fixtures.push(("bmm", bmm_fixture()));
    fixtures.push(("linear", linear_fixture()));

    fixtures
}

fn packed_bool(extent: usize) -> Fixture {
    let bytes = vec![1u8; extent];
    let (left_base, left) = bool_tensor("left", vec![extent], bytes.clone());
    let (right_base, right) = bool_tensor("right", vec![extent], bytes);
    Fixture::new(vec![left_base, right_base], vec![left, right])
}

fn unary_bool(extent: usize) -> Fixture {
    let (base, tensor) = bool_tensor("x", vec![extent], vec![1u8; extent]);
    Fixture::new(vec![base], vec![tensor])
}

fn bool_tensor(name: &str, shape: Vec<usize>, bytes: Vec<u8>) -> (StorageBase, FixtureTensor) {
    (
        StorageBase::typed(name, "bool", (shape.clone(), bytes)),
        FixtureTensor::new(
            name,
            TensorLayout {
                shape,
                byte_strides: vec![1],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ),
    )
}

fn unary(extent: usize) -> Fixture {
    unary_filled(extent, 1.0)
}

fn unary_half(extent: usize) -> Fixture {
    unary_filled(extent, 0.5)
}

fn unary_filled(extent: usize, value: f32) -> Fixture {
    let bytes: Vec<u8> = (0..extent).flat_map(|_| value.to_le_bytes()).collect();
    let (base, tensor) = tensor("x", extent, bytes);
    Fixture::new(vec![base], vec![tensor])
}

fn bmm_fixture() -> Fixture {
    matrix_pair(&[8, 64, 64], &[8, 64, 64], &[8, 64, 64])
}

fn linear_fixture() -> Fixture {
    matrix_pair(&[128, 64], &[64, 64], &[128, 64])
}

fn matrix_pair(left: &[usize], right: &[usize], output: &[usize]) -> Fixture {
    let left_bytes = vec![0u8; left.iter().product::<usize>() * 4];
    let right_bytes = vec![0u8; right.iter().product::<usize>() * 4];
    let (left_base, left_tensor) = f32_tensor("left", left, left_bytes);
    let (right_base, right_tensor) = f32_tensor("right", right, right_bytes);
    let _ = output;
    Fixture::new(vec![left_base, right_base], vec![left_tensor, right_tensor])
}

fn f32_tensor(name: &str, shape: &[usize], bytes: Vec<u8>) -> (StorageBase, FixtureTensor) {
    let strides = row_strides(shape);
    (
        StorageBase::new(name, shape.to_vec(), bytes),
        FixtureTensor::new(
            name,
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ),
    )
}

fn row_strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = vec![4isize; shape.len()];
    let mut acc = 4isize;

    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc *= isize::try_from(shape[axis]).unwrap_or(0);
    }

    strides
}

fn matrix(extent: usize) -> Fixture {
    let bytes: Vec<u8> = (0..extent * extent)
        .flat_map(|_| 1.0f32.to_le_bytes())
        .collect();
    let shape = vec![extent, extent];
    let strides = vec![(extent * 4) as isize, 4];

    let (left_base, left) = ranked("left", shape.clone(), strides.clone(), bytes.clone());
    let (right_base, right) = ranked("right", shape, strides, bytes);

    Fixture::new(vec![left_base, right_base], vec![left, right])
}

fn ranked(
    name: &str,
    shape: Vec<usize>,
    strides: Vec<isize>,
    bytes: Vec<u8>,
) -> (StorageBase, FixtureTensor) {
    (
        StorageBase::new(name, shape.clone(), bytes),
        FixtureTensor::new(
            name,
            TensorLayout {
                shape,
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ),
    )
}

pub(in super::super) fn open_worker() -> IsolatedWorker {
    let mut path = std::env::current_exe().expect("test executable");
    path.pop();
    path.pop();
    path.push("train-station-candidate");

    let config = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();

    let mut worker = IsolatedWorker::spawn(&path, config).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();

    worker
}

pub(in super::super) fn run_family_attrs(
    worker: &mut IsolatedWorker,
    family: &str,
    fixture: &Fixture,
    attributes: &[u8],
) -> crate::correctness::oracle::InvarianceReport {
    let request = CaseRequest::new(
        format!("{family}-advertised"),
        (family, "1.0.0"),
        (attributes.to_vec(), fixture.encode().unwrap()),
    );

    let baseline = match worker.execute(&request).unwrap() {
        WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs) => outputs,
        WorkerOutcome::Failure { message, .. } => panic!("{family}: {message}"),
        WorkerOutcome::Timed { .. } | WorkerOutcome::Completed { .. } => {
            panic!("{family}: unexpected measurement outcome")
        }
    };

    run_invariance(
        worker,
        &baseline,
        &request,
        family,
        fault::worker_limit(),
        None,
    )
    .unwrap()
}

fn run_family(
    worker: &mut IsolatedWorker,
    family: &str,
    fixture: &Fixture,
) -> crate::correctness::oracle::InvarianceReport {
    run_family_attrs(worker, family, fixture, &[])
}

#[cfg(feature = "parallel")]
#[test]
fn matching_forced_schedule_is_an_eligibility_path_and_a_mismatch_is_not() {
    let mut worker = open_worker();
    let fixture = matrix(128);
    let matched = run_family(&mut worker, "matmul", &fixture);

    assert_eq!(
        matched.status(),
        crate::correctness::oracle::OracleStatus::Pass
    );
    assert_eq!(matched.bitwise_mismatches(), 0);

    for configuration in ["serial-mnk-avx2-6x16-packed", "team2-mnk-packed-dynamic"] {
        let key = eligibility_key(&matched, configuration);
        assert!(
            key.contains('@') && key.contains('+'),
            "{configuration} key {key}"
        );
    }

    let request = CaseRequest::new(
        "matmul-mismatch".to_string(),
        ("matmul", "1.0.0"),
        (Vec::new(), fixture.encode().unwrap()),
    );

    let baseline = match worker.execute(&request).unwrap() {
        WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs) => outputs,
        other => panic!("matmul baseline: {other:?}"),
    };

    let flipped = flip_first_byte(&baseline);
    let mismatched = run_invariance(&mut worker, &flipped, &request, "matmul", 4, None).unwrap();

    assert_eq!(
        mismatched.status(),
        crate::correctness::oracle::OracleStatus::Fail
    );
    assert!(mismatched.bitwise_mismatches() > 0);
    assert!(
        mismatched.matched_paths().is_empty(),
        "{:?}",
        mismatched.matched_paths()
    );
}

#[cfg(feature = "parallel")]
fn eligibility_key(
    report: &crate::correctness::oracle::InvarianceReport,
    configuration: &str,
) -> String {
    let suffix = format!("+{configuration}");
    let key = report
        .matched_paths()
        .iter()
        .map(|path| crate::benchmark::configuration_key(&path.identifier()).to_string())
        .find(|key| key.ends_with(&suffix))
        .unwrap_or_else(|| panic!("{configuration} missing from {:?}", report.matched_paths()));

    let identifier = report
        .matched_paths()
        .iter()
        .find(|path| crate::benchmark::configuration_key(&path.identifier()) == key)
        .expect("key")
        .identifier();

    assert_eq!(crate::benchmark::configuration_key(&identifier), key);
    key
}

mod fault;
#[cfg(feature = "parallel")]
use fault::flip_first_byte;
