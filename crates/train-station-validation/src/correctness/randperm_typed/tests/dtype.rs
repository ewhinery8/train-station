use train_station::kernel::DispatchMode;
use train_station::runtime::CpuExecutionOptions;
use train_station::{BuiltinCpuProvider, Runtime};

use crate::contract::{ConstructionWords, RangeKind};
use crate::correctness::arange_typed::Expected;
use crate::correctness::randperm_typed::{RandpermScenario, dtypes, ledger_rows, seed_case};
use crate::worker::{EncodedTensor, WorkerOutcome};
use crate::{ValidationError, ValidationErrorKind};

fn actual(scenario: &RandpermScenario) -> WorkerOutcome {
    match dtypes::candidate(scenario.wire(), &[]) {
        Ok(tensors) => crate::worker::process::encode_outputs(&tensors).unwrap(),
        Err(error) => failure(error),
    }
}

fn failure(error: ValidationError) -> WorkerOutcome {
    WorkerOutcome::Failure {
        kind: error.kind(),
        message: error.message().into(),
        operation_kind: error.operation_kind(),
        mutation_atomic: error.mutation_atomic(),
    }
}

fn payload(count: u64, bytes: Vec<u8>) -> WorkerOutcome {
    WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![count], bytes)])
}

#[test]
fn i32_permutations_have_exact_oracles_dtype_obligations_and_registry_wiring() {
    let rows = ledger_rows();
    for (scenario, _) in dtypes::shipped() {
        assert_eq!(
            RandpermScenario::decode(&scenario.wire().encode()).unwrap(),
            *scenario
        );
        assert!(scenario.judge(&actual(scenario)), "{}", scenario.name());
        assert!(
            scenario.judge(&crate::correctness::randperm_typed::tests::library(
                scenario
            )),
            "{}",
            scenario.name()
        );
        let case = seed_case(scenario);
        let row = rows
            .iter()
            .find(|row| row.id() == case.obligation_ids[0])
            .unwrap();
        assert_eq!(row.dtype(), "i32");
        assert_eq!(case.derivative_order, 0);
        if let Expected::Values { count, bytes } = &scenario.expected {
            assert!(scenario.judge_distribution(&payload(*count as u64, bytes.clone())));
        }
    }
}

#[test]
fn i32_permutation_checker_rejects_duplicates_out_of_range_values_and_wrong_storage_width() {
    let scenario = RandpermScenario::with_dtype((23, 7), 257, RangeKind::I32).unwrap();
    let Expected::Values { bytes, .. } = &scenario.expected else {
        panic!("values case")
    };

    let mut duplicate = bytes.clone();
    duplicate[..4].copy_from_slice(&bytes[4..8]);
    assert!(!scenario.judge(&payload(257, duplicate.clone())));
    assert!(!scenario.judge_distribution(&payload(257, duplicate)));

    for bad in [-1i32, 257] {
        let mut outside = bytes.clone();
        outside[..4].copy_from_slice(&bad.to_le_bytes());
        assert!(!scenario.judge_distribution(&payload(257, outside)));
    }

    assert!(!scenario.judge(&payload(257, bytes[..bytes.len() - 1].to_vec())));
    assert!(!scenario.judge_distribution(&payload(257, bytes[..bytes.len() - 1].to_vec())));

    let wide = RandpermScenario::new((23, 7), 257).unwrap();
    let Expected::Values { bytes, .. } = wide.expected else {
        panic!("values case")
    };
    assert!(!scenario.judge(&payload(257, bytes.clone())));
    assert!(!scenario.judge_distribution(&payload(257, bytes)));
}

#[test]
fn dtype_wire_preserves_unused_words_and_rejects_unsupported_dtypes() {
    for kind in [
        RangeKind::I64,
        RangeKind::I32,
        RangeKind::I8,
        RangeKind::U8,
        RangeKind::I16,
        RangeKind::F32,
        RangeKind::F64,
        RangeKind::F16,
        RangeKind::Bf16,
    ] {
        let scenario = RandpermScenario::with_dtype((23, 7), 0, kind).unwrap();
        assert_eq!(
            RandpermScenario::decode(&scenario.wire().encode()).unwrap(),
            scenario
        );
    }
    for code in [
        2,
        u64::from(RangeKind::I64.code()),
        8,
        10,
        11,
        12,
        13,
        16,
        17,
        18,
        u64::MAX,
    ] {
        let words = ConstructionWords([0, 23, 7, 0, 0, code]);
        assert_eq!(
            RandpermScenario::decode(&words.encode())
                .unwrap_err()
                .kind(),
            ValidationErrorKind::Setup,
            "{code}"
        );
    }
    for index in [3, 4] {
        let mut words = [0, 23, 7, 0, 0, u64::from(RangeKind::I32.code())];
        words[index] = 1;
        assert!(RandpermScenario::decode(&ConstructionWords(words).encode()).is_err());
    }
}

#[test]
fn i32_shuffle_uses_the_serial_path_with_a_larger_worker_budget() {
    let scenario = RandpermScenario::with_dtype((23, 7), 65_537, RangeKind::I32).unwrap();

    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            ("randperm_cpu", "splitmix-substreams-v1"),
            ("serial-scalar-cleanup", 1),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    assert!(scenario.judge(&runtime.enter(|| actual(&scenario))));
    assert!(
        runtime
            .selected_paths()
            .iter()
            .any(|path| path.workers() == 1)
    );
}

#[test]
fn f64_perm_rejects_an_index_beyond_consecutive_integer_precision() {
    let count = (1 << 53) + 2;
    let scenario = RandpermScenario::with_dtype((23, 7), count, RangeKind::F64).unwrap();
    assert_eq!(
        scenario.expected_error(),
        Some(train_station::ErrorKind::Shape)
    );
    assert!(scenario.judge(&actual(&scenario)));
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn randperm_libtorch_probe_checks_bijections_counter_divergence_and_index_overflow() {
    for (scenario, class) in dtypes::shipped().iter().chain(dtypes::answered_shipped()) {
        let request = scenario.case_request("randperm-dtype-probe").unwrap();
        let native =
            crate::worker::probe_native_case(&request, crate::worker::ProtocolLimits::default())
                .unwrap_or_else(failure);
        assert!(
            scenario.native_holds(*class, &native),
            "{}: {class:?} {native:?}",
            scenario.name()
        );
    }
}
