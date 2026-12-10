//! The F64-source table, oracle and judge against the library run in process on the same
//! fixtures, wire bytes and attributes the candidate worker receives, the executor routing, the
//! planted faults that only an F64 source can show (a narrowed gradient, a dropped real
//! projection) and the proof that the F32 shipped set is untouched.
use std::collections::BTreeSet;

use train_station::ErrorKind;

use super::super::oracle::{cast_back_wide, leaf_gradient};
use super::super::scenarios::{DETACHED, scenarios};
use super::super::scenarios_bf16::scenarios_bf16;
use super::super::scenarios_c64::scenarios_c64;
use super::super::scenarios_c128::scenarios_c128;
use super::super::scenarios_f16::scenarios_f16;
use super::super::scenarios_f64::{DIFFERENTIABLE_F64, scenarios_f64};
use super::super::seeds::{cases, ledger_rows, seed_case};
use super::super::{
    CastGradientScenario, Expected, NativeClass, Seed, Source, SourceDtype, View, named,
};
use crate::correctness::cast_gradient_typed::tests::library;
use crate::correctness::execute::cast_gradient_rows;
use crate::correctness::oracle::int_cast::Mode;
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{
    BackendKind, EncodedTensor, GradSlot, IsolatedWorker, WorkerConfiguration, WorkerOutcome,
    WorkerRole, WorkerSettings,
};

fn scenario64(stem: &str) -> &'static CastGradientScenario {
    named(&format!("cast_gradient_typed_f64_{stem}"))
        .unwrap_or_else(|| panic!("no F64 scenario {stem}"))
}

#[test]
fn the_f64_table_lists_every_target_in_every_mode_once() {
    let mut names = BTreeSet::new();

    for scenario in scenarios_f64() {
        assert!(names.insert(scenario.name()), "{}", scenario.name());
        assert_eq!(scenario.source_dtype(), SourceDtype::F64);
        assert!(scenario.name().starts_with("cast_gradient_typed_f64_"));
        assert!(std::ptr::eq(named(&scenario.name()).unwrap(), scenario));
    }

    let pairs: BTreeSet<(&str, &str)> = scenarios_f64()
        .iter()
        .map(|scenario| (scenario.target(), scenario.mode().name()))
        .collect();

    // The F64 target is the source's own dtype: that cast returns the source.
    assert_eq!(DIFFERENTIABLE_F64.len() + DETACHED.len(), 16);
    for target in DIFFERENTIABLE_F64.iter().chain(&DETACHED) {
        for mode in Mode::ALL {
            assert!(pairs.contains(&(*target, mode.name())), "{target} {mode:?}");
        }
    }

    assert!(!pairs.iter().any(|(target, _)| *target == "f64"));
    assert_eq!(pairs.len(), 16 * 3);

    // 5 targets x (3 specials + 5 layouts + 2 empties) + the C128 full-precision real part
    // + 11 detached targets x 3 modes x 7 vectors.
    assert_eq!(scenarios_f64().len(), 5 * 10 + 1 + 11 * 3 * 7);
    assert_eq!(names.len(), scenarios_f64().len());
    assert!(named("cast_gradient_typed_f64_f64_exact_vector").is_none());
    // An offset source is not a row: no F64 slice has a view adjoint.
    assert!(named("cast_gradient_typed_f64_f16_exact_slice").is_none());
}

#[test]
fn the_f64_table_covers_the_shapes_seeds_and_classes_of_the_contract() {
    for target in DIFFERENTIABLE_F64 {
        for label in [
            "scalar",
            "vector",
            "rank5",
            "expanded",
            "transposed",
            "specials",
            "empty",
            "empty_matrix",
        ] {
            scenario64(&format!("{target}_exact_{label}"));
        }

        for mode in Mode::ALL {
            scenario64(&format!("{target}_{}_specials", mode.name()));
        }
    }

    scenario64("c128_exact_full_precision_real");

    for target in DETACHED {
        let classes: Vec<ErrorKind> = scenarios_f64()
            .iter()
            .filter(|row| row.target() == target)
            .filter_map(|row| match row.expected() {
                Expected::Refused(kind) => Some(*kind),
                Expected::Gradient { .. } => None,
            })
            .collect();

        assert!(classes.contains(&ErrorKind::Gradient), "{target}");
        assert!(classes.contains(&ErrorKind::Execution), "{target}");
    }
}

#[test]
fn the_f64_detached_oracle_classes_are_pinned() {
    let class = |stem: &str| match scenario64(stem).expected() {
        Expected::Refused(kind) => *kind,
        Expected::Gradient { .. } => panic!("{stem} is differentiable"),
    };

    for target in DETACHED {
        assert_eq!(class(&format!("{target}_exact_clean")), ErrorKind::Gradient);
        assert_eq!(
            class(&format!("{target}_exact_fraction")),
            ErrorKind::Execution
        );
    }

    // Saturation clamps 1e300 and -1; Exact rejects what the integer cannot hold, and 3e38
    // fits u128 but not i128; Bool tests a nonzero value.
    assert_eq!(class("i64_saturate_huge"), ErrorKind::Gradient);
    assert_eq!(class("u8_saturate_negative"), ErrorKind::Gradient);
    assert_eq!(class("i64_exact_huge"), ErrorKind::Execution);
    assert_eq!(class("i128_exact_large"), ErrorKind::Execution);
    assert_eq!(class("u128_exact_large"), ErrorKind::Gradient);
    assert_eq!(class("u128_truncate_nan"), ErrorKind::Execution);
    assert_eq!(class("bool_truncate_huge"), ErrorKind::Gradient);
}

#[test]
fn the_f64_oracle_keeps_every_bit_of_the_cast_back() {
    let wide = 1.0 + 2f64.powi(-40);
    let lanes = cast_back_wide(&Seed::C128(vec![[wide, f64::NAN], [-0.0, 1.0]]));
    assert_eq!(lanes[0].to_bits(), wide.to_bits());
    assert_eq!(lanes[1].to_bits(), (-0.0f64).to_bits());

    // An F32 cotangent widens exactly: its subnormal and its sign survive.
    let lanes = cast_back_wide(&Seed::F32(vec![f32::from_bits(1), -0.0, f32::MAX]));
    assert_eq!(lanes[0], 2f64.powi(-149));
    assert_eq!(lanes[1].to_bits(), (-0.0f64).to_bits());
    assert_eq!(lanes[2], f64::from(f32::MAX));

    // Half patterns widen to their value; a C64 pair returns its real part.
    assert_eq!(cast_back_wide(&Seed::F16(vec![0x7bff])), [65504.0]);
    assert_eq!(cast_back_wide(&Seed::Bf16(vec![0x3f80])), [1.0]);
    assert_eq!(cast_back_wide(&Seed::C64(vec![[2.5, 9.0]])), [2.5]);

    // The F64 leaf scatter sums broadcast copies and transposes in F64.
    let source = Source::f64(&[3, 1], View::Expanded(&[3, 2]), &[0; 3]);
    let lane = 2f64.powi(-60);
    let lanes = [1.0, lane, 3.0, 4.0, 5.0, 6.0];

    assert_eq!(
        leaf_gradient(&source, &lanes),
        (vec![3, 1], vec![1.0 + lane, 7.0, 11.0])
    );
    let source = Source::f64(&[3, 2], View::Transposed, &[0; 6]);
    assert_eq!(
        leaf_gradient(&source, &lanes).1,
        vec![1.0, 3.0, 5.0, lane, 4.0, 6.0]
    );
}

#[test]
fn the_f64_wire_names_the_target_and_mode_and_carries_the_cotangent_in_its_own_type() {
    let scenario = scenario64("c128_exact_vector");
    let request = scenario.case_request("probe").unwrap();
    assert_eq!(request.attributes(), scenario.attributes());
    assert_eq!(scenario.attributes().len(), 8);
    assert_eq!(request.seed().unwrap().bytes().len(), 7 * 16);

    for (stem, width) in [
        ("f32_exact_vector", 4),
        ("f16_exact_vector", 4),
        ("bf16_exact_vector", 4),
        ("c64_exact_vector", 8),
    ] {
        let seed = scenario64(stem).seed_encoded();
        assert_eq!(seed.bytes().len(), 7 * width, "{stem}");
    }

    // The F32 result of the directional cast takes its cotangent as an F32 tensor, empty too.
    assert_eq!(
        scenario64("f32_exact_empty").seed_encoded().bytes().len(),
        0
    );
    let detached = scenario64("i8_exact_clean").seed_encoded();
    assert_eq!(detached.bytes().len(), 3 * 4);

    // The leaf is eight bytes per element.
    let fixture = scenario64("f32_exact_vector").fixture().unwrap();
    assert_eq!(fixture.tensors().len(), 1);
    let encoded = fixture.encode().unwrap();

    assert!(
        encoded
            .windows(8)
            .any(|window| window == (-2.5f64).to_le_bytes()),
        "an F64 element appears as eight bytes"
    );
}

#[test]
fn bad_f64_rows_are_refused() {
    let source = |shape: &[usize], view| {
        Source::f64(shape, view, &vec![0f64.to_bits(); shape.iter().product()])
    };
    let make = |source: Source, seed| {
        CastGradientScenario::differentiable("bad", (Mode::Exact, source), seed)
    };

    assert!(
        make(source(&[3], View::Identity), Seed::F32(vec![0.0; 2])).is_err(),
        "lane count"
    );
    assert!(
        make(source(&[2], View::Identity), Seed::F64(vec![0.0; 2])).is_err(),
        "an F64 cast of an F64 source is the source"
    );
    let mut nan = source(&[2], View::Offset(1));
    nan.bits = vec![f64::NAN.to_bits(); 2];
    assert!(make(nan, Seed::F32(vec![0.0; 2])).is_err(), "a viewed NaN");
    assert!(
        make(source(&[2], View::Offset(1)), Seed::F32(vec![0.0; 2])).is_err(),
        "a slice of a tracked F64 leaf has no view adjoint"
    );
    assert!(
        make(source(&[0], View::Identity), Seed::F32(vec![])).is_ok(),
        "an empty F32 cotangent has a wire dtype"
    );
    assert!(
        CastGradientScenario::detached("bad", "f32", (Mode::Exact, source(&[1], View::Identity)))
            .is_err()
    );

    // The same dtype is no cast of an F32 source either.
    let f32_source = Source::f32(&[1], View::Identity, &[0]);
    assert!(
        CastGradientScenario::differentiable(
            "bad",
            (Mode::Exact, f32_source),
            Seed::F32(vec![0.0])
        )
        .is_err()
    );
}

#[test]
fn the_f32_shipped_set_is_untouched_by_the_f64_table() {
    assert_eq!(scenarios().len(), 252);
    assert!(
        scenarios()
            .iter()
            .all(|row| row.name().starts_with("cast_gradient_typed_f32_"))
    );

    // The shipped set is the F32, F64, F16, BF16, C64 then C128 table, one case and one ledger row per
    // scenario, filed at order 1 on the cast path with the source dtype as the row's dtype.
    let total = scenarios().len()
        + scenarios_f64().len()
        + scenarios_f16().len()
        + scenarios_bf16().len()
        + scenarios_c64().len()
        + scenarios_c128().len();

    assert_eq!(cases().len(), total);
    assert_eq!(ledger_rows().len(), total);

    for (rows, dtype) in [
        (&ledger_rows()[..252], "f32"),
        (&ledger_rows()[252..534], "f64"),
        (&ledger_rows()[534..820], "f16"),
        (&ledger_rows()[820..1139], "bf16"),
        (&ledger_rows()[1139..1523], "c64"),
        (&ledger_rows()[1523..], "c128"),
    ] {
        assert!(rows.iter().all(|row| row.dtype() == dtype));
    }

    for case in &cases()[252..534] {
        assert_eq!(case.family, "cast_int");
        assert_eq!(case.derivative_order, 1);
        assert!(case.scenario.starts_with("cast_gradient_typed_f64_"));
    }
}

/// The oracle, the judge and the table equal the library on every F64-source scenario.
#[test]
fn every_f64_scenario_matches_the_library() {
    for scenario in scenarios_f64() {
        let outcome = library(scenario);
        let verdict = scenario.judge(&outcome);
        assert_eq!(verdict.state, Ok(()), "{}", scenario.name());
        assert_eq!(verdict.values, Ok(()), "{}", scenario.name());
    }
}

#[test]
fn the_f64_executor_rows_pass_on_the_library_and_decline_a_foreign_case() {
    for scenario in scenarios_f64().iter().step_by(5) {
        let case = seed_case(scenario);
        let rows = cast_gradient_rows(&case, scenario, (&library(scenario), None));
        // The native row is inconclusive without a reference; the candidate's two pass.
        assert_eq!(
            rows.len(),
            2 + usize::from(NativeClass::of(scenario).has_reference())
        );
        assert!(
            rows.iter()
                .filter(|row| row.kind != CheckKind::Vjp)
                .all(|row| row.status == CheckStatus::Pass),
            "{}",
            scenario.name()
        );
    }

    let scenario = scenario64("f16_exact_vector");
    let mut case = seed_case(scenario);
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_ok());
    case.fixture = scenario64("f16_exact_scalar").fixture().unwrap();
    assert!(crate::correctness::execute::cast_gradient_scenario(&case).is_err());
}

pub(in super::super) fn gradient_of(outcome: &WorkerOutcome) -> &EncodedTensor {
    let WorkerOutcome::Checked { grads, .. } = outcome else {
        panic!("a checked outcome");
    };
    let [GradSlot::Defined(grad)] = grads.as_slice() else {
        panic!("one defined gradient");
    };

    grad
}

pub(in super::super) fn with_gradient(outcome: &WorkerOutcome, bytes: Vec<u8>) -> WorkerOutcome {
    let WorkerOutcome::Checked {
        outputs,
        grads: _,
        paths,
    } = outcome
    else {
        panic!("a checked outcome");
    };
    let grad = gradient_of(outcome);

    WorkerOutcome::Checked {
        outputs: outputs.clone(),
        grads: vec![GradSlot::Defined(EncodedTensor::new(
            grad.shape().to_vec(),
            bytes,
        ))],
        paths: paths.clone(),
    }
}

pub(in super::super) fn accepted(scenario: &CastGradientScenario, outcome: &WorkerOutcome) -> bool {
    let verdict = scenario.judge(outcome);

    verdict.state.is_ok() && verdict.values.is_ok()
}

#[test]
fn an_f64_gradient_with_a_wrong_lane_width_or_dropped_projection_is_rejected() {
    for stem in [
        "f32_exact_specials",
        "f16_exact_specials",
        "c64_exact_specials",
        "c128_exact_full_precision_real",
        "bf16_exact_expanded",
    ] {
        let scenario = scenario64(stem);
        let outcome = library(scenario);
        assert!(accepted(scenario, &outcome), "{stem}");
        let grad = gradient_of(&outcome).clone();

        for lane in 0..grad.bytes().len() / 8 {
            let mut bytes = grad.bytes().to_vec();
            bytes[lane * 8] ^= 1;
            let lane_is_nan =
                f64::from_le_bytes(grad.bytes()[lane * 8..lane * 8 + 8].try_into().unwrap())
                    .is_nan();

            // Any NaN equals any NaN: flipping a payload bit of a NaN lane is no fault.
            assert_eq!(
                accepted(scenario, &with_gradient(&outcome, bytes)),
                lane_is_nan,
                "{stem} lane {lane}"
            );
        }

        // The F32 gradient a narrowed cast-back would publish.
        let narrowed: Vec<u8> = grad
            .bytes()
            .as_chunks::<8>()
            .0
            .iter()
            .flat_map(|lane| (f64::from_le_bytes(*lane) as f32).to_le_bytes())
            .collect();

        assert!(
            !accepted(scenario, &with_gradient(&outcome, narrowed)),
            "{stem} f32 width"
        );
    }

    // A gradient narrowed through F32 and widened back keeps the width but loses the low bits
    // of an F64 cotangent.
    let scenario = scenario64("c128_exact_full_precision_real");
    let outcome = library(scenario);
    let rounded: Vec<u8> = gradient_of(&outcome)
        .bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .flat_map(|lane| f64::from(f64::from_le_bytes(*lane) as f32).to_le_bytes())
        .collect();

    assert!(!accepted(scenario, &with_gradient(&outcome, rounded)));

    // A dropped real projection returns the imaginary component (5.5 on every lane).
    for stem in ["c64_exact_vector", "c128_exact_vector"] {
        let scenario = scenario64(stem);
        let outcome = library(scenario);
        let lanes = gradient_of(&outcome).bytes().len() / 8;
        let imaginary: Vec<u8> = (0..lanes).flat_map(|_| 5.5f64.to_le_bytes()).collect();

        assert!(
            !accepted(scenario, &with_gradient(&outcome, imaginary)),
            "{stem}"
        );
    }
}

pub(in super::super) fn candidate_binary() -> std::path::PathBuf {
    let mut path = std::env::current_exe().expect("test executable");
    path.pop();
    path.pop();
    path.push("train-station-candidate");

    path
}

/// The routed executor and the seeded wire through a real candidate worker process, on every
/// scenario of a table: the candidate's checks pass (the native row is not judged).
pub(in super::super) fn run_through_candidate(scenarios: &[CastGradientScenario]) {
    let configuration = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();

    let mut worker = IsolatedWorker::spawn(&candidate_binary(), configuration).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();
    let mut reference = None;

    for scenario in scenarios {
        let case = seed_case(scenario);

        let rows = crate::correctness::execute::run_case(
            (&mut worker, &mut reference),
            &case,
            (false, None),
        )
        .unwrap();

        assert!(
            rows.iter()
                .filter(|row| row.kind != CheckKind::Vjp)
                .all(|row| row.status == CheckStatus::Pass),
            "{}: {:?}",
            scenario.name(),
            rows.iter()
                .map(|row| row.reason.clone())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
#[ignore = "requires a built train-station-candidate beside the test executable"]
fn f64_cast_gradient_routing_runs_through_the_candidate_worker() {
    run_through_candidate(scenarios_f64());
}
