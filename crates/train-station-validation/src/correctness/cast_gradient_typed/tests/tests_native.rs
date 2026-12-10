//! Native observations of the cast gradient of every source dtype: every scenario's seeded request runs
//! through a real reference worker (LibTorch `Tensor::to` and its autograd backward) and the
//! outcome is judged against the scenario's independent expectation. The printed lines are the
//! evidence the shipped native classes record; nothing here counts as a pass.
#![allow(clippy::print_stdout)]
use std::path::PathBuf;

use std::collections::BTreeSet;

use super::super::scenarios::scenarios;
use super::super::scenarios_bf16::scenarios_bf16;
use super::super::scenarios_c64::scenarios_c64;
use super::super::scenarios_c128::scenarios_c128;
use super::super::scenarios_f16::scenarios_f16;
use super::super::scenarios_f64::scenarios_f64;
use super::super::seeds::{cases, ledger_rows, seed_case, shipped};
use super::super::{CastGradientScenario, Expected, NativeClass, named};
use crate::ValidationErrorKind;
use crate::correctness::cast_gradient_typed::tests::library;
use crate::correctness::execute::cast_gradient_rows;
use crate::correctness::{CheckKind, CheckStatus, ObligationKind, ReferenceNote, shipping_ledger};
use crate::worker::{
    BackendKind, GradSlot, IsolatedWorker, WorkerConfiguration, WorkerOutcome, WorkerRole,
    WorkerSettings,
};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn spawn(role: WorkerRole, binary: &str) -> IsolatedWorker {
    let root = root();
    let shim = root.join("target/validation-native");
    let mut command = std::process::Command::new(root.join("target/debug").join(binary));
    command.env(
        "LD_LIBRARY_PATH",
        format!(
            "{}:{}",
            shim.display(),
            root.join("libtorch/libtorch/lib").display()
        ),
    );
    let settings = WorkerSettings::DEFAULT.with_timeout_milliseconds(60_000);
    let configuration = WorkerConfiguration::new(role, BackendKind::Cpu, settings).unwrap();
    let mut worker = IsolatedWorker::from_command(command, configuration).unwrap();
    worker.handshake(role).unwrap();

    worker
}

fn summary(outcome: &WorkerOutcome) -> String {
    match outcome {
        WorkerOutcome::Checked { outputs, grads, .. } => format!(
            "checked result_bytes={} grads={}",
            outputs.first().map_or(0, |output| output.bytes().len()),
            grads.len()
        ),
        WorkerOutcome::Failure {
            kind,
            operation_kind,
            message,
            ..
        } => format!(
            "refused {kind:?}/{operation_kind:?}: {}",
            message.lines().next().unwrap_or("")
        ),
        other => format!("{other:?}"),
    }
}

/// One line per scenario: the candidate's and the native outcome judged against the scenario.
#[test]
#[ignore = "requires built candidate and reference workers beside the rebuilt native shim"]
fn native_cast_gradient_observations() {
    let mut candidate = spawn(WorkerRole::Candidate, "train-station-candidate");
    let mut reference = spawn(WorkerRole::Reference, "train-station-reference");

    for scenario in shipped() {
        let request = scenario.case_request("cast-gradient-native").unwrap();
        let own = candidate.execute(&request).unwrap();
        let native = reference.execute(&request).unwrap();
        let verdict = scenario.judge(&native);

        assert!(
            NativeClass::of(scenario).holds(scenario, &native),
            "{} left its recorded class {:?}: {}",
            scenario.name(),
            NativeClass::of(scenario),
            summary(&native)
        );
        println!(
            "cast_gradient_native\t{}\tcandidate_state={}\tnative_state={}\tnative_values={}\tnative=[{}]",
            scenario.name(),
            scenario.judge(&own).state.is_ok(),
            verdict.state.is_ok(),
            verdict.values.is_ok(),
            summary(&native)
        );

        if let Err(reason) = &verdict.values {
            println!("cast_gradient_native_detail\t{}\t{reason}", scenario.name());
        }
    }

    candidate.shutdown().unwrap();
    reference.shutdown().unwrap();
}

fn count(table: &'static [CastGradientScenario], class: NativeClass) -> usize {
    table
        .iter()
        .filter(|scenario| NativeClass::of(scenario) == class)
        .count()
}

fn scenario_named(name: &str) -> &'static CastGradientScenario {
    named(&format!("cast_gradient_typed_f32_{name}")).expect("a table row")
}

pub(in super::super) fn setup_refusal() -> WorkerOutcome {
    WorkerOutcome::Failure {
        kind: ValidationErrorKind::Setup,
        message: "cast mode has no LibTorch equivalent for this dtype pair".to_string(),
        operation_kind: None,
        mutation_atomic: false,
    }
}

/// Every scenario has one class: the differentiable rows agree (but for a half leaf's wide
/// cotangents that LibTorch rounds twice), and of the detached rows the
/// `Truncate` ones (a LibTorch scalar type) return no gradient and the rest have no analogue.
/// The F32 table has 54, 54 and 144; the F64 table 51, 63 and 168 (its C128 row is one more
/// differentiable row and each detached target has seven vectors); the F16 table 47 agreeing, 8
/// double-rounding, 63 and 168 (the F64 and C128 specials in three modes and the two
/// double-rounding rows are the eight); the BF16 table 47, 8, 72 and 192 (the same eight, and
/// each detached target has eight vectors); the C64 table 54, 0, 90 and 240 (five targets x 11
/// rows, the specials in every mode and the component-rounding row; each detached target has ten
/// vectors, and a complex leaf has no double-rounding class: an F64 or C128 cotangent rounds
/// once to F32 on both sides); the C128 table 55, 0, 126 and 336 (five targets x 11 rows, the
/// widened-components row and the exact-F64 row; each detached target has fourteen vectors, and
/// every cotangent widens exactly to the C128 leaf, so there is no double-rounding class).
#[test]
fn every_scenario_has_one_recorded_class() {
    assert_eq!(scenarios().len(), 252);
    assert_eq!(scenarios_f64().len(), 282);
    assert_eq!(scenarios_f16().len(), 286);
    assert_eq!(scenarios_bf16().len(), 319);
    assert_eq!(scenarios_c64().len(), 384);
    assert_eq!(scenarios_c128().len(), 517);

    for (table, counts) in [
        (scenarios(), (54, 0, 54, 144)),
        (scenarios_f64(), (51, 0, 63, 168)),
        (scenarios_f16(), (47, 8, 63, 168)),
        (scenarios_bf16(), (47, 8, 72, 192)),
        (scenarios_c64(), (54, 0, 90, 240)),
        (scenarios_c128(), (55, 0, 126, 336)),
    ] {
        assert_eq!(count(table, NativeClass::Agrees), counts.0);
        assert_eq!(count(table, NativeClass::DoubleRounds), counts.1);
        assert_eq!(count(table, NativeClass::NoGradient), counts.2);
        assert_eq!(count(table, NativeClass::NoAnalogue), counts.3);
    }

    for scenario in shipped() {
        let class = NativeClass::of(scenario);
        let detached = super::super::scenarios::DETACHED.contains(&scenario.target());

        assert_eq!(
            matches!(class, NativeClass::Agrees | NativeClass::DoubleRounds),
            !detached,
            "{}",
            scenario.name()
        );

        let wide = matches!(scenario.target(), "i128" | "u128");
        let truncate = scenario.name().contains("_truncate_");
        assert_eq!(
            class == NativeClass::NoAnalogue,
            detached && (wide || !truncate),
            "{}",
            scenario.name()
        );
    }
}

/// The ledger rows mirror the classes: parity, a divergence with a reference, a divergence
/// without one, with the native check on exactly the rows that have a reference.
#[test]
fn ledger_rows_follow_the_classes() {
    let rows = ledger_rows();
    let ids: BTreeSet<&str> = rows.iter().map(|row| row.id()).collect();
    assert_eq!(rows.len(), 2040);
    assert_eq!(ids.len(), 2040);

    for (scenario, row) in shipped().zip(&rows) {
        let class = NativeClass::of(scenario);
        let (kind, reference) = match class {
            NativeClass::Agrees => (ObligationKind::SupportedDomain, ReferenceNote::Available),
            NativeClass::DoubleRounds | NativeClass::NoGradient => (
                ObligationKind::WorkspaceDivergence,
                ReferenceNote::Available,
            ),
            NativeClass::NoAnalogue => (
                ObligationKind::WorkspaceDivergence,
                ReferenceNote::Unavailable,
            ),
        };

        assert_eq!(row.kind(), kind, "{}", scenario.name());
        assert_eq!(row.reference(), reference, "{}", scenario.name());
        assert_eq!(
            row.checks().contains(&CheckKind::Vjp),
            class.has_reference(),
            "{}",
            scenario.name()
        );
        assert_eq!(
            (row.family(), row.derivative_order(), row.dtype()),
            ("cast_int", 1, scenario.source_dtype().name())
        );
        assert_eq!(row.scenario(), scenario.name());
    }
}

/// The shipped cases carry their own obligation, are never forced, and the shipping ledger
/// holds every row beside the forward `cast_int` rows.
#[test]
fn cases_and_the_shipping_ledger_carry_every_row() {
    let ledger = shipping_ledger();
    let shipped: BTreeSet<&str> = ledger.rows().iter().map(|row| row.id()).collect();

    for (case, row) in cases().iter().zip(ledger_rows()) {
        assert_eq!(case.obligation_ids, [row.id().to_string()]);
        assert_eq!(case.derivative_order, 1);
        assert!(case.force_path.is_none() && !case.gap);
        assert_eq!(case.checks, row.checks());
        assert!(shipped.contains(row.id()), "{}", case.scenario);
    }

    let forward = ledger
        .for_family("cast_int")
        .filter(|row| row.derivative_order() == 0)
        .count();
    assert!(forward > 0);
    assert_eq!(ledger.for_family("cast_int").count(), forward + 2040);
}

/// The class check on synthetic outcomes: each class holds on its own native answer and on no
/// other.
#[test]
fn the_class_check_accepts_only_its_own_native_answer() {
    let agrees = scenario_named("f16_exact_vector");
    let own = library(agrees);
    assert!(NativeClass::Agrees.holds(agrees, &own));
    assert!(!NativeClass::Agrees.holds(agrees, &setup_refusal()));
    let wrong = scenario_named("f16_exact_scalar");
    assert!(!NativeClass::Agrees.holds(agrees, &library(wrong)));

    let truncating = scenario_named("i32_truncate_fraction");
    let no_gradient = WorkerOutcome::Checked {
        outputs: vec![crate::worker::EncodedTensor::new(vec![3], vec![0; 12])],
        grads: vec![GradSlot::Unused],
        paths: Vec::new(),
    };
    assert_eq!(NativeClass::of(truncating), NativeClass::NoGradient);
    assert!(NativeClass::NoGradient.holds(truncating, &no_gradient));
    assert!(!NativeClass::NoGradient.holds(truncating, &setup_refusal()));
    assert!(!NativeClass::NoGradient.holds(truncating, &library(agrees)));

    let exact = scenario_named("i32_exact_fraction");
    assert_eq!(NativeClass::of(exact), NativeClass::NoAnalogue);
    assert!(NativeClass::NoAnalogue.holds(exact, &setup_refusal()));
    assert!(!NativeClass::NoAnalogue.holds(exact, &no_gradient));
}

/// The `Vjp` row carries the native class: pass inside it, fail outside it, inconclusive
/// without a reference; the candidate's rows do not depend on the native outcome.
#[test]
fn the_vjp_row_judges_the_native_outcome_against_its_class() {
    let scenario = scenario_named("f16_exact_vector");
    let case = seed_case(scenario);
    let own = library(scenario);
    let status_of = |native: Option<&WorkerOutcome>| {
        let rows = cast_gradient_rows(&case, scenario, (&own, native));
        assert_eq!(rows.len(), 3);
        for row in rows.iter().filter(|row| row.kind != CheckKind::Vjp) {
            assert_eq!(row.status, CheckStatus::Pass);
        }
        rows.iter()
            .find(|row| row.kind == CheckKind::Vjp)
            .unwrap()
            .status
    };
    assert_eq!(status_of(Some(&own)), CheckStatus::Pass);
    assert_eq!(status_of(Some(&setup_refusal())), CheckStatus::Fail);
    assert_eq!(status_of(None), CheckStatus::Inconclusive);

    let analogue = scenario_named("i64_saturate_clean");
    let case = seed_case(analogue);
    let rows = cast_gradient_rows(&case, analogue, (&library(analogue), None));
    assert!(rows.iter().all(|row| row.kind != CheckKind::Vjp));
}

/// The F64-source classes hold on their own native answer and on no other, including the
/// directional F64-to-F32 pair (it agrees like every other float target), and a native
/// gradient narrowed to F32 width is outside the `Agrees` class.
#[test]
fn the_f64_class_check_accepts_only_its_own_native_answer() {
    let scenario64 =
        |name: &str| named(&format!("cast_gradient_typed_f64_{name}")).expect("an F64 table row");

    for target in ["f32", "f16", "bf16", "c64", "c128"] {
        let scenario = scenario64(&format!("{target}_exact_vector"));
        assert_eq!(NativeClass::of(scenario), NativeClass::Agrees);
        assert!(NativeClass::Agrees.holds(scenario, &library(scenario)));
        assert!(!NativeClass::Agrees.holds(scenario, &setup_refusal()));
    }
    let agrees = scenario64("f32_exact_vector");
    let narrowed = {
        let WorkerOutcome::Checked {
            outputs,
            grads: _,
            paths,
        } = library(agrees)
        else {
            panic!("a checked outcome");
        };
        WorkerOutcome::Checked {
            outputs,
            grads: vec![GradSlot::Defined(crate::worker::EncodedTensor::new(
                vec![3],
                vec![0; 12],
            ))],
            paths,
        }
    };
    assert!(!NativeClass::Agrees.holds(agrees, &narrowed));

    let truncating = scenario64("i32_truncate_fraction");
    let no_gradient = WorkerOutcome::Checked {
        outputs: vec![crate::worker::EncodedTensor::new(vec![3], vec![0; 12])],
        grads: vec![GradSlot::Unused],
        paths: Vec::new(),
    };
    assert_eq!(NativeClass::of(truncating), NativeClass::NoGradient);
    assert!(NativeClass::NoGradient.holds(truncating, &no_gradient));
    assert!(!NativeClass::NoGradient.holds(truncating, &setup_refusal()));

    let exact = scenario64("i32_exact_fraction");
    let wide = scenario64("u128_truncate_clean");
    assert_eq!(NativeClass::of(exact), NativeClass::NoAnalogue);
    assert_eq!(NativeClass::of(wide), NativeClass::NoAnalogue);
    assert!(NativeClass::NoAnalogue.holds(exact, &setup_refusal()));
    assert!(!NativeClass::NoAnalogue.holds(wide, &no_gradient));
}

/// The F16-source classes hold on their own native answer and on no other, and a native
/// gradient left at F32 width (four bytes a lane for a half leaf) is outside `Agrees`.
#[test]
fn the_f16_class_check_accepts_only_its_own_native_answer() {
    let scenario16 =
        |name: &str| named(&format!("cast_gradient_typed_f16_{name}")).expect("an F16 table row");

    for target in ["f32", "f64", "bf16", "c64", "c128"] {
        let scenario = scenario16(&format!("{target}_exact_vector"));
        assert_eq!(NativeClass::of(scenario), NativeClass::Agrees);
        assert!(NativeClass::Agrees.holds(scenario, &library(scenario)));
        assert!(!NativeClass::Agrees.holds(scenario, &setup_refusal()));
    }
    let agrees = scenario16("f32_exact_vector");
    let widened = {
        let WorkerOutcome::Checked {
            outputs,
            grads: _,
            paths,
        } = library(agrees)
        else {
            panic!("a checked outcome");
        };
        WorkerOutcome::Checked {
            outputs,
            grads: vec![GradSlot::Defined(crate::worker::EncodedTensor::new(
                vec![3],
                vec![0; 12],
            ))],
            paths,
        }
    };
    assert!(!NativeClass::Agrees.holds(agrees, &widened));

    let truncating = scenario16("i32_truncate_fraction");
    let no_gradient = WorkerOutcome::Checked {
        outputs: vec![crate::worker::EncodedTensor::new(vec![3], vec![0; 12])],
        grads: vec![GradSlot::Unused],
        paths: Vec::new(),
    };
    assert_eq!(NativeClass::of(truncating), NativeClass::NoGradient);
    assert!(NativeClass::NoGradient.holds(truncating, &no_gradient));
    assert!(!NativeClass::NoGradient.holds(truncating, &setup_refusal()));

    let exact = scenario16("i32_exact_fraction");
    let wide = scenario16("u128_truncate_clean");
    assert_eq!(NativeClass::of(exact), NativeClass::NoAnalogue);
    assert_eq!(NativeClass::of(wide), NativeClass::NoAnalogue);
    assert!(NativeClass::NoAnalogue.holds(exact, &setup_refusal()));
    assert!(!NativeClass::NoAnalogue.holds(wide, &no_gradient));
}

/// The library's outcome for `scenario` with the half gradient lanes replaced by `expected`'s.
pub(in super::super) fn outcome_with(
    scenario: &CastGradientScenario,
    expected: &Expected,
) -> WorkerOutcome {
    let Expected::Gradient { bits, .. } = expected else {
        panic!("a gradient expectation");
    };
    let WorkerOutcome::Checked {
        outputs,
        grads,
        paths,
    } = library(scenario)
    else {
        panic!("a checked outcome");
    };
    let [GradSlot::Defined(grad)] = grads.as_slice() else {
        panic!("a defined gradient");
    };
    let bytes = bits
        .iter()
        .flat_map(|&lane| (lane as u16).to_le_bytes())
        .collect();

    WorkerOutcome::Checked {
        outputs,
        grads: vec![GradSlot::Defined(crate::worker::EncodedTensor::new(
            grad.shape().to_vec(),
            bytes,
        ))],
        paths,
    }
}

/// LibTorch builds a half from a float, so a wide cotangent of an F16 leaf rounds twice. The
/// class is exactly the eight rows whose two roundings differ on some lane (the F64 and C128
/// specials in three modes, the two double-rounding rows); it holds on the two-step gradient
/// and on no other, in particular not on the workspace's single rounding, and every other F16
/// row with a wide cotangent agrees because the roundings coincide.
#[test]
fn the_f16_double_rounding_class_holds_on_the_two_step_gradient_only() {
    let names: BTreeSet<String> = scenarios_f16()
        .iter()
        .filter(|scenario| NativeClass::of(scenario) == NativeClass::DoubleRounds)
        .map(CastGradientScenario::name)
        .collect();
    let expected: BTreeSet<String> = ["f64", "c128"]
        .iter()
        .flat_map(|target| {
            [
                "exact_specials",
                "truncate_specials",
                "saturate_specials",
                "exact_double_rounding",
            ]
            .map(|row| format!("cast_gradient_typed_f16_{target}_{row}"))
        })
        .collect();
    assert_eq!(names, expected);

    for name in &names {
        let scenario = named(name).unwrap();
        let two_step = scenario.narrowed_through_f32().unwrap();
        assert_ne!(&two_step, scenario.expected(), "{name}");

        // The workspace's single rounding is its own expectation, not the native class.
        let single = library(scenario);
        assert!(scenario.judge(&single).values.is_ok(), "{name}");
        assert!(
            !NativeClass::DoubleRounds.holds(scenario, &single),
            "{name}"
        );

        // The two-step gradient is the class and not the workspace's expectation.
        let native = outcome_with(scenario, &two_step);
        assert!(NativeClass::DoubleRounds.holds(scenario, &native), "{name}");
        assert!(!NativeClass::Agrees.holds(scenario, &native), "{name}");
        assert!(!NativeClass::DoubleRounds.holds(scenario, &setup_refusal()));
    }
    // Rows whose roundings coincide have no two-step expectation.
    for stem in [
        "f64_exact_vector",
        "c128_exact_vector",
        "f32_exact_specials",
    ] {
        let scenario = named(&format!("cast_gradient_typed_f16_{stem}")).unwrap();
        assert!(scenario.narrowed_through_f32().is_none(), "{stem}");
        assert_eq!(NativeClass::of(scenario), NativeClass::Agrees, "{stem}");
    }
}
