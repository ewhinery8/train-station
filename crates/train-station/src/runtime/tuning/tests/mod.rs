//! Policy validation, digests and the inert runtime wiring.

pub(super) mod hint_tests;
pub(super) mod isolated;
pub(super) mod key_tests;
pub(super) mod kit_tests_support;
pub(super) mod limits;
#[cfg(feature = "validation")]
pub(super) mod lookup;
pub(super) mod portable;
pub(super) mod probe;
pub(super) mod real;
pub(super) mod reference_tests_support;
pub(super) mod replay;
pub(super) mod residency;
pub(super) mod residue;
pub(super) mod subject_kit_tests_support;
pub(super) mod table_tests;
pub(super) mod tiled;
pub(super) mod transfer_subjects;
pub(super) mod transfer_tests;
pub(super) mod trial_hooks;
pub(super) mod trial_workers;
pub(super) mod tune;
pub(super) mod variant_teams;
pub(super) mod variants;

use std::time::Duration;

use super::digest::Fnv1a;
use super::{CatalogRevision, Rigor, TuningMode, TuningPolicy};
use crate::error::ErrorKind;
use crate::runtime::tests::support::builtin_runtime;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, CpuFeatures, Runtime};

fn rejected(policy: TuningPolicy) {
    let error = policy.validate().expect_err("inconsistent policy");
    assert_eq!(error.kind(), ErrorKind::Catalog);
    let built = Runtime::builder()
        .tuning(policy)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build();
    assert_eq!(
        built.err().expect("build rejects").kind(),
        ErrorKind::Catalog
    );
}

#[test]
fn defaults_are_the_documented_finite_budgets() {
    let policy = TuningPolicy::default();
    assert_eq!(policy, TuningPolicy::DEFAULT);
    policy.validate().expect("defaults are consistent");
    assert_eq!(
        (policy.mode(), policy.rigor()),
        (TuningMode::Automatic, Rigor::Measure)
    );
    assert_eq!((policy.minimum_reuse(), policy.candidates()), (8, 6));
    assert_eq!(policy.gate_issued_bytes(), 128 * 1024);
    assert_eq!(policy.gate_flops(), 2 * 1024 * 1024);
    assert_eq!(policy.exhaustive_candidates(), 24);
    assert_eq!(
        (
            policy.warmup_pairs(),
            policy.measured_pairs(),
            policy.confirmation_pairs()
        ),
        (1, 5, 3)
    );
    assert_eq!(policy.noise_margin_permille(), 50);
    assert_eq!(policy.trial_ceiling(), Duration::from_millis(2));
    assert_eq!(policy.session_budget(), Duration::from_millis(20));
    assert_eq!(policy.owner_budget(), Duration::from_secs(1));
    assert_eq!(policy.prepare_budget(), Duration::from_millis(250));
    assert_eq!(policy.scratch_bytes(), 16 * 1024 * 1024);
    assert_eq!(
        (policy.record_entries(), policy.record_bytes()),
        (512, 256 * 1024)
    );
    assert_eq!(policy.bucket_entries(), 64);
    assert_eq!(
        (policy.cooldown_calls(), policy.stale_period()),
        (4096, 256)
    );
    assert_eq!(
        (policy.stale_window(), policy.stale_margin_permille()),
        (4, 500)
    );
    assert_eq!(TuningMode::Explicit.as_str(), "explicit");
    assert_eq!(Rigor::Exhaustive.as_str(), "exhaustive");
}

#[test]
fn builders_replace_one_field_and_validation_accepts_the_edges() {
    let policy = TuningPolicy::new()
        .with_mode(TuningMode::Disabled)
        .with_rigor(Rigor::Estimate)
        .with_minimum_reuse(1)
        .with_candidates(24)
        .with_measured_pairs(64)
        .with_record_entries(4)
        .with_record_bytes(4)
        .with_trial_ceiling(Duration::from_millis(20));
    assert_eq!(policy.mode(), TuningMode::Disabled);
    assert_eq!(policy.candidates(), 24);
    assert_eq!(policy.owner_budget(), TuningPolicy::DEFAULT.owner_budget());
    policy.validate().expect("edges are legal");
}

#[test]
fn inconsistent_policies_fail_validation_and_build_as_catalog_errors() {
    let base = TuningPolicy::DEFAULT;
    rejected(base.with_minimum_reuse(0));
    rejected(base.with_gate_issued_bytes(0));
    rejected(base.with_gate_flops(0));
    rejected(base.with_candidates(0));
    rejected(base.with_candidates(25));
    rejected(base.with_exhaustive_candidates(65));
    rejected(base.with_measured_pairs(0));
    rejected(base.with_measured_pairs(65));
    rejected(base.with_warmup_pairs(65));
    rejected(base.with_confirmation_pairs(65));
    rejected(base.with_trial_ceiling(Duration::ZERO));
    rejected(base.with_trial_ceiling(Duration::from_millis(21)));
    rejected(base.with_session_budget(Duration::from_secs(2)));
    rejected(base.with_prepare_budget(Duration::from_millis(1)));
    rejected(base.with_noise_margin_permille(10_001));
    rejected(base.with_stale_margin_permille(0));
    rejected(base.with_record_entries(3));
    rejected(base.with_bucket_entries(0));
    rejected(base.with_record_bytes(100));
    rejected(base.with_cooldown_calls(0));
    rejected(base.with_stale_period(0));
    rejected(base.with_stale_window(0));
}

#[test]
fn the_policy_is_stored_inertly_and_forks_inherit_it() {
    let policy = TuningPolicy::DEFAULT
        .with_mode(TuningMode::Explicit)
        .with_minimum_reuse(3);
    let runtime = Runtime::builder()
        .tuning(policy)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime");

    assert_eq!(runtime.tuning_policy(), policy);
    assert_eq!(runtime.fork().tuning_policy(), policy);
    assert_eq!(builtin_runtime().tuning_policy(), TuningPolicy::DEFAULT);
}

#[test]
fn fnv1a_matches_the_published_vectors() {
    assert_eq!(Fnv1a::new().finish(), 0xcbf2_9ce4_8422_2325);
    assert_eq!(Fnv1a::new().byte(b'a').finish(), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(
        Fnv1a::new().bytes(b"foobar").finish(),
        0x8594_4171_f739_67e8
    );
    assert_ne!(
        Fnv1a::new().text("ab").text("c").finish(),
        Fnv1a::new().text("a").text("bc").finish()
    );
    assert_ne!(Fnv1a::new().optional(None), Fnv1a::new().optional(Some(0)));
}

#[test]
fn the_catalog_revision_is_stable_and_tracks_installed_identities() {
    let first = builtin_runtime();
    let second = builtin_runtime();
    let revision = first.catalog().revision();
    assert_eq!(second.catalog().revision(), revision);
    assert_eq!(first.fork().catalog().revision(), revision);
    assert_eq!(CatalogRevision::from_digest(revision.digest()), revision);
    assert_eq!(revision.to_string().len(), 16);
    // A catalog without kernels: only the CPU device is registered.
    let mut builder = Runtime::builder();
    builder.register_device(CPU_DEVICE).expect("cpu device");
    let kernelless = builder.build().expect("kernelless catalog");
    assert_ne!(kernelless.catalog().revision(), revision);

    let narrow = Runtime::builder()
        .cpu_features(CpuFeatures::NONE)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime");

    if CpuFeatures::detect() != CpuFeatures::NONE {
        assert_ne!(narrow.catalog().revision(), revision);
    }
}

#[test]
fn an_analytically_serial_call_needs_eight_times_the_bytes_but_the_same_flops() {
    use super::TuningState;
    use super::observe::SERIAL_BYTES_FACTOR;
    use crate::kernel::SelectionKind;

    let policy = TuningPolicy::new();
    let (bytes, flops) = (policy.gate_issued_bytes(), policy.gate_flops());
    let state = TuningState::new(policy);

    assert!(
        state.gate((bytes, 0, 2)).is_ok(),
        "a team at the gate is tuned"
    );
    assert_eq!(
        state.gate((bytes - 1, 0, 4)),
        Err(SelectionKind::Analytical),
        "one byte below the gate is not"
    );
    assert_eq!(state.gate((bytes, 0, 1)), Err(SelectionKind::Analytical));
    assert_eq!(
        state.gate((bytes * SERIAL_BYTES_FACTOR - 1, 0, 1)),
        Err(SelectionKind::Analytical)
    );
    assert!(state.gate((bytes * SERIAL_BYTES_FACTOR, 0, 1)).is_ok());
    assert!(
        state.gate((0, flops, 1)).is_ok(),
        "blocking can matter to a serial matmul"
    );
    assert_eq!(
        state.gate((0, flops - 1, 1)),
        Err(SelectionKind::Analytical)
    );

    let disabled = TuningState::new(policy.with_mode(TuningMode::Disabled));
    assert_eq!(
        disabled.gate((u64::MAX, u64::MAX, 8)),
        Err(SelectionKind::Disabled)
    );
}
