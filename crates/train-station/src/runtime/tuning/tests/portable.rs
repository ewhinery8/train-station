//! Portable timing evidence must belong to the implementation being selected.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use crate::kernel::{KernelFeature, KernelSpec, SelectionKind};
use crate::operation::Numerics;
use crate::runtime::{
    CpuFeatures, Provider, ProviderIdentity,
    tuning::tests::kit_tests_support::{
        BASE, FAST, ProbeKernel, ProbeProvider, eager, fake_clock, last, probe, tune,
    },
    tuning::tests::transfer_tests::reseal,
    tuning::{ImportOutcome, TuningDecline},
};
use crate::{BuiltinCpuProvider, Runtime, RuntimeBuilder, TensorError};

const NUMEL: usize = 64;
const FIRST: &str = "train-station-tests::portable-first";
const SECOND: &str = "train-station-tests::portable-second";

struct PlanProvider;

impl crate::plan::Generator for PlanProvider {
    fn generate(
        &self,
        _: &crate::plan::GenerationRequest<'_>,
    ) -> Result<crate::plan::Generation, TensorError> {
        Ok(crate::plan::Generation::Declined("identity control"))
    }
}

// SAFETY: this identity control always declines without accessing operands or effects.
unsafe impl crate::plan::Lowering for PlanProvider {
    fn lower(
        &self,
        _: crate::plan::Region<'_>,
        _: &Runtime,
    ) -> Result<Option<crate::plan::Plan>, TensorError> {
        Ok(None)
    }
}

fn plan_builder(provider: ProviderIdentity, lowering: bool) -> RuntimeBuilder {
    let mut builder = builder::<0>(Some(FIRST), "1.0.0");

    if lowering {
        builder
            .register_lowering(
                crate::plan::LoweringSpec {
                    identity: crate::plan::LoweringIdentity {
                        name: "identity-control",
                        version: "1",
                    },
                    provider,
                    priority: 200,
                },
                PlanProvider,
            )
            .expect("lowering");
    } else {
        builder
            .register_generator(
                crate::plan::GeneratorSpec {
                    identity: crate::plan::GeneratorIdentity {
                        name: "identity-control",
                        version: "1",
                    },
                    provider,
                    priority: 200,
                },
                PlanProvider,
            )
            .expect("generator");
    }

    builder
}

#[test]
fn portable_timing_checks_generator_and_lowering_provider_assignments() {
    let identity = ProviderIdentity::of::<PlanProvider>("1").with_portable_name(SECOND);
    for lowering in [false, true] {
        let source = plan_builder(identity, lowering).build().expect("source");
        tune(&source, NUMEL, 300);
        assert_eq!(source.tuning_stats().measured(), 1);
        let blob = source.export_tuning();
        let fresh = plan_builder(identity, lowering).build().expect("fresh");
        assert_eq!(fresh.import_tuning(&blob).accepted(), 1);
        assert_eq!(
            last(&probe::<0>(&fresh, NUMEL)).selection(),
            SelectionKind::Measured
        );
        assert_eq!(fresh.tuning_stats().trial_runs(), 0);

        let mut old = blob.clone();
        old[8..10].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(
            fresh.import_tuning(&reseal(old)).outcome(),
            ImportOutcome::Stale
        );
        let other_role = plan_builder(identity, !lowering)
            .build()
            .expect("other role");
        assert_eq!(
            other_role
                .import_tuning(&matching_revision(&blob, &other_role))
                .outcome(),
            ImportOutcome::Stale
        );

        for changed in [
            ProviderIdentity::of::<PlanProvider>("2").with_portable_name(SECOND),
            identity.with_portable_name("train-station-tests::other-plan"),
            ProviderIdentity::of::<PlanProvider>("1"),
        ] {
            let other = plan_builder(changed, lowering).build().expect("other");
            assert_ne!(source.catalog().revision(), other.catalog().revision());
            for bytes in [&blob, &matching_revision(&blob, &other)] {
                let report = other.import_tuning(bytes);
                assert_eq!(report.outcome(), ImportOutcome::Stale);
                assert_eq!(report.accepted(), 0);
            }
            assert_cold(&other);
        }

        // Names must also be unambiguous across kernel and plan-provider roles.
        let ambiguous = ProviderIdentity::of::<PlanProvider>("1.0.0").with_portable_name(FIRST);
        let runtime = plan_builder(ambiguous, lowering)
            .build()
            .expect("ambiguous");
        tune(&runtime, NUMEL, 300);
        assert_eq!(runtime.tuning_stats().measured(), 1);
        assert_eq!(
            runtime.import_tuning(&runtime.export_tuning()).outcome(),
            ImportOutcome::Stale
        );
    }
}

struct TimingProvider<const ID: u8> {
    name: Option<&'static str>,
    version: &'static str,
}

impl<const ID: u8> Provider for TimingProvider<ID> {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let mut provider = ProbeProvider::new(vec![BASE, FAST]);
        provider.identity = ProviderIdentity::of::<Self>(self.version);
        if let Some(name) = self.name {
            provider.identity = provider.identity.with_portable_name(name);
        }
        if ID == 1 {
            provider.script[1].cost = 3000;
        }
        if ID == 3 {
            provider.script[1].workers = 2;
        }

        provider.install(builder)
    }
}

fn builder<const ID: u8>(name: Option<&'static str>, version: &'static str) -> RuntimeBuilder {
    Runtime::builder()
        .tuning(eager())
        .tuning_clock(fake_clock)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .install(TimingProvider::<ID> { name, version })
        .expect("probe")
}

fn measured() -> Runtime {
    let source = builder::<0>(Some(FIRST), "1.0.0").build().expect("source");
    tune(&source, NUMEL, 300);
    assert_eq!(source.tuning_stats().measured(), 1);
    source
}

fn assert_cold(runtime: &Runtime) {
    let path = last(&probe::<0>(runtime, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Analytical);
    assert_eq!(path.configuration().name(), BASE.name);
    let stats = runtime.tuning_stats();
    assert_eq!(
        (stats.hits(), stats.sessions(), stats.trial_runs()),
        (0, 0, 0)
    );
    assert_eq!(stats.measured(), 0);
}

/// A matching revision cannot replace the exact implementation comparison.
fn matching_revision(blob: &[u8], runtime: &Runtime) -> Vec<u8> {
    let mut edited = blob.to_vec();
    edited[22..30].copy_from_slice(&runtime.catalog().revision().digest().to_le_bytes());
    reseal(edited)
}

#[test]
fn portable_timing_rejects_substituted_provider() {
    let source = measured();
    let blob = source.export_tuning();
    let other = builder::<1>(Some(SECOND), "1.0.0").build().expect("other");

    let index = |runtime: &Runtime| {
        runtime
            .catalog()
            .kernels()
            .iter()
            .position(|kernel| kernel.identity().name == "probe_cpu")
            .expect("probe index")
    };

    assert_eq!(index(&source), index(&other));
    assert_ne!(source.catalog().revision(), other.catalog().revision());
    for bytes in [blob.clone(), matching_revision(&blob, &other)] {
        let report = other.import_tuning(&bytes);
        assert_eq!(report.outcome(), ImportOutcome::Stale);
        assert_eq!((report.accepted(), other.tuning_stats().records()), (0, 0));
    }

    assert_eq!(other.tuning_stats().import_stale(), 2);
    assert_cold(&other);

    tune(&other, NUMEL, 300);
    assert_eq!(other.tuning_stats().inconclusive(), 1);
    assert_eq!(
        last(&probe::<0>(&other, NUMEL)).configuration().name(),
        BASE.name
    );

    let fresh = builder::<0>(Some(FIRST), "1.0.0").build().expect("fresh");
    assert_eq!(fresh.import_tuning(&blob).accepted(), 1);
    let path = last(&probe::<0>(&fresh, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Measured);
    assert_eq!(path.configuration().name(), FAST.name);
    let stats = fresh.tuning_stats();
    assert_eq!(
        (stats.sessions(), stats.trial_runs(), stats.hits()),
        (0, 0, 1)
    );
    assert_eq!(fresh.export_tuning(), blob);

    let mut old = blob;
    old[8..10].copy_from_slice(&1u16.to_le_bytes());
    let fresh = builder::<0>(Some(FIRST), "1.0.0")
        .build()
        .expect("old reader");
    assert_eq!(
        fresh.import_tuning(&reseal(old)).outcome(),
        ImportOutcome::Stale
    );
    assert_eq!(fresh.tuning_stats().import_stale(), 1);
    assert_cold(&fresh);
}

#[test]
fn portable_timings_require_qualified_unambiguous_provider_names_and_versions() {
    let source = measured();
    let blob = source.export_tuning();

    for (name, version) in [
        (None, "1.0.0"),
        (Some("unqualified"), "1.0.0"),
        (Some("::missing-namespace"), "1.0.0"),
        (Some("namespace::"), "1.0.0"),
        (Some(FIRST), "2.0.0"),
    ] {
        let runtime = builder::<0>(name, version)
            .build()
            .expect("ordinary provider");
        assert_eq!(runtime.import_tuning(&blob).outcome(), ImportOutcome::Stale);
        let edited = matching_revision(&blob, &runtime);
        assert_eq!(
            runtime.import_tuning(&edited).outcome(),
            ImportOutcome::Stale
        );
        assert_cold(&runtime);
    }

    let mut ambiguous = builder::<0>(Some(FIRST), "1.0.0");
    let kernel = ambiguous
        .kernels
        .iter()
        .find(|kernel| kernel.identity().name == "probe_cpu")
        .expect("probe");
    let spec = KernelSpec {
        operation: kernel.operation(),
        identity: kernel.identity(),
        priority: kernel.priority() - 1,
        provider: ProviderIdentity::of::<TimingProvider<1>>("1.0.0").with_portable_name(FIRST),
    };

    ambiguous
        .register_kernel(
            spec,
            ProbeKernel {
                script: vec![BASE, FAST],
                widest: Arc::new(AtomicU32::new(0)),
            },
        )
        .expect("same portable name on a distinct provider type");

    let runtime = ambiguous.build().expect("ordinary ambiguity is legal");
    assert_eq!(
        runtime
            .import_tuning(&matching_revision(&blob, &runtime))
            .outcome(),
        ImportOutcome::Stale
    );
    assert_eq!(runtime.tuning_stats().records(), 0);
    assert_cold(&runtime);

    tune(&runtime, NUMEL, 300);
    assert_eq!(runtime.tuning_stats().measured(), 1);
    assert_eq!(
        runtime.import_tuning(&runtime.export_tuning()).outcome(),
        ImportOutcome::Stale,
        "even identical catalogs cannot certify an ambiguous portable name"
    );
}

#[test]
fn a_provider_without_portable_identity_still_selects_and_tunes_in_process() {
    let source = builder::<0>(None, "1.0.0").build().expect("unnamed");
    assert_cold(&source);

    tune(&source, NUMEL, 300);
    assert_eq!(source.tuning_stats().measured(), 1);
    assert_eq!(
        last(&probe::<0>(&source, NUMEL)).configuration().name(),
        FAST.name
    );

    let fresh = builder::<0>(None, "1.0.0").build().expect("unnamed fresh");
    assert_eq!(
        fresh.import_tuning(&source.export_tuning()).outcome(),
        ImportOutcome::Stale
    );
    assert_eq!(fresh.tuning_stats().import_stale(), 1);
    assert_cold(&fresh);
}

#[test]
fn portable_names_preserve_process_local_provider_equality_and_hashing() {
    let local = ProviderIdentity::of::<TimingProvider<0>>("1.0.0");
    let portable = local.with_portable_name(FIRST);

    assert_eq!(local, portable);
    assert_eq!(portable.portable_name(), Some(FIRST));

    let mut identities = HashSet::new();
    identities.insert(local);
    assert!(!identities.insert(portable));
    assert_ne!(portable, ProviderIdentity::of::<TimingProvider<1>>("1.0.0"));
}

fn feature_builder(disabled: bool) -> RuntimeBuilder {
    const FEATURE: KernelFeature = KernelFeature::new("portable-test-gate");
    let mut builder = builder::<0>(Some(FIRST), "1.0.0");
    let kernel = builder
        .kernels
        .iter()
        .find(|kernel| kernel.identity().name == "probe_cpu")
        .expect("probe");
    let fallback = KernelSpec {
        operation: kernel.operation(),
        identity: kernel.identity(),
        priority: kernel.priority() - 1,
        provider: ProviderIdentity::of::<TimingProvider<2>>("1.0.0")
            .with_portable_name("train-station-tests::portable-fallback"),
    };

    builder
        .label_kernel_feature(fallback.identity, FEATURE)
        .expect("feature gate");
    builder
        .register_kernel(
            fallback,
            ProbeKernel {
                script: vec![BASE],
                widest: Arc::new(AtomicU32::new(0)),
            },
        )
        .expect("eligible fallback");

    if disabled {
        builder.disable_kernel_feature(FEATURE)
    } else {
        builder
    }
}

#[test]
fn portable_timing_still_checks_feature_and_numerical_eligibility() {
    let featured = feature_builder(false).build().expect("feature enabled");
    tune(&featured, NUMEL, 300);
    assert_eq!(featured.tuning_stats().measured(), 1);
    let masked = feature_builder(true).build().expect("masked");

    // Requirements are deliberately not a new identity. Import must still enumerate
    // the live eligibility and reject the schedule before invoking its body.
    assert_eq!(
        masked.import_tuning(&featured.export_tuning()).accepted(),
        1
    );
    assert_cold(&masked);
    assert_eq!(masked.tuning_stats().import_ineligible(), 1);
    assert_eq!(masked.tuning_stats().records(), 0);

    let source = measured();
    let blob = source.export_tuning();
    let scalar = builder::<0>(Some(FIRST), "1.0.0")
        .cpu_features(CpuFeatures::NONE)
        .build()
        .expect("scalar");
    if scalar.catalog().revision() != source.catalog().revision() {
        assert_eq!(scalar.import_tuning(&blob).outcome(), ImportOutcome::Stale);
        assert_cold(&scalar);
    }

    let relaxed = builder::<0>(Some(FIRST), "1.0.0")
        .numerics(Numerics::strict().allow_reassociation())
        .build()
        .expect("relaxed");
    assert_eq!(relaxed.import_tuning(&blob).accepted(), 1);
    assert_cold(&relaxed);
    assert_eq!(relaxed.tuning_stats().declined(TuningDecline::Numerics), 1);
}

#[cfg(feature = "parallel")]
#[test]
fn portable_timing_still_checks_a_narrower_worker_limit() {
    use crate::runtime::{
        AdmissionPriority, AdmissionRequest, CpuExecutionOptions, CpuExecutor,
        tuning::tests::subject_kit_tests_support::alone,
    };

    alone(
        "tests::portable::portable_timing_still_checks_a_narrower_worker_limit",
        || {
            const NAME: &str = "train-station-tests::portable-team";

            let options = CpuExecutionOptions::new().with_max_workers(2);
            let executor = Arc::new(CpuExecutor::try_new(options.clone()).expect("executor"));
            assert!(executor.worker_capacity() >= 2, "requires a two-CPU grant");

            let source = builder::<3>(Some(NAME), "1.0.0")
                .cpu_executor(Arc::clone(&executor))
                .cpu_execution(options)
                .build()
                .expect("source");

            tune(&source, NUMEL, 300);
            assert_eq!(source.tuning_stats().measured(), 1);
            assert_eq!(last(&probe::<0>(&source, NUMEL)).workers(), 2);
            let blob = source.export_tuning();
            let fresh = builder::<3>(Some(NAME), "1.0.0")
                .cpu_executor(Arc::clone(&executor))
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
                .build()
                .expect("fresh");
            assert_eq!(fresh.import_tuning(&blob).accepted(), 1);

            executor
                .scoped_with(
                    AdmissionRequest::new(fresh.cpu_client(), 1, AdmissionPriority::Production),
                    |grant| {
                        assert_eq!(grant.team_size(), 1);
                        let path = last(&probe::<0>(&fresh, NUMEL));
                        assert_eq!(path.workers(), 1);
                        assert_eq!(path.configuration().name(), BASE.name);
                    },
                )
                .expect("narrow grant rebinds the imported two-worker winner");
            assert_eq!(fresh.tuning_stats().trial_runs(), 0);

            let narrow = builder::<3>(Some(NAME), "1.0.0")
                .cpu_executor(executor)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
                .build()
                .expect("narrow");
            assert_eq!(narrow.import_tuning(&blob).accepted(), 1);
            assert_cold(&narrow);
            assert_eq!(
                narrow.tuning_stats().import_ineligible(),
                0,
                "different exact key"
            );
            assert_eq!(narrow.tuning_stats().records(), 1, "wider key stays unused");
        },
    );
}
