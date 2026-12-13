//! Live reconfiguration of a registered client: ceiling, threading and preparation.

use std::sync::Arc;
use std::thread;

use super::super::{
    AdmissionPriority, AdmissionRequest, AffinityPolicy, BuiltinCpuProvider, ClientId,
    CpuExecutionOptions, CpuExecutor, CpuPreparation, CpuThreading, HardwareProfile, Provider,
    Runtime, RuntimeBuilder,
};
use crate::error::{ErrorKind, TensorError};
use crate::ops::shared::simd::CpuFeatures;
use crate::runtime::admission::{Admission, ClientBind};
use crate::runtime::hardware::{CpuQuota, FactProvenance, PinningSupport, WorkerClasses};
use crate::runtime::tuning::HardwareFingerprint;
use crate::tensor::Tensor;

fn executor() -> Arc<CpuExecutor> {
    Arc::new(CpuExecutor::try_new(options(4)).expect("executor"))
}

fn options(workers: u32) -> CpuExecutionOptions {
    CpuExecutionOptions::new()
        .with_affinity(AffinityPolicy::Automatic)
        .with_max_workers(workers)
}

/// Helpers exist only in `parallel` builds; otherwise every client is the caller alone.
fn expected(workers: usize) -> usize {
    if cfg!(feature = "parallel") {
        workers
    } else {
        1
    }
}

fn is_catalog_error(result: Result<(), TensorError>) -> bool {
    result.is_err_and(|error| error.kind() == ErrorKind::Catalog)
}

fn assert_client_runs(executor: &CpuExecutor, client: ClientId) {
    let request = AdmissionRequest::new(client, 1, AdmissionPriority::Production);
    executor
        .scoped_with(request, |grant| {
            assert_eq!(grant.team_size(), 1);
            grant.run(|worker| assert_eq!(worker, 0)).expect("run");
        })
        .expect("prior policy still admits work");
}

fn reconfiguration_profile(cpu_ids_known: bool) -> HardwareProfile {
    // Synthetic IDs reach admission policy only, never the host's affinity API.
    let mut profile = HardwareProfile {
        cpu_features: CpuFeatures::NONE,
        pinning: if cpu_ids_known {
            PinningSupport::HardAffinity
        } else {
            PinningSupport::Unsupported
        },
        pinning_provenance: if cpu_ids_known {
            FactProvenance::Detected
        } else {
            FactProvenance::Unsupported
        },
        quota: CpuQuota::unknown(),
        fallback_worker_limit: None,
        allowed_cpus: if cpu_ids_known {
            Box::new([7, 11, 19, 23])
        } else {
            Box::new([])
        },
        cpu_ids_known,
        logical_count: 4,
        physical_core_count: None,
        smt_count: None,
        heterogeneous: false,
        topology_known: false,
        numa_nodes: Box::new([]),
        cache_groups: Box::new([]),
        cores: Box::new([]),
        hybrid_core_classes: false,
        core_classes_known: false,
        worker_classes: WorkerClasses::SEED,
        fingerprint: HardwareFingerprint::from_digest(0),
        epoch: 0,
    };
    profile.fingerprint = HardwareFingerprint::of(&profile);

    profile
}

fn assert_original_client_policy(admission: &Admission, client: ClientId) {
    assert_eq!(admission.client_workers(client), expected(4));
    assert_eq!(admission.client_affinity(client), AffinityPolicy::Automatic);
    assert!(!admission.cpu_restricted(client));
    assert!(admission.client_prepares(client));
    assert_eq!(admission.client_preparation_epoch(client), 0);
    assert_eq!(
        admission.client_permits_helpers(client),
        cfg!(feature = "parallel")
    );
    assert!(
        admission.try_retain(client),
        "submission lease remains valid"
    );
    admission.release_lease(client);
}

fn client_bind<'a>(
    profile: &'a HardwareProfile,
    options: &'a CpuExecutionOptions,
) -> ClientBind<'a> {
    ClientBind {
        options,
        profile,
        cap: 4,
    }
}

#[test]
fn a_registered_client_changes_ceiling_threading_and_preparation_in_place() {
    let exec = executor();
    let client = exec.register_client(options(4)).expect("client");
    assert_eq!(exec.client_worker_limit(client), expected(4));
    assert!(exec.client_prepares(client));
    let epoch = exec.client_preparation_epoch(client);

    exec.reconfigure_client(client, &options(2))
        .expect("narrow");
    assert_eq!(exec.client_worker_limit(client), expected(2));
    assert_eq!(exec.client_preparation_epoch(client), epoch, "unchanged");

    let serial = options(4).with_threading(CpuThreading::CallerOnly);
    exec.reconfigure_client(client, &serial).expect("serial");
    assert_eq!(exec.client_worker_limit(client), 1);

    // Zero keeps the clamp-to-one convention; the capacity still bounds a wide request.
    exec.reconfigure_client(client, &options(0)).expect("zero");
    assert_eq!(exec.client_worker_limit(client), 1);
    exec.reconfigure_client(client, &options(64)).expect("wide");
    assert_eq!(exec.client_worker_limit(client), expected(4));

    let off = options(4).with_preparation(CpuPreparation::Disabled);
    exec.reconfigure_client(client, &off).expect("disable");
    assert!(!exec.client_prepares(client));
    assert_eq!(exec.client_preparation_epoch(client), epoch + 1);
    exec.reconfigure_client(client, &off).expect("repeat");
    assert_eq!(
        exec.client_preparation_epoch(client),
        epoch + 1,
        "no change"
    );
    exec.reconfigure_client(client, &options(4))
        .expect("enable");
    assert!(exec.client_prepares(client));
    assert_eq!(exec.client_preparation_epoch(client), epoch + 2);

    exec.unregister_client(client).expect("release");
}

#[test]
fn a_refused_reconfiguration_changes_nothing() {
    let exec = executor();
    let client = exec.register_client(options(4)).expect("client");
    let other = exec.register_client(options(3)).expect("other");

    let home = exec.reconfigure_client(ClientId::HOME, &options(1));
    assert!(
        is_catalog_error(home),
        "the home client follows the executor"
    );
    assert_client_runs(&exec, ClientId::HOME);

    let profile = exec.hardware();
    let cpu = if profile.cpu_ids_known() {
        *profile.allowed_cpus().first().expect("allowed CPU")
    } else {
        7
    };
    let restricted = options(1).with_allowed_cpus(&[cpu]);
    if !profile.cpu_ids_known() {
        assert!(is_catalog_error(
            exec.register_client(restricted.clone()).map(|_| ())
        ));
        assert_client_runs(&exec, client);
    }
    assert!(is_catalog_error(
        exec.reconfigure_client(client, &restricted)
    ));
    assert_eq!(exec.client_worker_limit(client), expected(4));
    assert_client_runs(&exec, client);

    let unpinned = options(1).with_affinity(AffinityPolicy::Unpinned);
    assert!(is_catalog_error(exec.reconfigure_client(client, &unpinned)));
    assert_eq!(exec.client_worker_limit(client), expected(4));
    assert_client_runs(&exec, client);
    assert_eq!(exec.client_worker_limit(other), expected(3), "independent");

    exec.unregister_client(client).expect("release");
    assert!(is_catalog_error(
        exec.reconfigure_client(client, &options(2))
    ));
    assert_client_runs(&exec, other);
    exec.unregister_client(other).expect("release");
}

#[test]
fn reconfiguration_known_cpu_ids_preserve_registered_placement() {
    let profile = reconfiguration_profile(true);
    let admission = Admission::new(4);
    let original = options(4);
    let client = admission
        .register(client_bind(&profile, &original))
        .expect("client");
    let changed = options(1)
        .with_threading(CpuThreading::CallerOnly)
        .with_preparation(CpuPreparation::Disabled);

    for refused in [
        changed.clone().with_allowed_cpus(&[7]),
        changed.clone().with_affinity(AffinityPolicy::Unpinned),
        changed.clone().with_affinity(AffinityPolicy::Required),
    ] {
        assert!(is_catalog_error(
            admission.reconfigure(client, client_bind(&profile, &refused))
        ));
        assert_original_client_policy(&admission, client);
    }

    let original = options(4).with_allowed_cpus(&[7]);
    let restricted = admission
        .register(client_bind(&profile, &original))
        .expect("restricted");
    for refused in [
        changed.clone(),
        changed.clone().with_allowed_cpus(&[11]),
        changed
            .clone()
            .with_allowed_cpus(&[7])
            .with_affinity(AffinityPolicy::Unpinned),
    ] {
        assert!(is_catalog_error(
            admission.reconfigure(restricted, client_bind(&profile, &refused))
        ));
        assert_eq!(admission.client_workers(restricted), 1);
        assert_eq!(
            admission.client_affinity(restricted),
            AffinityPolicy::Automatic
        );
        assert!(admission.cpu_restricted(restricted));
        let mask = admission.cpu_mask(restricted);
        assert!(mask.matches(Some(&[7])));
        assert!(admission.client_prepares(restricted));
        assert_eq!(admission.client_preparation_epoch(restricted), 0);
        assert_eq!(
            admission.client_permits_helpers(restricted),
            cfg!(feature = "parallel")
        );
        assert!(admission.try_retain(restricted));
        admission.release_lease(restricted);
    }

    admission
        .reconfigure(
            restricted,
            client_bind(&profile, &options(2).with_allowed_cpus(&[7])),
        )
        .expect("same subset");
    assert_eq!(admission.client_workers(restricted), 1, "one allowed CPU");
    assert_original_client_policy(&admission, client);
    assert!(admission.release_owner(client));
    assert!(admission.release_owner(restricted));
}

#[test]
fn reconfiguration_unknown_cpu_ids_refuse_hard_placement() {
    let profile = reconfiguration_profile(false);
    let admission = Admission::new(4);
    let original = options(4);
    let client = admission
        .register(client_bind(&profile, &original))
        .expect("portable client");
    let changed = options(1)
        .with_threading(CpuThreading::CallerOnly)
        .with_preparation(CpuPreparation::Disabled);

    for refused in [
        changed.clone().with_allowed_cpus(&[7]),
        changed.with_affinity(AffinityPolicy::Required),
    ] {
        assert!(is_catalog_error(
            admission
                .register(client_bind(&profile, &refused))
                .map(|_| ())
        ));
        assert_original_client_policy(&admission, client);
        assert!(is_catalog_error(
            admission.reconfigure(client, client_bind(&profile, &refused))
        ));
        assert_original_client_policy(&admission, client);
    }

    admission
        .reconfigure(client, client_bind(&profile, &options(2)))
        .expect("portable reconfiguration");
    assert_eq!(admission.client_workers(client), expected(2));
    assert!(admission.release_owner(client));
}

#[test]
fn reconfiguring_inside_a_scope_is_refused_and_a_held_grant_keeps_its_team() {
    // Needs the whole process capacity: another test's persistent shared worker would
    // shrink it under a four-CPU view, so run in a fresh process.
    #[cfg(feature = "parallel")]
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_RECONFIGURE",
        "runtime::tests::tests_reconfigure::reconfiguring_inside_a_scope_is_refused_and_a_held_grant_keeps_its_team",
    ) {
        return;
    }

    let exec = executor();
    let client = exec.register_client(options(4)).expect("client");
    let request = AdmissionRequest::new(client, 4, AdmissionPriority::Production);

    // A three-core host's process budget holds three of the four workers.
    let granted = expected(4).min(CpuExecutor::process_capacity());
    exec.scoped_with(request, |grant| {
        let team = grant.team_size();
        assert_eq!(team, granted);
        let inside = exec.reconfigure_client(client, &options(1));
        assert!(is_catalog_error(inside), "same-thread scope");

        // Another thread may narrow the client while this grant is live; the grant is
        // not revoked and still runs its whole team.
        thread::scope(|threads| {
            threads
                .spawn(|| exec.reconfigure_client(client, &options(1)))
                .join()
                .expect("thread")
                .expect("reconfigured");
        });
        assert_eq!(grant.team_size(), team);
        grant.run(|_| {}).expect("held team runs");
    })
    .expect("scope");

    assert_eq!(exec.client_worker_limit(client), 1);
    exec.scoped_with(request, |grant| assert_eq!(grant.team_size(), 1))
        .expect("narrowed admission");
    exec.unregister_client(client).expect("release");
}

struct NeedsHelpers;

impl Provider for NeedsHelpers {
    fn install(&self, _builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        Ok(())
    }

    fn requires_library_helpers(&self) -> bool {
        true
    }
}

fn runtime(exec: &Arc<CpuExecutor>, options: CpuExecutionOptions) -> Runtime {
    Runtime::builder()
        .cpu_executor(Arc::clone(exec))
        .cpu_execution(options)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime")
}

#[test]
fn a_runtime_reconfigures_its_client_and_cached_plans_follow_the_new_settings() {
    let exec = executor();
    let owner = runtime(&exec, options(2));
    let fork = owner.fork();
    let client = owner.cpu_client();

    owner.enter(|| {
        let input = Tensor::ones(&[17]).unwrap();
        let first = input.square().unwrap().executable().unwrap();
        let again = input.square().unwrap().executable().unwrap();
        assert!(Arc::ptr_eq(&first, &again), "reused before the change");
        assert_eq!(owner.plan_cache_stats().entries, 1);

        owner
            .reconfigure_cpu_execution(&options(2).with_preparation(CpuPreparation::Disabled))
            .expect("reconfigure");
        // The client is shared by the forks and no longer prepares.
        assert_eq!(exec.client_worker_limit(fork.cpu_client()), expected(2));
        assert!(!exec.client_prepares(client));

        let after = input.square().unwrap().executable().unwrap();
        assert!(!Arc::ptr_eq(&first, &after), "retired by the epoch");
        assert_eq!(owner.plan_cache_stats().entries, 1);
        assert_eq!(
            first.run(&owner, &[&input]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap(),
            [1.0; 17]
        );
        assert_eq!(
            after.run(&owner, &[&input]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap(),
            [1.0; 17]
        );
    });
}

#[test]
fn a_provider_that_needs_helpers_refuses_caller_only_reconfiguration() {
    if !cfg!(feature = "parallel") {
        return;
    }

    let exec = executor();
    let owner = Runtime::builder()
        .cpu_executor(Arc::clone(&exec))
        .cpu_execution(options(4))
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .install(NeedsHelpers)
        .expect("helpers")
        .build()
        .expect("runtime");
    let before = exec.client_worker_limit(owner.cpu_client());

    let serial = options(2).with_threading(CpuThreading::CallerOnly);
    assert!(is_catalog_error(owner.reconfigure_cpu_execution(&serial)));
    assert_eq!(exec.client_worker_limit(owner.cpu_client()), before);
    owner
        .reconfigure_cpu_execution(&options(2))
        .expect("allowed");
    assert_eq!(exec.client_worker_limit(owner.cpu_client()), 2);
}
