//! Executor probes for the process cap, scoped reconfiguration and registration release.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;

use super::support::*;
use crate::error::ErrorKind;
use crate::runtime::{CpuExecutionOptions, CpuExecutor, HardwareProfile};

#[cfg(target_os = "linux")]
#[test]
fn pinned_first_caller_uses_main_thread_process_profile() {
    const PROBE: &str = "mainmask";
    const EXACT: &str = "runtime::tests::executor_probes::scope::pinned_first_caller_uses_main_thread_process_profile";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, None);
        return;
    }

    let before = HardwareProfile::detect();
    let process_capacity =
        before.preferred_workers(crate::runtime::PlacementPreference::Logical) as usize;
    let worker_capacity =
        before.preferred_workers(CpuExecutionOptions::DEFAULT.placement()) as usize;
    let allowed = HardwareProfile::current_thread_affinity_cpus().expect("Linux affinity");
    let cpu = allowed[0];

    assert!(HardwareProfile::set_current_thread_affinity(&[cpu]));

    // No executor or default runtime has existed in this child before the pin.
    let runtime = crate::runtime::default_runtime().expect("default runtime");
    let executor = runtime.cpu_executor();
    assert_eq!(CpuExecutor::process_capacity(), process_capacity);
    assert_eq!(executor.worker_capacity(), worker_capacity.min(256));
    assert_eq!(executor.hardware().allowed_cpus(), before.allowed_cpus());
    assert_eq!(
        HardwareProfile::current_thread_affinity_cpus()
            .unwrap()
            .as_ref(),
        &[cpu]
    );
    assert!(HardwareProfile::set_current_thread_affinity(&allowed));
}

#[cfg(target_os = "linux")]
#[test]
fn executor_construction_reuses_profile_and_preserves_process_policy() {
    const PROBE: &str = "cachedmask";
    const EXACT: &str = "runtime::tests::executor_probes::scope::executor_construction_reuses_profile_and_preserves_process_policy";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, None);
        return;
    }

    let baseline = CpuExecutor::try_new(CpuExecutionOptions::DEFAULT).expect("baseline");
    let capacity = CpuExecutor::process_capacity();
    let hardware = baseline.hardware();
    let allowed = HardwareProfile::current_thread_affinity_cpus().expect("Linux affinity");
    let cpu = allowed[0];
    assert!(HardwareProfile::set_current_thread_affinity(&[cpu]));

    baseline.set_process_policy(1);
    let cached = CpuExecutor::try_new(CpuExecutionOptions::DEFAULT).expect("cached");
    assert_eq!(cached.hardware(), hardware);
    assert_eq!(cached.worker_capacity(), baseline.worker_capacity());
    assert_eq!(CpuExecutor::process_capacity(), 1);

    let restricted = CpuExecutor::try_new(CpuExecutionOptions::DEFAULT.with_allowed_cpus(&[cpu]))
        .expect("restricted");
    assert_eq!(restricted.hardware().allowed_cpus(), &[cpu]);
    assert_eq!(restricted.worker_capacity(), 1);
    assert_eq!(CpuExecutor::process_capacity(), 1);

    baseline.refresh_topology().expect("explicit refresh");
    assert_eq!(CpuExecutor::process_capacity(), capacity);
    let refreshed = CpuExecutor::try_new(CpuExecutionOptions::DEFAULT).expect("refreshed");
    assert_eq!(
        refreshed.hardware().allowed_cpus(),
        baseline.hardware().allowed_cpus()
    );
    assert!(HardwareProfile::set_current_thread_affinity(&allowed));
}

#[test]
fn first_os_mask_does_not_freeze_process_cap() {
    const PROBE: &str = "firstmask";
    const EXACT: &str =
        "runtime::tests::executor_probes::scope::first_os_mask_does_not_freeze_process_cap";
    if !isolated(PROBE) {
        // Four CPUs span two physical cores even where SMT siblings share one, so the widened
        // mask admits two workers.
        isolate(PROBE, EXACT, Some("0-3"));
        return;
    }

    let restore = HardwareProfile::thread_affinity_cpus();
    if !restore.contains(&0) || !restore.contains(&1) {
        return;
    }

    assert!(HardwareProfile::set_thread_affinity(&[0]));
    let executor = CpuExecutor::process_default().expect("default");
    assert!(HardwareProfile::set_thread_affinity(&restore));
    executor.refresh_topology().expect("refresh");

    let detected = executor.hardware();
    assert!(
        detected.allowed_cpus().contains(&0) && detected.allowed_cpus().contains(&1),
        "cpus={:?}",
        detected.allowed_cpus()
    );
    assert!(
        executor.worker_capacity() >= 2,
        "worker_capacity={}",
        executor.worker_capacity()
    );
    assert!(
        CpuExecutor::process_capacity() >= 2,
        "process_capacity={}",
        CpuExecutor::process_capacity()
    );
}

#[test]
fn duplicate_unregister_inside_active_scope_returns() {
    const PROBE: &str = "unreg2";
    const EXACT: &str =
        "runtime::tests::executor_probes::scope::duplicate_unregister_inside_active_scope_returns";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, None);
        return;
    }

    let executor = CpuExecutor::try_new(CpuExecutionOptions::new()).expect("executor");
    let client = executor
        .register_client(CpuExecutionOptions::new())
        .expect("client");

    executor
        .scoped_with(production(client, 1), |_| {
            executor.unregister_client(client).expect("owner release");

            let error = executor
                .unregister_client(client)
                .expect_err("duplicate release");
            assert_eq!(error.kind(), ErrorKind::Catalog);
        })
        .expect("scope");
}

#[test]
fn reconfiguration_inside_active_scope_rejects_before_draining() {
    const PROBE: &str = "reconfigure";
    const EXACT: &str = "runtime::tests::executor_probes::scope::reconfiguration_inside_active_scope_rejects_before_draining";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, None);
        return;
    }

    let executor =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor");
    let capacity = executor.worker_capacity();

    let reject = || {
        assert_eq!(
            executor.set_capacity(1).unwrap_err().kind(),
            ErrorKind::Catalog
        );
        assert_eq!(
            executor.refresh_topology().unwrap_err().kind(),
            ErrorKind::Catalog
        );
        assert_eq!(executor.worker_capacity(), capacity);
    };

    executor
        .scoped(2, |grant| {
            reject();
            grant.run(|_| reject()).expect("worker scope");
        })
        .expect("owner scope");

    executor.set_capacity(1).expect("outside scope");
}

#[test]
fn owner_release_pins_generation_across_duplicate_release_and_register() {
    const PROBE: &str = "releasegeneration";
    const EXACT: &str = "runtime::tests::executor_probes::scope::owner_release_pins_generation_across_duplicate_release_and_register";
    if !isolated(PROBE) {
        isolate(PROBE, EXACT, None);
        return;
    }

    let executor = Arc::new(CpuExecutor::try_new(CpuExecutionOptions::new()).expect("executor"));
    let client = executor
        .register_client(CpuExecutionOptions::new())
        .expect("client");

    crate::runtime::admission::clients::RELEASE_GATE.store(1, Ordering::Release);
    let delayed = {
        let executor = Arc::clone(&executor);
        thread::spawn(move || executor.unregister_client(client))
    };

    while crate::runtime::admission::clients::RELEASE_GATE.load(Ordering::Acquire) != 2 {
        thread::yield_now();
    }

    executor
        .unregister_client(client)
        .expect("concurrent release");
    let replacement = executor
        .register_client(CpuExecutionOptions::new())
        .expect("replacement");

    crate::runtime::admission::clients::RELEASE_GATE.store(0, Ordering::Release);
    assert_eq!(
        delayed.join().expect("join").unwrap_err().kind(),
        ErrorKind::Catalog
    );
    assert_ne!(
        client.index(),
        replacement.index(),
        "release must pin its generation"
    );

    executor
        .scoped_with(production(replacement, 1), |_| {})
        .expect("replacement stays live");
    executor
        .unregister_client(replacement)
        .expect("release replacement");
}
