//! Default placement, client opt-out, and helper stack contracts.

#[cfg(feature = "parallel")]
use std::hint::black_box;
#[cfg(feature = "parallel")]
use std::sync::atomic::Ordering;

use crate::error::ErrorKind;
use crate::runtime::executor::CpuExecutor;
#[cfg(feature = "parallel")]
use crate::runtime::executor::workers::WorkerSet;
use crate::runtime::hardware::{AffinityPolicy, CpuExecutionOptions};
#[cfg(feature = "parallel")]
use crate::runtime::hardware::{HardwareProfile, PinningSupport, PlacementClass};
use crate::runtime::{AdmissionPriority, AdmissionRequest, ClientId};

#[test]
fn default_options_and_executor_leave_workers_unpinned() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_E2_DEFAULT_PLACEMENT",
        "runtime::executor::tests::worker_policy::default_options_and_executor_leave_workers_unpinned",
    ) {
        return;
    }

    assert_eq!(
        CpuExecutionOptions::DEFAULT.affinity(),
        AffinityPolicy::Unpinned
    );
    assert_eq!(
        CpuExecutionOptions::new().affinity(),
        AffinityPolicy::Unpinned
    );
    assert_eq!(
        CpuExecutionOptions::default().affinity(),
        AffinityPolicy::Unpinned
    );

    let executor = CpuExecutor::process_default().expect("default executor");
    assert_eq!(executor.options().affinity(), AffinityPolicy::Unpinned);
    assert_eq!(
        executor.inner.admission.client_affinity(ClientId::HOME),
        AffinityPolicy::Unpinned
    );
    assert_eq!(executor.started_worker_count(), 0);

    #[cfg(feature = "parallel")]
    {
        run_on_worker(&executor, || ());
        let worker = &executor.inner.workers[0];
        assert!(!worker.pin_ok.load(Ordering::Acquire));
        assert_eq!(worker.placement_class(), PlacementClass::Unpinned);
        executor.refresh_topology().expect("refresh topology");
        assert!(!worker.pin_ok.load(Ordering::Acquire));
        assert_eq!(worker.placement_class(), PlacementClass::Unpinned);
    }
}

#[test]
fn builder_preserves_explicit_pinning_and_shared_unpinned_default() {
    use crate::runtime::{BuiltinCpuProvider, Runtime};

    let shared = CpuExecutor::process_default().expect("process executor");
    for affinity in [AffinityPolicy::Unpinned, AffinityPolicy::Automatic] {
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .expect("builtins")
            .cpu_execution(CpuExecutionOptions::new().with_affinity(affinity))
            .build()
            .expect("runtime");

        assert_eq!(runtime.cpu_executor().options().affinity(), affinity);
        assert_eq!(
            std::sync::Arc::ptr_eq(&shared, runtime.cpu_executor()),
            affinity == AffinityPolicy::Unpinned
        );
    }
}

#[test]
fn unpinned_clients_reject_pinning_executors() {
    for affinity in [AffinityPolicy::Automatic, AffinityPolicy::Required] {
        let options = CpuExecutionOptions::new()
            .with_max_workers(1)
            .with_affinity(affinity);

        let executor = match CpuExecutor::try_new(options) {
            Ok(executor) => executor,
            Err(_) if affinity == AffinityPolicy::Required => continue,
            Err(error) => panic!("automatic executor: {error}"),
        };

        let error = executor
            .register_client(CpuExecutionOptions::new().with_affinity(AffinityPolicy::Unpinned))
            .expect_err("unpinned client on a pinning executor");

        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert!(error.to_string().contains("requires an unpinned executor"));
        assert_eq!(executor.started_worker_count(), 0);
    }
}

#[test]
fn unpinned_clients_run_on_unpinned_executors() {
    let options = CpuExecutionOptions::new()
        .with_max_workers(1)
        .with_affinity(AffinityPolicy::Unpinned);
    let executor = CpuExecutor::try_new(options.clone()).expect("unpinned executor");
    let client = executor
        .register_client(options.clone())
        .expect("unpinned client");

    assert_eq!(
        executor.inner.admission.client_affinity(client),
        AffinityPolicy::Unpinned
    );

    let request = AdmissionRequest::new(client, 1, AdmissionPriority::Production);
    executor
        .scoped_with(request, |grant| {
            assert_eq!(grant.team_size(), 1);
            grant.run(|rank| assert_eq!(rank, 0)).expect("run client");
        })
        .expect("admit client");

    assert!(
        executor
            .reconfigure_client(client, &options.with_affinity(AffinityPolicy::Automatic))
            .is_err()
    );

    executor.unregister_client(client).expect("release client");
}

#[cfg(feature = "parallel")]
#[test]
fn automatic_affinity_still_pins_workers_when_supported() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_E2_AUTOMATIC_PLACEMENT",
        "runtime::executor::tests::worker_policy::automatic_affinity_still_pins_workers_when_supported",
    ) {
        return;
    }

    let executor = CpuExecutor::try_new(
        CpuExecutionOptions::new()
            .with_max_workers(1)
            .with_affinity(AffinityPolicy::Automatic),
    )
    .expect("automatic executor");
    let live = run_on_worker(&executor, HardwareProfile::current_thread_affinity_cpus);
    let worker = &executor.inner.workers[0];

    if executor.hardware().pinning() == PinningSupport::HardAffinity {
        assert!(worker.pin_ok.load(Ordering::Acquire));
        let cpu = worker.pin_cpu.load(Ordering::Acquire);
        assert_eq!(live.as_deref(), Some([cpu].as_slice()));
        assert_ne!(worker.placement_class(), PlacementClass::Unpinned);
    } else {
        assert!(!worker.pin_ok.load(Ordering::Acquire));
        assert_eq!(worker.placement_class(), PlacementClass::Unpinned);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn worker_stack_fits_large_frames_despite_rust_min_stack() {
    const EXACT: &str = "runtime::executor::tests::worker_policy::worker_stack_fits_large_frames_despite_rust_min_stack";
    if crate::runtime::tests::support::run_in_child(("RUST_MIN_STACK", "262144"), EXACT) {
        return;
    }

    let executor = CpuExecutor::try_new(
        CpuExecutionOptions::new()
            .with_max_workers(1)
            .with_affinity(AffinityPolicy::Unpinned),
    )
    .expect("executor");
    assert_eq!(run_on_worker(&executor, large_frame), 4 * 1024 * 1024);
}

#[cfg(feature = "parallel")]
#[inline(never)]
fn large_frame() -> usize {
    let mut bytes = [0u8; 4 * 1024 * 1024];
    black_box(&mut bytes).fill(1);
    black_box(&bytes)
        .iter()
        .map(|&byte| usize::from(byte))
        .sum()
}

#[cfg(feature = "parallel")]
fn run_on_worker<R: Send>(executor: &CpuExecutor, body: impl FnOnce() -> R + Send) -> R {
    let mut eligible = WorkerSet::empty();
    eligible.insert(0);
    let workers = executor.inner.occupy_set(1, eligible).expect("idle worker");
    executor.inner.ensure_set(workers).expect("start worker");

    let result = executor
        .inner
        .place_once(workers, body)
        .expect("worker job");
    executor.inner.unoccupy(workers);

    result
}
