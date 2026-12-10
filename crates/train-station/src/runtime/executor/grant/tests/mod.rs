//! Synthetic OS CPU IDs exercise placement without changing native affinity.

use std::sync::atomic::Ordering;

use crate::runtime::admission::{AdmissionPriority, AdmissionRequest, ClientId};
use crate::runtime::executor::CpuExecutor;
#[cfg(feature = "parallel")]
use crate::runtime::executor::IssuedGrant;
#[cfg(feature = "parallel")]
use crate::runtime::executor::acquire::GrantTls;
#[cfg(feature = "parallel")]
use crate::runtime::executor::grant::ExecutionGrant;
use crate::runtime::executor::grant::{inline_cpus_fit, worker_pin_fits};
use crate::runtime::executor::workers::WorkerSet;
#[cfg(target_os = "linux")]
use crate::runtime::hardware::HardwareProfile;
use crate::runtime::hardware::tests::sparse_profile;
use crate::runtime::hardware::{AffinityPolicy, CpuExecutionOptions, CpuThreading, PlacementClass};

fn synthetic_executor() -> CpuExecutor {
    let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
    executor.inner.install_profile(sparse_profile(&[3, 300]));
    executor
}

fn request(client: ClientId) -> AdmissionRequest {
    AdmissionRequest::new(client, 1, AdmissionPriority::Production)
}

fn pin_worker(executor: &CpuExecutor, cpu: u32) {
    let worker = &executor.inner.workers[0];
    worker.pin_cpu.store(cpu, Ordering::Release);
    worker.pin_ok.store(true, Ordering::Release);
    worker
        .placement
        .store(PlacementClass::PhysicalCore as u8, Ordering::Release);
}

#[test]
fn sparse_os_ids_survive_client_admission() {
    let executor = synthetic_executor();
    let options = CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly);
    let low = executor
        .register_client(options.clone().with_allowed_cpus(&[3]))
        .unwrap();
    let high = executor
        .register_client(options.clone().with_allowed_cpus(&[300]))
        .unwrap();
    let both_options = options.with_allowed_cpus(&[300, 3, 300, 3]);
    assert_eq!(both_options.allowed_cpus(), Some([3, 300].as_slice()));
    let both = executor.register_client(both_options).unwrap();
    let state = &executor.inner;

    assert!(!inline_cpus_fit(state, request(low), &[3, 300]));
    assert!(inline_cpus_fit(state, request(low), &[3]));
    assert!(!inline_cpus_fit(state, request(low), &[300]));
    assert!(inline_cpus_fit(state, request(high), &[300]));
    assert!(!inline_cpus_fit(state, request(high), &[3, 300]));
    assert!(inline_cpus_fit(state, request(both), &[300, 3, 300]));
    assert!(!inline_cpus_fit(state, request(both), &[]));
    assert!(!inline_cpus_fit(state, request(both), &[3, 301]));
    let required = executor
        .register_client(CpuExecutionOptions::new().with_affinity(AffinityPolicy::Required))
        .unwrap();
    assert!(!inline_cpus_fit(state, request(required), &[]));
    assert!(inline_cpus_fit(state, request(required), &[300]));

    let profile = executor.hardware();
    let restricted = profile.restrict(&[300, 3, 300, 3]).unwrap();
    assert_eq!(restricted.allowed_cpus(), &[3, 300]);
    assert_eq!(restricted.logical_processor_count(), 2);
    assert_eq!(restricted.fingerprint(), profile.fingerprint());
    let mut unknown = sparse_profile(&[3, 300]);
    unknown.cpu_ids_known = false;
    assert!(unknown.restrict(&[300]).is_err());
    state.install_profile(unknown);
    assert!(
        executor
            .register_client(CpuExecutionOptions::new().with_allowed_cpus(&[300]))
            .is_err()
    );
    state.install_profile(profile.profile().clone());

    let helper = executor
        .register_client(CpuExecutionOptions::new().with_allowed_cpus(&[300]))
        .unwrap();
    pin_worker(&executor, 300);
    assert!(worker_pin_fits(state, request(helper), 0));
    assert!(!worker_pin_fits(state, request(low), 0));
    assert!(state.confirm_placement(helper, worker_zero()).unwrap());
    assert!(!state.confirm_placement(low, worker_zero()).unwrap());
    state.workers[0].pin_ok.store(false, Ordering::Release);
    assert!(!worker_pin_fits(state, request(helper), 0));
    state.workers[0].pin_cpu.store(u32::MAX, Ordering::Release);
    state.workers[0].pin_ok.store(true, Ordering::Release);
    assert!(!worker_pin_fits(state, request(helper), 0));

    pin_worker(&executor, 300);
    assert!(state.eligible(helper).contains(1));
    state.install_profile(sparse_profile(&[300, 3]).with_epoch(1));
    state.epoch.store(1, Ordering::Release);
    assert_eq!(executor.topology_epoch(), 1);
    assert!(state.eligible(helper).contains(0));
    assert!(!state.eligible(helper).contains(1));
    assert!(inline_cpus_fit(state, request(high), &[300]));
    assert!(!inline_cpus_fit(state, request(low), &[3, 300]));
    assert!(worker_pin_fits(state, request(helper), 0));
}

fn worker_zero() -> WorkerSet {
    let mut workers = WorkerSet::empty();
    workers.insert(0);
    workers
}

#[test]
fn high_cpu_restrictions_remain_exact_during_reconfiguration_and_reuse() {
    let executor = synthetic_executor();
    let options = CpuExecutionOptions::new().with_allowed_cpus(&[300]);
    let client = executor.register_client(options.clone()).unwrap();
    // Both choices have an empty legacy low-ID bitmap, but are different sets.
    let changed = CpuExecutionOptions::new().with_allowed_cpus(&[300, 301]);
    assert!(executor.reconfigure_client(client, &changed).is_err());
    executor
        .reconfigure_client(client, &options.clone().with_allowed_cpus(&[300, 300]))
        .unwrap();
    assert!(inline_cpus_fit(&executor.inner, request(client), &[300]));

    let cpus = executor.inner.admission.cpu_mask(client);
    std::thread::scope(|scope| {
        scope
            .spawn(|| executor.unregister_client(client).unwrap())
            .join()
            .unwrap();
    });
    let other = executor
        .register_client(options.clone().with_allowed_cpus(&[3]))
        .unwrap();
    assert_ne!(other.index(), client.index());
    assert!(cpus.contains(300));
    assert!(!cpus.contains(3));
    drop(cpus);
    let reused = executor
        .register_client(options.with_allowed_cpus(&[3]))
        .unwrap();
    assert_eq!(reused.index(), client.index());
    assert_ne!(reused.generation(), client.generation());
    assert!(!inline_cpus_fit(&executor.inner, request(client), &[300]));
    assert!(!inline_cpus_fit(&executor.inner, request(reused), &[300]));
    assert!(inline_cpus_fit(&executor.inner, request(reused), &[3]));
}

#[cfg(feature = "parallel")]
#[test]
fn nested_grants_check_high_cpu_ids_without_truncating_them() {
    let executor = synthetic_executor();
    let high = executor
        .register_client(CpuExecutionOptions::new().with_allowed_cpus(&[300]))
        .unwrap();
    let low = executor
        .register_client(CpuExecutionOptions::new().with_allowed_cpus(&[3]))
        .unwrap();

    pin_worker(&executor, 300);
    // No jobs are published: exercise nested subset admission on a synthetic pin.
    let mut root = ExecutionGrant::issued(
        &executor.inner,
        IssuedGrant {
            team: 1,
            active: 0,
            client: ClientId::HOME,
            workers: worker_zero(),
            occupying: true,
            leased: false,
        },
    );
    root.caller = false;
    let _tls = GrantTls::enter(&root);

    executor
        .scoped_with(request(high), |team| {
            assert_eq!(team.team_size(), 1);
            assert!(team.exact_team(low, 1).is_err());
        })
        .unwrap();

    assert!(
        executor
            .scoped_with(request(low), |_| panic!(
                "incompatible nested placement admitted"
            ))
            .is_err()
    );

    struct WorkerScope;
    impl Drop for WorkerScope {
        fn drop(&mut self) {
            crate::runtime::admission::budget::mark_cpu_worker(false, 0);
        }
    }

    crate::runtime::admission::budget::mark_cpu_worker_slot(
        std::sync::Arc::as_ptr(&executor.inner).cast(),
        0,
        0,
    );
    let _worker = WorkerScope;

    let caller = CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly);
    let high = executor
        .register_client(caller.clone().with_allowed_cpus(&[300]))
        .unwrap();
    let low = executor
        .register_client(caller.with_allowed_cpus(&[3]))
        .unwrap();

    executor
        .scoped_with(request(high), |team| {
            assert_eq!(team.team_size(), 1);
            assert!(team.exact_team(low, 1).is_err());
        })
        .unwrap();

    assert!(
        executor
            .scoped_with(request(low), |_| panic!("caller escaped its CPU set"))
            .is_err()
    );

    executor.inner.workers[0]
        .pin_ok
        .store(false, Ordering::Release);

    assert!(
        executor
            .scoped_with(request(high), |_| panic!("unverified pin admitted"))
            .is_err()
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "HW-CPU-PLACEMENT: requires allowed OS CPUs below 256 and at least 256"]
#[allow(clippy::print_stderr)] // records native affinity evidence on the deployment host
fn native_sparse_affinity_survives_client_admission() {
    struct RestoreAffinity(Box<[u32]>);
    impl Drop for RestoreAffinity {
        fn drop(&mut self) {
            assert!(HardwareProfile::set_current_thread_affinity(&self.0));
        }
    }

    let original = HardwareProfile::current_thread_affinity_cpus().expect("known affinity");
    let low = *original
        .iter()
        .find(|&&cpu| cpu < 256)
        .expect("allowed low ID");
    let high = *original
        .iter()
        .find(|&&cpu| cpu >= 256)
        .expect("allowed high ID");
    let _restore = RestoreAffinity(original);
    assert!(HardwareProfile::set_current_thread_affinity(&[low, high]));

    let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(1)).unwrap();
    let options = CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly);
    let low_client = executor
        .register_client(options.clone().with_allowed_cpus(&[low]))
        .unwrap();
    let high_client = executor
        .register_client(options.clone().with_allowed_cpus(&[high]))
        .unwrap();
    let both = executor
        .register_client(options.with_allowed_cpus(&[low, high]))
        .unwrap();

    eprintln!(
        "sparse affinity before: {:?}",
        HardwareProfile::current_thread_affinity_cpus()
    );

    assert!(executor.scoped_with(request(low_client), |_| ()).is_err());
    assert!(executor.scoped_with(request(both), |_| ()).is_ok());
    assert!(HardwareProfile::set_current_thread_affinity(&[high]));
    eprintln!(
        "sparse affinity after: {:?}",
        HardwareProfile::current_thread_affinity_cpus()
    );

    executor
        .scoped_with(request(high_client), |team| {
            assert_eq!(team.team_size(), 1);
            team.run(|_| {}).unwrap();
            executor.scoped_with(request(high_client), |_| ()).unwrap();
            assert!(executor.scoped_with(request(low_client), |_| ()).is_err());
        })
        .unwrap();
}
