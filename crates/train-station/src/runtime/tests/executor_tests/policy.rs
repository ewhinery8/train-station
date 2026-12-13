//! Caller-only admission and the no-helper build.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::thread;

use crate::error::{ErrorKind, TensorError};
use crate::kernel::ELEMENTWISE_GRAIN;
use crate::runtime::{
    AdmissionPriority, AdmissionRequest, BuiltinCpuProvider, ClientId, CpuExecutionOptions,
    CpuExecutor, CpuPreparation, CpuThreading, HardwareProfile, Provider, Runtime, RuntimeBuilder,
};
use crate::tensor::Tensor;

fn caller_only(workers: u32) -> CpuExecutionOptions {
    CpuExecutionOptions::new()
        .with_threading(CpuThreading::CallerOnly)
        .with_max_workers(workers)
}

fn caller_runtime(executor: Arc<CpuExecutor>, workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_executor(executor)
        .cpu_execution(caller_only(workers))
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime")
}

struct HelperRequired;

impl Provider for HelperRequired {
    fn install(&self, _builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        Ok(())
    }

    fn requires_library_helpers(&self) -> bool {
        true
    }
}

#[test]
fn threading_defaults_permit_helpers_only_when_the_feature_is_compiled() {
    assert_eq!(
        CpuExecutionOptions::DEFAULT.threading(),
        CpuThreading::HelpersAllowed
    );
    assert!(!CpuThreading::CallerOnly.permits_library_helpers());
    assert_eq!(
        CpuThreading::HelpersAllowed.permits_library_helpers(),
        cfg!(feature = "parallel")
    );
    assert_eq!(CpuThreading::CallerOnly.as_str(), "caller_only");
}

#[test]
fn caller_only_ceiling_above_one_admits_a_team_of_one() {
    const FLAG: &str = "TS_POLICY_CEILING";
    const EXACT: &str = "runtime::tests::executor_tests::policy::caller_only_ceiling_above_one_admits_a_team_of_one";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }
    let exec = CpuExecutor::try_new(caller_only(8)).expect("executor");
    assert_eq!(exec.client_worker_limit(ClientId::HOME), 1);
    let before = CpuExecutor::process_callers();

    exec.scoped(8, |grant| {
        assert_eq!(grant.team_size(), 1);
        assert!(!grant.places_on_worker());
        grant.run(|_| {}).expect("inline");
        exec.scoped(4, |nested| {
            assert_eq!(nested.team_size(), 1);
            assert!(!nested.places_on_worker());
        })
        .expect("nested");
    })
    .expect("scope");

    assert_eq!(exec.started_worker_count(), 0);
    // The calling thread keeps one idle admission share until it exits.
    assert_eq!(CpuExecutor::process_callers(), before + 1);

    exec.refresh_topology().expect("refresh");
    exec.scoped(8, |_| {}).expect("after refresh");

    assert_eq!(exec.started_worker_count(), 0);
    assert_eq!(CpuExecutor::process_callers(), before + 1);
}

#[test]
fn caller_only_rejects_a_cpu_the_caller_cannot_use() {
    const FLAG: &str = "TS_POLICY_PLACE";
    const EXACT: &str =
        "runtime::tests::executor_tests::policy::caller_only_rejects_a_cpu_the_caller_cannot_use";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }
    let profile = HardwareProfile::detect();
    let caller = HardwareProfile::current_thread_affinity_cpus().unwrap_or_default();

    let Some(foreign) = profile
        .allowed_cpus()
        .iter()
        .copied()
        .find(|cpu| !caller.contains(cpu))
    else {
        return;
    };

    let exec = CpuExecutor::try_new(caller_only(4)).expect("executor");
    let client = exec
        .register_client(caller_only(4).with_allowed_cpus(&[foreign]))
        .expect("client");
    let before = exec.helper_activity();

    let error = exec
        .scoped_with(
            AdmissionRequest::new(client, 4, AdmissionPriority::Production),
            |_| {},
        )
        .expect_err("foreign cpu");

    assert_eq!(error.kind(), ErrorKind::Catalog);
    assert!(error.to_string().contains("incompatible"));
    assert_eq!(exec.helper_activity(), before);
    assert_eq!(CpuExecutor::process_callers(), 0);

    exec.unregister_client(client).expect("release");
}

#[test]
fn caller_only_numeric_work_does_not_submit_on_a_shared_executor() {
    const FLAG: &str = "TS_POLICY_SHARED";
    const EXACT: &str = "runtime::tests::executor_tests::policy::caller_only_numeric_work_does_not_submit_on_a_shared_executor";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }
    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor"),
    );

    if cfg!(feature = "parallel") {
        exec.scoped(2, |grant| {
            assert!(grant.team_size() >= 1);
            grant.run(|_| {}).expect("helper team");
        })
        .expect("helpers");
        if exec.started_worker_count() == 0 {
            return;
        }
    }

    let before = exec.helper_activity();
    let runtime = caller_runtime(Arc::clone(&exec), 8);

    assert_eq!(
        runtime
            .cpu_executor()
            .client_worker_limit(runtime.cpu_client()),
        1
    );

    let n = ELEMENTWISE_GRAIN * 4;
    let values: Vec<f32> = (0..n).map(|value| (value % 19) as f32).collect();

    runtime.enter(|| {
        let left = Tensor::from_slice(&values).expect("left");
        let right = Tensor::from_slice(&values).expect("right");
        let pending = left.add(&right).expect("add");
        let sum = pending.eval().expect("eval");
        assert_eq!(sum.to_vec::<f32>().expect("values")[0], values[0] * 2.0);

        let ones = Tensor::ones(&[1, 3]).expect("ones");
        let empty = Tensor::zeros(&[0, 3])
            .expect("empty")
            .add(&ones)
            .expect("broadcast");
        assert_eq!(empty.numel(), 0);

        let tail = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]).expect("tail");
        assert_eq!(tail.add(&tail).expect("tail add").numel(), 7);

        let tracked = Tensor::scalar(3.0f32)
            .expect("scalar")
            .requires_grad(true)
            .expect("track");
        let squared = tracked.square().expect("square");
        let out = squared.eval().expect("square eval");
        out.backward().expect("backward");
        let grad = tracked.grad().expect("grad");
        assert_eq!(grad.to_vec::<f32>().expect("grad values"), vec![6.0]);

        let bad = Tensor::from_slice(&[1.0f32, 2.0]).expect("bad");
        let other = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).expect("other");
        match bad.add(&other) {
            Err(error) => assert_eq!(error.kind(), ErrorKind::Shape),
            Ok(_) => panic!("expected a shape error"),
        }
    });

    let paths = runtime.selected_paths();
    assert!(!paths.is_empty());
    assert!(paths.iter().all(|path| path.workers() == 1));
    assert_eq!(exec.helper_activity(), before);

    drop(runtime);
    assert_eq!(CpuExecutor::process_callers(), 0);
}

#[test]
fn application_threads_share_admission_without_library_helpers() {
    const FLAG: &str = "TS_POLICY_OWNERS";
    const EXACT: &str = "runtime::tests::executor_tests::policy::application_threads_share_admission_without_library_helpers";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }
    let exec = Arc::new(CpuExecutor::try_new(caller_only(4)).expect("executor"));
    let before = exec.helper_activity();

    thread::scope(|scope| {
        for _ in 0..2 {
            let exec = Arc::clone(&exec);
            scope.spawn(move || {
                let runtime = caller_runtime(exec, 4);
                runtime.enter(|| {
                    let value = Tensor::from_slice(&[1.0f32, 2.0]).expect("value");
                    let sum = value.add(&value).expect("add");
                    assert_eq!(sum.to_vec::<f32>().expect("values"), vec![2.0, 4.0]);
                });
            });
        }
    });

    assert_eq!(exec.helper_activity(), before);
    assert_eq!(CpuExecutor::process_callers(), 0);
}

#[test]
fn caller_only_unwind_releases_admission() {
    const FLAG: &str = "TS_POLICY_UNWIND";
    const EXACT: &str =
        "runtime::tests::executor_tests::policy::caller_only_unwind_releases_admission";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }
    let exec = CpuExecutor::try_new(caller_only(4)).expect("executor");
    let before = CpuExecutor::process_callers();

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        exec.scoped(4, |_| panic!("owner failure")).expect("scope");
    }));

    assert!(panicked.is_err());
    assert_eq!(CpuExecutor::process_callers(), before + 1);

    exec.scoped(4, |_| {}).expect("reuse");
    assert_eq!(exec.started_worker_count(), 0);
    assert_eq!(CpuExecutor::process_callers(), before + 1);
}

#[test]
fn helper_required_providers_fail_at_install_when_helpers_are_unavailable() {
    let caller = Runtime::builder()
        .cpu_execution(caller_only(2))
        .install(HelperRequired);
    assert_eq!(caller.expect_err("caller").kind(), ErrorKind::Catalog);

    let plain = Runtime::builder().install(HelperRequired);
    if cfg!(feature = "parallel") {
        plain.expect("helpers permitted");
    } else {
        assert_eq!(plain.expect_err("no feature").kind(), ErrorKind::Catalog);
    }

    Runtime::builder()
        .cpu_execution(caller_only(2))
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("serial builtin");
}

#[test]
fn omitted_parallel_feature_does_not_start_helpers_for_the_default_policy() {
    if cfg!(feature = "parallel") {
        return;
    }
    let exec =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(8)).expect("executor");

    exec.scoped(8, |grant| {
        assert_eq!(grant.team_size(), 1);
        assert!(!grant.places_on_worker());
        grant.run(|_| {}).expect("inline");
    })
    .expect("scope");

    assert_eq!(exec.started_worker_count(), 0);
}

#[test]
fn caller_only_preparation_and_reduction_do_not_submit_on_a_shared_executor() {
    const FLAG: &str = "TS_POLICY_PREPARATION";
    const EXACT: &str = "runtime::tests::executor_tests::policy::caller_only_preparation_and_reduction_do_not_submit_on_a_shared_executor";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }
    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor"),
    );

    if cfg!(feature = "parallel") {
        exec.scoped(2, |grant| grant.run(|_| {}).expect("helper team"))
            .expect("helpers");
        assert!(exec.started_worker_count() > 0, "helpers must exist");
    }

    let before = exec.helper_activity();
    let runtime = caller_runtime(Arc::clone(&exec), 8);
    const EXTENT: usize = 256;

    runtime.enter(|| {
        // Large enough that a permitted client would pack the right operand and
        // partition the product and the reduction across helpers.
        let left = Tensor::from_iter(
            (0..EXTENT * EXTENT).map(|index| (index % 7) as f32),
            &[EXTENT, EXTENT],
        )
        .unwrap();

        let right = Tensor::from_iter(
            (0..EXTENT * EXTENT).map(|index| (index % 5) as f32),
            &[EXTENT, EXTENT],
        )
        .unwrap();

        let product = left.matmul(&right).unwrap();
        let values = product.to_vec::<f32>().unwrap();

        for (col, value) in values[..EXTENT].iter().enumerate() {
            let exact: usize = (0..EXTENT)
                .map(|inner| (inner % 7) * ((inner * EXTENT + col) % 5))
                .sum();
            assert_eq!(*value, exact as f32, "column {col}");
        }

        let total = product.sum().unwrap().to_vec::<f32>().unwrap()[0];
        let expected: f64 = (0..EXTENT)
            .map(|row| {
                (0..EXTENT)
                    .map(|col| {
                        (0..EXTENT)
                            .map(|inner| {
                                (((row * EXTENT + inner) % 7) * ((inner * EXTENT + col) % 5)) as f64
                            })
                            .sum::<f64>()
                    })
                    .sum::<f64>()
            })
            .sum();

        assert!((f64::from(total) - expected).abs() <= expected * 1e-5);
    });

    let paths = runtime.selected_paths();
    assert!(!paths.is_empty());
    assert!(paths.iter().all(|path| path.workers() == 1));
    assert_eq!(exec.helper_activity(), before);

    drop(runtime);
    assert_eq!(CpuExecutor::process_callers(), 0);
}

#[test]
fn zero_max_workers_clamps_to_the_caller_for_home_registered_and_runtime_clients() {
    const FLAG: &str = "TS_POLICY_ZERO_WORKERS";
    const EXACT: &str = "runtime::tests::executor_tests::policy::zero_max_workers_clamps_to_the_caller_for_home_registered_and_runtime_clients";
    if crate::runtime::tests::support::isolate_quiet_process(FLAG, EXACT) {
        return;
    }
    let zero = CpuExecutionOptions::new().with_max_workers(0);
    assert_eq!(zero.max_workers(), Some(0));

    let exec = Arc::new(CpuExecutor::try_new(zero.clone()).expect("zero is accepted"));
    let registered = exec.register_client(zero.clone()).expect("registered");
    assert_eq!(exec.client_worker_limit(ClientId::HOME), 1);
    assert_eq!(exec.client_worker_limit(registered), 1);

    // Neither client is refused work or granted a helper.
    exec.scoped(8, |grant| {
        assert_eq!(grant.team_size(), 1);
        grant.run(|_| {}).expect("inline");
    })
    .expect("home scope");
    assert_eq!(exec.started_worker_count(), 0);

    let runtime = Runtime::builder()
        .cpu_executor(Arc::clone(&exec))
        .cpu_execution(zero)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime accepts zero");

    runtime.enter(|| {
        let sum = Tensor::from_iter((0..4096).map(|index| index as f32), &[4096])
            .unwrap()
            .sum()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0];
        assert_eq!(sum, 8_386_560.0);
    });

    assert!(
        runtime
            .selected_paths()
            .iter()
            .all(|path| path.workers() == 1)
    );
    assert_eq!(exec.started_worker_count(), 0);

    drop(runtime);
    exec.unregister_client(registered).expect("release");
}

#[test]
fn preparation_permission_is_per_client_and_never_a_helper_grant() {
    let options = CpuExecutionOptions::new();
    assert_eq!(options.preparation(), CpuPreparation::Allowed);
    let off = options.clone().with_preparation(CpuPreparation::Disabled);
    assert_eq!(off.preparation(), CpuPreparation::Disabled);
    assert_ne!(off, options);

    let exec = CpuExecutor::try_new(off.clone()).expect("executor");
    let allowed = exec.register_client(options).expect("allowed");
    let disabled = exec.register_client(off.clone()).expect("disabled");
    // A caller-only client can be neither widened nor changed by the setting.
    let serial = exec.register_client(caller_only(4)).expect("serial");
    assert!(!exec.client_prepares(ClientId::HOME));
    assert!(exec.client_prepares(allowed));
    assert!(!exec.client_prepares(disabled));
    assert!(exec.client_prepares(serial));
    assert_eq!(exec.client_worker_limit(serial), 1);
    assert_eq!(
        exec.client_worker_limit(disabled),
        exec.client_worker_limit(allowed)
    );
    exec.scoped(8, |grant| grant.run(|_| {}).expect("inline"))
        .expect("home scope");

    exec.unregister_client(disabled).expect("release");
    assert!(
        !exec.client_prepares(disabled),
        "a stale client prepares nothing"
    );
    exec.unregister_client(allowed).expect("release");
    exec.unregister_client(serial).expect("release");
}
