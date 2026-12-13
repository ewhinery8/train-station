use crate::Tensor;
use crate::error::ErrorKind;
use crate::runtime::{BuiltinCpuProvider, Runtime};

#[test]
fn nested_owner_scope_restores_on_unwind() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let previous = crate::runtime::default_runtime().expect("default owner");
    let outer = previous.fork();
    let inner = outer.fork();
    assert!(!outer.same_owner(&inner));
    assert!(outer.same_catalog(&inner) && outer.same_pool(&inner));

    outer.enter(|| {
        let result = catch_unwind(AssertUnwindSafe(|| {
            inner.enter(|| {
                assert!(
                    crate::runtime::default_runtime()
                        .unwrap()
                        .same_owner(&inner)
                );
                panic!("scope unwind");
            })
        }));
        assert!(result.is_err());
        assert!(
            crate::runtime::default_runtime()
                .unwrap()
                .same_owner(&outer)
        );
    });

    assert!(
        crate::runtime::default_runtime()
            .unwrap()
            .same_owner(&previous)
    );
}

#[test]
fn second_install_of_f32_fails_catalog() {
    let error = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("first builtin install")
        .install(BuiltinCpuProvider)
        .expect_err("duplicate F32 identity");
    assert_eq!(error.kind(), ErrorKind::Catalog);
}

#[test]
fn forced_unknown_kernel_does_not_fall_back() {
    use crate::kernel::{DispatchMode, KernelFeature, KernelIdentity};
    use crate::tensor::Tensor;

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .dispatch_mode(DispatchMode::force("missing_kernel", "1.0.0"))
        .build()
        .expect("build");

    runtime.enter(|| {
        let left = Tensor::from_slice(&[1.0f32, 2.0]).expect("left");
        let right = Tensor::from_slice(&[3.0f32, 4.0]).expect("right");
        let output = left.add(&right).expect("deferred");
        let error = output.to_vec::<f32>().expect_err("forced path rejected");
        assert_eq!(error.kind(), ErrorKind::Catalog);
    });

    let mut builder = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin");
    builder
        .label_kernel_feature(
            KernelIdentity {
                name: "add_cpu_scalar",
                version: "1.0.0",
            },
            KernelFeature::new("scalar"),
        )
        .expect("label");
    let disabled = builder
        .disable_kernel_feature(KernelFeature::new("scalar"))
        .dispatch_mode(DispatchMode::force("add_cpu_scalar", "1.0.0"))
        .build()
        .expect("build");

    disabled.enter(|| {
        let left = Tensor::from_slice(&[1.0f32]).expect("left");
        let right = Tensor::from_slice(&[2.0f32]).expect("right");
        let output = left.add(&right).expect("deferred");
        let error = output.to_vec::<f32>().expect_err("disabled force rejected");
        assert_eq!(error.kind(), ErrorKind::Catalog);
    });
}

struct ReassocAddKernel;
// SAFETY: eligibility and run delegate to the seed scalar add kernel;
// this type only declares a stricter Numerics requirement for selection.
unsafe impl crate::kernel::Kernel for ReassocAddKernel {
    type Attributes = ();
    const REQUIRED_NUMERICS: crate::operation::Numerics =
        crate::operation::Numerics::STRICT.allow_reassociation();

    fn supports(&self, attributes: &(), signature: crate::kernel::KernelSignature<'_>) -> bool {
        crate::kernels::AddCpuScalarKernel.supports(attributes, signature)
    }

    fn run(
        &self,
        attributes: &(),
        call: crate::kernel::KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, crate::TensorError> {
        crate::kernels::AddCpuScalarKernel.run(attributes, call)
    }
}

fn install_reassoc_add(
    builder: &mut crate::runtime::RuntimeBuilder,
) -> Result<(), crate::TensorError> {
    builder.register_kernel(
        crate::kernel::KernelSpec {
            operation: crate::operation::OperationIdentity {
                name: "add",
                version: "1.0.0",
            },
            identity: crate::kernel::KernelIdentity {
                name: "add_cpu_reassoc",
                version: "1.0.0",
            },
            priority: 15,
            provider: crate::runtime::ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        ReassocAddKernel,
    )
}

#[test]
fn forced_specialist_cannot_violate_strict_policy() {
    use crate::kernel::DispatchMode;
    use crate::tensor::Tensor;

    let mut builder = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin");
    install_reassoc_add(&mut builder).expect("specialist");
    let strict = builder
        .dispatch_mode(DispatchMode::force("add_cpu_reassoc", "1.0.0"))
        .build()
        .expect("build");
    assert!(strict.numerics().is_strict());

    strict.enter(|| {
        let left = Tensor::from_slice(&[1.0f32, 2.0]).expect("left");
        let right = Tensor::from_slice(&[3.0f32, 4.0]).expect("right");
        let output = left.add(&right).expect("deferred");
        let error = output
            .to_vec::<f32>()
            .expect_err("strict force rejected specialist");
        assert_eq!(error.kind(), ErrorKind::Catalog);
    });

    let mut automatic = Runtime::builder()
        .dispatch_trace_limit(16)
        .install(BuiltinCpuProvider)
        .expect("builtin");
    install_reassoc_add(&mut automatic).expect("specialist");
    let automatic = automatic.build().expect("build");

    automatic.enter(|| {
        let left = Tensor::from_slice(&[1.0f32, 2.0]).expect("left");
        let right = Tensor::from_slice(&[3.0f32, 4.0]).expect("right");
        let output = left.add(&right).expect("add");
        assert_eq!(output.to_vec::<f32>().expect("values"), [4.0, 6.0]);
        assert_ne!(
            automatic.selected_paths().last().map(|id| id.name),
            Some("add_cpu_reassoc")
        );
    });
}

#[test]
fn numerics_policy_survives_invocation_capture() {
    use crate::kernel::DispatchMode;
    use crate::tensor::Tensor;
    let policy = crate::operation::Numerics::strict().allow_reassociation();
    let mut builder = Runtime::builder()
        .dispatch_trace_limit(16)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .numerics(policy);
    install_reassoc_add(&mut builder).expect("specialist");
    let runtime = builder
        .dispatch_mode(DispatchMode::force("add_cpu_reassoc", "1.0.0"))
        .build()
        .expect("build");

    assert_eq!(runtime.numerics(), policy);
    assert!(!runtime.numerics().permits_contraction());

    runtime.enter(|| {
        let left = Tensor::from_slice(&[1.0f32, 2.0]).expect("left");
        let right = Tensor::from_slice(&[3.0f32, 4.0]).expect("right");
        let output = left.add(&right).expect("add");
        assert_eq!(output.to_vec::<f32>().expect("values"), [4.0, 6.0]);
        assert_eq!(
            runtime.selected_paths().last().map(|id| id.name),
            Some("add_cpu_reassoc")
        );
    });

    let add = runtime
        .catalog()
        .lookup_operation(crate::operation::OperationIdentity {
            name: "add",
            version: "1.0.0",
        })
        .expect("add");

    assert_eq!(
        add.failure(),
        crate::operation::FailureBehavior::ContentTotal
    );
    assert_eq!(
        add.fusion_barrier(),
        crate::operation::FusionBarrier::Eligible
    );
}

#[test]
fn dispatch_tracing_is_opt_in_bounded_and_owner_local() {
    let plain = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let traced = Runtime::builder()
        .dispatch_trace_limit(2)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for runtime in [&plain, &traced] {
        runtime.enter(|| {
            for _ in 0..3 {
                Tensor::scalar(2.0f32)
                    .unwrap()
                    .square()
                    .unwrap()
                    .eval()
                    .unwrap();
            }
        });
    }

    assert!(plain.selected_paths().is_empty());
    assert_eq!(plain.inner.selected_paths.borrow().capacity(), 0);
    assert!(!plain.dispatch_trace_truncated());
    assert_eq!(traced.selected_paths().len(), 2);
    assert!(traced.dispatch_trace_truncated());

    let fork = traced.fork();
    assert!(fork.selected_paths().is_empty());
    assert!(!fork.dispatch_trace_truncated());

    traced.clear_selected_paths();
    assert!(traced.selected_paths().is_empty());
    assert!(!traced.dispatch_trace_truncated());

    traced.enter(|| {
        Tensor::scalar(1.0f32)
            .unwrap()
            .square()
            .unwrap()
            .eval()
            .unwrap();
    });

    assert_eq!(traced.selected_paths().len(), 1);
}

#[test]
fn forks_keep_registration_alive_until_the_last_owner_drops() {
    let parent = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let executor = std::sync::Arc::clone(parent.cpu_executor());
    let client = parent.cpu_client();
    let fork = parent.fork();
    let survivor = fork.fork();
    drop(parent);
    drop(fork);

    survivor.enter(|| {
        assert_eq!(
            Tensor::scalar(2f32)
                .unwrap()
                .square()
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [4.0]
        );
    });

    drop(survivor);
    let request = crate::runtime::AdmissionRequest::new(
        client,
        1,
        crate::runtime::AdmissionPriority::Production,
    );

    assert_eq!(
        executor.scoped_with(request, |_| ()).unwrap_err().kind(),
        ErrorKind::Catalog
    );
}

#[test]
fn fork_reuses_executor_and_one_budget() {
    use std::sync::Arc;

    use crate::runtime::{CpuExecutionOptions, CpuExecutor};

    if std::env::var("TS_CATALOG_FORK").as_deref() != Ok("1") {
        super::support::assert_exact_child_passes(
            "runtime::tests::catalog::fork_reuses_executor_and_one_budget",
            ("TS_CATALOG_FORK", "1"),
            None,
        );
        return;
    }

    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );
    let reserved = CpuExecutor::process_reserved();
    let left = crate::runtime::Runtime::builder()
        .install(crate::runtime::BuiltinCpuProvider)
        .expect("builtin")
        .cpu_executor(Arc::clone(&exec))
        .build()
        .expect("left");
    let right = left.fork();

    assert!(Arc::ptr_eq(left.cpu_executor(), right.cpu_executor()));
    assert_eq!(CpuExecutor::process_reserved(), reserved);

    let storage = exec.task_storage();
    exec.scoped(2, |grant| grant.run(|_| {}).expect("run"))
        .expect("scoped");
    assert_eq!(storage, exec.task_storage());

    let ids = exec.worker_thread_ids();
    exec.scoped(2, |grant| grant.run(|_| {}).expect("run"))
        .expect("again");

    if exec.started_worker_count() >= 2 {
        assert_eq!(ids, exec.worker_thread_ids());
        assert!(!ids.is_empty());
    }
}

#[test]
fn placement_reports_restricted_cpu_and_affinity() {
    use crate::runtime::{AffinityPolicy, CpuExecutionOptions, CpuExecutor, PinningSupport};

    let profile = crate::runtime::HardwareProfile::detect();
    assert!(profile.logical_processor_count() >= 1);

    match profile.pinning() {
        PinningSupport::HardAffinity | PinningSupport::Unsupported | PinningSupport::Unknown => {}
    }

    if profile.cpu_ids_known() {
        let cpu = profile.allowed_cpus()[0];
        let exec = CpuExecutor::try_new(
            CpuExecutionOptions::new()
                .with_max_workers(1)
                .with_allowed_cpus(&[cpu]),
        )
        .expect("restricted");

        assert_eq!(exec.hardware().allowed_cpus(), &[cpu]);
        assert_eq!(exec.hardware().diagnostic_cpus(), cpu.to_string());
    }

    let required =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_affinity(AffinityPolicy::Required));

    match profile.pinning() {
        PinningSupport::HardAffinity => assert!(required.is_ok()),
        _ => {
            assert_eq!(
                required.expect_err("required").kind(),
                crate::error::ErrorKind::Catalog
            )
        }
    }
}

#[test]
fn scoped_progress_one_worker_nested_saturated_cap_panic_and_drop() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;

    use crate::runtime::{CpuExecutionOptions, CpuExecutor};

    let exec = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).expect("executor"),
    );

    exec.scoped(1, |grant| {
        assert_eq!(grant.team_size(), 1);
        grant.run(|_| {}).expect("serial")
    })
    .expect("one worker");

    exec.scoped(2, |grant| {
        exec.scoped(8, |nested| {
            assert_eq!(nested.team_size(), grant.team_size());
            nested.run(|_| {}).expect("nested run")
        })
        .expect("nested")
    })
    .expect("nested call");

    let epoch = exec.topology_epoch();
    exec.refresh_topology().expect("refresh");
    assert!(exec.topology_epoch() >= epoch);

    if exec.worker_capacity() >= 2 {
        let hold = Arc::new(AtomicBool::new(false));
        let acquired = Arc::new(AtomicBool::new(false));
        let fallback_team = Arc::new(AtomicUsize::new(0));

        let busy = Arc::clone(&exec);
        let hold_busy = Arc::clone(&hold);
        let acquired_busy = Arc::clone(&acquired);

        let worker = thread::spawn(move || {
            busy.scoped(2, |grant| {
                acquired_busy.store(true, Ordering::Release);
                grant
                    .run(|_| {
                        for _ in 0..50_000_000 {
                            if hold_busy.load(Ordering::Acquire) {
                                break;
                            }
                            thread::yield_now();
                        }
                    })
                    .expect("busy")
            })
            .expect("hold team")
        });

        while !acquired.load(Ordering::Acquire) {
            thread::yield_now();
        }

        let fallback = Arc::clone(&exec);
        let recorded = Arc::clone(&fallback_team);

        let second = thread::spawn(move || {
            fallback
                .scoped(2, |grant| {
                    recorded.store(grant.team_size(), Ordering::Release);
                    grant.run(|_| {}).expect("inline")
                })
                .expect("saturated")
        });
        second.join().expect("no deadlock");
        hold.store(true, Ordering::Release);
        worker.join().expect("busy finished");
        assert_eq!(fallback_team.load(Ordering::Acquire), 1);

        exec.set_capacity(1).expect("lower");
        exec.scoped(2, |grant| {
            assert_eq!(grant.team_size(), 1);
            grant.run(|_| {}).expect("after cap")
        })
        .expect("lowered cap");
    }

    let hits = Arc::new(AtomicUsize::new(0));
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        exec.scoped(2, |grant| {
            grant
                .run(|rank| {
                    hits.fetch_add(1, Ordering::AcqRel);
                    if rank == 0 {
                        panic!("partial submission");
                    }
                })
                .expect("run panics")
        })
        .expect("scoped panics")
    }));

    assert!(panicked.is_err());
    exec.scoped(2, |grant| grant.run(|_| {}).expect("recovered"))
        .expect("after panic");

    exec.scoped(2, |grant| {
        grant
            .run(|_| {
                if crate::runtime::executor::in_cpu_worker() {
                    assert!(crate::runtime::default_runtime().is_err());
                }
            })
            .expect("worker tls")
    })
    .expect("worker cannot own");

    let leftover = Arc::clone(&exec);
    leftover
        .scoped(2, |grant| grant.run(|_| {}).expect("work"))
        .expect("clone");
    drop(leftover);
    drop(exec);
}
