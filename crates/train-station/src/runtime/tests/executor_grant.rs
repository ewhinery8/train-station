use crate::Tensor;

#[cfg(feature = "parallel")]
use super::support::isolate_quiet_process;
struct GrantProbeKernel;
// SAFETY: eligibility and run delegate to the seed scalar add kernel after
// checking that ordinary dispatch attached an admitted serial grant.
unsafe impl crate::kernel::Kernel for GrantProbeKernel {
    type Attributes = ();
    fn supports(&self, attributes: &(), signature: crate::kernel::KernelSignature<'_>) -> bool {
        crate::kernels::AddCpuScalarKernel.supports(attributes, signature)
    }

    fn run(
        &self,
        attributes: &(),
        call: crate::kernel::KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, crate::TensorError> {
        let grant = call.grant().expect("serial grant");
        assert!(grant.admitted_workers() >= 1);
        assert!(grant.team_size() >= 1);
        crate::kernels::AddCpuScalarKernel.run(attributes, call)
    }
}

#[test]
fn ordinary_dispatch_obtains_serial_grant() {
    use crate::kernel::{KernelIdentity, KernelSpec};

    let mut builder = crate::runtime::Runtime::builder()
        .install(crate::runtime::BuiltinCpuProvider)
        .expect("builtin");

    builder
        .register_kernel(
            KernelSpec {
                operation: crate::operation::OperationIdentity {
                    name: "add",
                    version: "1.0.0",
                },
                identity: KernelIdentity {
                    name: "add_grant_probe",
                    version: "1.0.0",
                },
                priority: 50,
                provider: crate::runtime::ProviderIdentity::of::<crate::runtime::BuiltinCpuProvider>("1.0.0"),
            },
            GrantProbeKernel,
        )
        .expect("probe");

    let runtime = builder
        .dispatch_mode(crate::kernel::DispatchMode::force(
            "add_grant_probe",
            "1.0.0",
        ))
        .build()
        .expect("runtime");

    runtime.enter(|| {
        let left = Tensor::from_slice(&[1.0f32]).expect("left");
        let right = Tensor::from_slice(&[2.0f32]).expect("right");
        let output = left.add(&right).expect("add");
        assert_eq!(output.to_vec::<f32>().expect("values"), [3.0]);
    });
}

#[test]
fn smaller_client_budget_binds_a_serial_schedule() {
    use crate::kernel::{DispatchMode, ELEMENTWISE_GRAIN};
    use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
    use crate::tensor::Tensor;

    let n = ELEMENTWISE_GRAIN * 4;
    let values: Vec<f32> = (0..n).map(|value| (value % 11) as f32).collect();
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let left = Tensor::from_slice(&values).unwrap();
        let right = Tensor::from_slice(&values).unwrap();
        let _ = left.add(&right).unwrap().to_vec::<f32>().unwrap();
    });

    let path = runtime.selected_paths()[0];
    assert_eq!(path.workers(), 1);
    assert!(!path.fallback().as_str().is_empty());

    let err = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .dispatch_mode(DispatchMode::force_schedule(
            ("add_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
        .enter(|| {
            let left = Tensor::from_slice(&values).unwrap();
            let right = Tensor::from_slice(&values).unwrap();
            left.add(&right).and_then(|out| out.to_vec::<f32>())
        });
    assert!(err.is_err());
}

#[test]
#[cfg(feature = "parallel")]
fn exact_subset_covers_ranks_and_keeps_sibling_bounds() {
    if isolate_quiet_process(
        "TS_GRANT_SUBSET",
        "runtime::tests::executor_grant::exact_subset_covers_ranks_and_keeps_sibling_bounds",
    ) {
        return;
    }

    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::kernel::ResourceRequirements;
    use crate::runtime::{ClientId, CpuExecutionOptions, CpuExecutor};

    let exec =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor");

    // A three-core host grants no team of four.
    let limit = CpuExecutor::process_capacity();
    for (parent, want) in [(3usize, 1usize), (3, 2), (4, 1), (4, 2)]
        .into_iter()
        .filter(|&(parent, _)| parent <= limit)
    {
        exec.scoped(parent, |grant| {
            assert_eq!(grant.team_size(), parent);
            let exact = grant.exact_team(ClientId::HOME, want).expect("subset");
            assert_eq!(exact.team_size(), want);
            exact.bind(ResourceRequirements::new(want as u32).with_scratch(want as u64, true));
            let seen = AtomicUsize::new(0);
            let count = AtomicUsize::new(0);

            exact
                .run(|rank| {
                    seen.fetch_or(1 << rank, Ordering::Relaxed);
                    count.fetch_add(1, Ordering::Relaxed);
                })
                .expect("ranks");

            assert_eq!(count.load(Ordering::Relaxed), want);
            assert_eq!(seen.load(Ordering::Relaxed), (1usize << want) - 1);
            assert_eq!(exact.bound_scratch_bytes(), want as u64);
            assert!(exact.bound_barrier());
            assert_eq!(grant.bound_scratch_bytes(), 0);
        })
        .expect("parent");
    }

    exec.scoped(3, |grant| {
        let rejected = AtomicUsize::new(0);
        assert!(grant.exact_team(ClientId::HOME, 4).is_err());
        assert_eq!(rejected.load(Ordering::Relaxed), 0);

        grant.bind(ResourceRequirements::new(3).with_scratch(3, false));
        let left = grant.exact_team(ClientId::HOME, 2).expect("two");
        let right = grant.exact_team(ClientId::HOME, 1).expect("one");
        left.bind(ResourceRequirements::new(2).with_scratch(20, true));
        right.bind(ResourceRequirements::new(1).with_scratch(10, false));

        assert_eq!(left.bound_scratch_bytes(), 20);
        assert_eq!(right.bound_scratch_bytes(), 10);
        assert_eq!(grant.bound_scratch_bytes(), 3);
        assert!(left.bound_barrier());
        assert!(!right.bound_barrier());
    })
    .expect("siblings");

    let narrow = exec
        .register_client(CpuExecutionOptions::new().with_max_workers(1))
        .expect("narrow");

    exec.scoped(4, |grant| {
        assert!(grant.exact_team(narrow, 2).is_err());
        assert_eq!(grant.exact_team(narrow, 1).expect("one").team_size(), 1);
    })
    .expect("limit");
    exec.unregister_client(narrow).expect("release");

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        exec.scoped(3, |grant| {
            let exact = grant.exact_team(ClientId::HOME, 2).expect("two");
            exact
                .run(|rank| {
                    if rank == 1 {
                        panic!("rank failed");
                    }
                })
                .expect("run");
        })
        .expect("scoped");
    }));
    assert!(panicked.is_err());
}

#[test]
#[cfg(feature = "parallel")]
fn restricted_numeric_bodies_run_on_cpu_zero() {
    if isolate_quiet_process(
        "TS_GRANT_AFFINITY",
        "runtime::tests::executor_grant::restricted_numeric_bodies_run_on_cpu_zero",
    ) {
        return;
    }

    use crate::Tensor;
    use crate::runtime::{
        AffinityPolicy, BuiltinCpuProvider, CpuExecutionOptions, HardwareProfile, Runtime,
    };

    let profile = HardwareProfile::detect();

    if !profile.cpu_ids_known() || !profile.allowed_cpus().contains(&0) {
        return;
    }

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_allowed_cpus(&[0])
                .with_affinity(AffinityPolicy::Required),
        )
        .build()
        .expect("runtime");

    runtime.enter(|| {
        crate::runtime::reset_numeric_affinity();
        let left = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
        let right = Tensor::from_slice(&[3.0f32, 4.0]).unwrap();
        assert_eq!(
            left.add(&right).unwrap().to_vec::<f32>().unwrap(),
            vec![4.0, 6.0]
        );
        assert_eq!(crate::runtime::numeric_affinity(), 1);

        crate::runtime::reset_numeric_affinity();
        let mut copied = Tensor::from_slice(&[0.0f32, 0.0]).unwrap();
        copied.copy_(&left).unwrap();
        assert_eq!(copied.to_vec::<f32>().unwrap(), vec![1.0, 2.0]);
        assert_eq!(crate::runtime::numeric_affinity(), 1);

        crate::runtime::reset_numeric_affinity();
        assert_eq!(
            Tensor::from_slice(&[1.0f32, 2.0, 3.0])
                .unwrap()
                .sum()
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            vec![6.0]
        );
        assert_eq!(crate::runtime::numeric_affinity(), 1);

        crate::runtime::reset_numeric_affinity();
        let base = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        assert_eq!(
            base.transpose(0, 1)
                .unwrap()
                .contiguous()
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            vec![1.0, 3.0, 2.0, 4.0]
        );
        assert_eq!(crate::runtime::numeric_affinity(), 1);

        crate::runtime::reset_numeric_affinity();
        let mut filled = Tensor::from_slice(&[0.0f32, 0.0]).unwrap();
        filled.fill_(5.0).unwrap();
        assert_eq!(filled.to_vec::<f32>().unwrap(), vec![5.0, 5.0]);
        assert_eq!(crate::runtime::numeric_affinity(), 1);

        crate::runtime::reset_numeric_affinity();
        let transposed = base.transpose(0, 1).unwrap();
        let _ = transposed
            .add(&transposed)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(crate::runtime::numeric_affinity(), 1);

        crate::runtime::reset_numeric_affinity();
        let leaf = Tensor::from_slice(&[2.0f32])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let wide = Tensor::from_slice(&[1.0f32, 3.0]).unwrap();
        let loss = leaf.add(&wide).unwrap().sum().unwrap();
        loss.backward().unwrap();
        assert_eq!(crate::runtime::numeric_affinity(), 1);

        crate::runtime::reset_numeric_affinity();
        let base_leaf = Tensor::from_slice(&[2.0f32])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let squared = base_leaf.square().unwrap().sum().unwrap();
        squared.backward().unwrap();
        assert_eq!(crate::runtime::numeric_affinity(), 1);
    });
}
