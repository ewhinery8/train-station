use super::*;

#[test]
fn plan_provider_reenumerates_smaller_grants_and_changed_hardware_epoch() {
    use std::sync::{Arc, atomic::AtomicUsize};

    use train_station::TensorError;
    use train_station::kernel::{
        ConfigurationQuery, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature,
        KernelSpec,
    };
    use train_station::operation::{
        Arity, EffectSet, FailureBehavior, OperationDomain, OperationSpec, OutputAlias,
    };
    use train_station::runtime::ProviderIdentity;
    if isolate_quiet_process(
        "TS_PLAN_QUERY",
        "selection::plan_provider_reenumerates_smaller_grants_and_changed_hardware_epoch",
    ) {
        return;
    }

    static LIMITS: AtomicUsize = AtomicUsize::new(0);
    #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
    struct QueryKernel;
    // SAFETY: delegates to the existing fully initialized mark kernel and offers
    // exactly one of its complete configurations for each actual query ceiling.
    unsafe impl Kernel for QueryKernel {
        type Attributes = ();
        fn supports(&self, attributes: &(), signature: KernelSignature<'_>) -> bool {
            MarkKernel.supports(attributes, signature)
        }

        fn configurations(
            &self,
            attributes: &(),
            query: ConfigurationQuery<'_>,
        ) -> ConfigurationSet {
            LIMITS.fetch_or(1 << query.worker_limit(), Ordering::Relaxed);
            let workers = if query.worker_limit() >= 2 { 2 } else { 1 };
            let mut result = ConfigurationSet::EMPTY;
            for configuration in MarkKernel.configurations(attributes, query).as_slice() {
                if configuration.workers() == workers {
                    assert_eq!(result.push(*configuration), CandidateAdmission::Admitted);
                }
            }
            result
        }

        fn run(&self, attributes: &(), call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
            MarkKernel.run(attributes, call)
        }
    }

    let options = CpuExecutionOptions::new().with_max_workers(2);
    let executor = Arc::new(train_station::runtime::CpuExecutor::try_new(options.clone()).unwrap());
    let mut builder = Runtime::builder()
        .cpu_executor(executor)
        .cpu_execution(options)
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .unwrap();

    builder
        .register_operation::<Mark>(OperationSpec {
            identity: MARK,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();
    builder
        .register_kernel(
            KernelSpec {
                operation: MARK,
                identity: KernelIdentity {
                    name: "query_mark_cpu",
                    version: "1.0.0",
                },
                priority: 0,
                provider: ProviderIdentity::of::<QueryKernel>("1.0.0"),
            },
            QueryKernel,
        )
        .unwrap();
    let runtime = builder.build().unwrap();

    runtime.enter(|| {
        let input = Tensor::from_slice(&[0.0f32; 8]).unwrap();
        let definition = input.apply(Mark).unwrap();
        let artifact = definition.executable().unwrap();
        assert_eq!(artifact.plan().configuration().workers(), 2);
        assert_eq!(LIMITS.load(Ordering::Relaxed), 1 << 2);
        assert!(runtime.selected_paths().is_empty());

        runtime.cpu_executor().set_capacity(1).unwrap();
        let result = artifact.run(&runtime, &[&input]).unwrap();
        assert_eq!(result[0].to_vec::<f32>().unwrap(), [1.0; 8]);
        assert_eq!(runtime.selected_paths()[0].workers(), 1);
        assert_eq!(LIMITS.load(Ordering::Relaxed), (1 << 1) | (1 << 2));

        runtime.cpu_executor().set_capacity(2).unwrap();
        runtime.cpu_executor().refresh_topology().unwrap();
        assert_ne!(
            artifact.plan().hardware_epoch(),
            runtime.cpu_executor().hardware().epoch()
        );

        runtime.clear_selected_paths();
        let result = artifact.run(&runtime, &[&input]).unwrap();
        assert_eq!(result[0].to_vec::<f32>().unwrap(), [2.0; 8]);
        assert_eq!(runtime.selected_paths()[0].workers(), 2);
    });
}

#[test]
#[cfg(feature = "parallel")]
fn external_provider_forces_two_schedules() {
    if isolate_quiet_process(
        "TS_BASELINE_PROVIDER_FORCE",
        "selection::external_provider_forces_two_schedules",
    ) {
        return;
    }
    let (serial_values, serial) = marked(("external-serial", 1));
    assert_eq!(serial_values, vec![1.0; 8]);
    assert_eq!(serial.name, "mark_cpu");
    assert_eq!(serial.configuration().name(), "external-serial");
    assert_eq!(serial.workers(), 1);
    assert_eq!(serial.isa(), IsaLane::Scalar);
    assert_eq!(serial.tail(), TailStrategy::ScalarCleanup);
    assert_eq!(serial.estimated_flops(), 8);

    let (team_values, team) = marked(("external-team", 2));
    assert_eq!(team_values, vec![2.0; 8]);
    assert_eq!(team.configuration().name(), "external-team");
    assert_eq!(team.workers(), 2);
    assert_eq!(team.tail(), TailStrategy::SmallerEdgeTile);
    assert_eq!(team.isa(), IsaLane::Scalar);
    assert!(team.estimated_bytes() > 0);
    assert!(!team.bandwidth_known());
    assert!(!team.peak_known());

    for path in [serial, team] {
        assert_eq!(
            path.provider(),
            Some(train_station::runtime::ProviderIdentity::of::<MarkProvider>("1.0.0"))
        );
        let parameters = path.parameters();
        assert_eq!(parameters.identity(), path.configuration());
        assert_eq!(parameters.workers(), path.workers());
        assert_eq!(parameters.isa(), path.isa());
        assert_eq!(parameters.tail(), path.tail());
        assert_eq!(parameters.packing(), PackingChoice::Direct);
        assert_eq!(parameters.partition(), PartitionMode::Static);
        assert_eq!((parameters.mr(), parameters.nr()), (0, 0));
    }
}

#[test]
#[cfg(feature = "parallel")]
fn bound_team_callbacks_are_the_configured_subset() {
    if isolate_quiet_process(
        "TS_BASELINE_PROVIDER_BOUND",
        "selection::bound_team_callbacks_are_the_configured_subset",
    ) {
        return;
    }

    for parent in [3usize, 4] {
        for workers in [1u32, 2] {
            SEEN_RANKS.store(0, Ordering::Relaxed);
            let schedule = if workers == 1 {
                ("external-serial", 1)
            } else {
                ("external-team", 2)
            };

            let runtime = Runtime::builder()
                .dispatch_trace_limit(4)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
                .dispatch_mode(DispatchMode::force_schedule(
                    ("mark_cpu", "1.0.0"),
                    schedule,
                ))
                .install(BuiltinCpuProvider)
                .expect("builtin")
                .install(MarkProvider)
                .expect("provider")
                .build()
                .expect("runtime");

            let values = runtime.enter(|| {
                runtime
                    .cpu_executor()
                    .scoped(parent, |_| {
                        let input = Tensor::from_slice(&[0.0f32; 8]).expect("input");
                        input
                            .apply(Mark)
                            .expect("mark")
                            .to_vec::<f32>()
                            .expect("values")
                    })
                    .expect("parent grant")
            });

            let path = runtime.selected_paths()[0];
            assert_eq!(path.workers(), workers);
            let marker = if workers == 1 { 1.0 } else { 2.0 };
            assert_eq!(values, vec![marker; 8]);

            if workers > 1 {
                assert_eq!(SEEN_RANKS.load(Ordering::Relaxed), (1usize << workers) - 1);
            }
        }
    }
}
