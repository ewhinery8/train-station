use super::*;

#[test]
#[cfg(feature = "parallel")]
fn external_serial_body_uses_the_required_cpu() {
    if isolate_quiet_process(
        "TS_BASELINE_PROVIDER_SERIAL",
        "teams::external_serial_body_uses_the_required_cpu",
    ) {
        return;
    }

    let profile = train_station::runtime::HardwareProfile::detect();
    if !profile.cpu_ids_known() || !profile.allowed_cpus().contains(&0) {
        return;
    }

    SERIAL_AFFINITY.store(0, Ordering::Relaxed);
    RUN_THREAD.store(0, Ordering::Relaxed);
    let owner = thread_key();
    let runtime = Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(2)
                .with_allowed_cpus(&[0])
                .with_affinity(AffinityPolicy::Required),
        )
        .dispatch_mode(DispatchMode::force_schedule(
            ("mark_cpu", "1.0.0"),
            ("external-serial", 1),
        ))
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .install(MarkProvider)
        .expect("provider")
        .build()
        .expect("runtime");

    runtime.enter(|| {
        let input = Tensor::from_slice(&[0.0f32; 4]).expect("input");
        let values = input
            .apply(Mark)
            .expect("mark")
            .to_vec::<f32>()
            .expect("values");
        assert_eq!(values, vec![1.0; 4]);
    });

    assert_eq!(SERIAL_AFFINITY.load(Ordering::Acquire), 1);
    let run_thread = RUN_THREAD.load(Ordering::Acquire);
    assert_ne!(run_thread, 0);
    assert_ne!(
        run_thread, owner,
        "pinned serial Kernel::run must leave the owner thread"
    );
}

#[test]
#[cfg(feature = "parallel")]
fn external_team_runs_on_owner_and_ranks_on_workers() {
    if isolate_quiet_process(
        "TS_BASELINE_PROVIDER_TEAM",
        "teams::external_team_runs_on_owner_and_ranks_on_workers",
    ) {
        return;
    }

    RUN_THREAD.store(0, Ordering::Relaxed);
    RANK_THREAD.store(0, Ordering::Relaxed);
    RANK_ZERO_THREAD.store(0, Ordering::Relaxed);
    let owner = thread_key();

    let (values, path) = marked(("external-team", 2));
    assert_eq!(values, vec![2.0; 8]);
    assert_eq!(path.workers(), 2);
    let run_thread = RUN_THREAD.load(Ordering::Acquire);
    let rank_thread = RANK_THREAD.load(Ordering::Acquire);
    assert_eq!(run_thread, owner, "team Kernel::run stays on the owner");
    assert_eq!(
        RANK_ZERO_THREAD.load(Ordering::Acquire),
        owner,
        "unrestricted rank zero runs on the caller"
    );
    assert_ne!(rank_thread, 0);
    assert_ne!(rank_thread, owner, "rank one numeric work runs on a worker");
}

#[test]
fn external_push_keeps_overflow_observable() {
    let mut set = ConfigurationSet::EMPTY;
    let work = WorkFacts::analytical((1, 4, 4, 4), (4, 1, 1), false);
    let names = ["n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8"];

    for (index, name) in names.iter().enumerate() {
        let configuration = KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(name, "1.0.0"),
            resources: ResourceRequirements::new(1),
            isa: IsaLane::Scalar,
            tail: TailStrategy::ScalarCleanup,
            packing: PackingChoice::Direct,
            traversal: Traversal::StridedDirect,
            replay: true,
            tiles: (0, 1, 0),
            mr: 0,
            nr: 0,
            partition: PartitionMode::Static,
            work,
        })
        .expect("configuration");
        let admission = set.push(configuration);
        if index < 8 {
            assert_eq!(admission, CandidateAdmission::Admitted);
        } else {
            assert_eq!(admission, CandidateAdmission::Full);
        }
    }

    assert!(
        set.as_slice()
            .iter()
            .all(|item| item.identity().name() != "n8")
    );
    assert!(set.prune("n0").is_some());

    let ninth = KernelConfiguration::try_new(ConfigurationParts {
        identity: ConfigurationIdentity::new("n8", "1.0.0"),
        resources: ResourceRequirements::new(1),
        isa: IsaLane::Scalar,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::Direct,
        traversal: Traversal::StridedDirect,
        replay: true,
        tiles: (0, 1, 0),
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        work,
    })
    .expect("ninth");
    assert_eq!(set.push(ninth), CandidateAdmission::Admitted);
}
