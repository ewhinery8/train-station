//! Synthetic node labels test selection, never physical NUMA residency.
use super::super::*;

#[test]
fn locality_preference_falls_back_and_tracks_the_actual_group() {
    // Needs the whole process capacity: another test's persistent shared worker would
    // shrink it under a four-CPU view, so run in a fresh process.
    #[cfg(feature = "parallel")]
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_LOCALITY",
        "runtime::executor::tests::locality::locality_preference_falls_back_and_tracks_the_actual_group",
    ) {
        return;
    }

    let mut profile = HardwareProfile::detect();
    if profile.pinning() != PinningSupport::HardAffinity
        || !profile.cpu_ids_known()
        || profile.cores().len() < 4
    {
        return;
    }

    let cpus: Vec<_> = profile
        .cores()
        .iter()
        .take(4)
        .map(|core| core.logical())
        .collect();
    profile = profile.restrict(&cpus).unwrap();
    profile.numa_nodes = Box::from([0, 1]);
    for (index, core) in profile.cores.iter_mut().enumerate() {
        core.numa = Some(u32::from(index >= 2));
    }

    let options = CpuExecutionOptions::new()
        .with_max_workers(4)
        .with_placement(super::super::super::PlacementPreference::Logical)
        .with_affinity(AffinityPolicy::Required)
        .with_allowed_cpus(&cpus);
    let executor = CpuExecutor::try_new(options.clone()).unwrap();
    executor.inner.install_profile(profile.clone());
    let client = executor.register_client(options).unwrap();
    let request = AdmissionRequest::new(client, 2, AdmissionPriority::Production)
        .with_preferred_numa(Some(1));

    executor
        .scoped_with(request, |grant| {
            let exact = grant.exact_team(client, 2).unwrap();
            assert_eq!(exact.numa_location(), crate::memory::NumaLocation::Node(1));
            exact.run(|_| {}).unwrap();
        })
        .unwrap();

    for core in profile.cores.iter_mut() {
        core.numa = Some(0);
    }
    profile.epoch += 1;
    executor.inner.install_profile(profile.clone());

    executor
        .scoped_with(request, |grant| {
            let exact = grant.exact_team(client, 2).unwrap();
            assert_eq!(exact.numa_location(), crate::memory::NumaLocation::Node(0));
            exact.run(|_| {}).unwrap();
        })
        .unwrap();

    for core in profile.cores.iter_mut() {
        core.numa = None;
    }
    profile.epoch += 1;
    executor.inner.install_profile(profile);

    executor
        .scoped_with(request, |grant| {
            assert_eq!(
                grant.exact_team(client, 2).unwrap().numa_location(),
                crate::memory::NumaLocation::Unknown
            );
        })
        .unwrap();

    let caller = executor
        .register_client(
            CpuExecutionOptions::new()
                .with_affinity(AffinityPolicy::Automatic)
                .with_threading(super::super::super::CpuThreading::CallerOnly),
        )
        .unwrap();

    executor
        .scoped_with(
            AdmissionRequest::new(caller, 4, AdmissionPriority::Production)
                .with_preferred_numa(Some(1)),
            |grant| {
                let exact = grant.exact_team(caller, 1).unwrap();
                assert!(!exact.places_on_worker());
                assert_eq!(exact.numa_location(), crate::memory::NumaLocation::Unknown);
            },
        )
        .unwrap();

    executor.unregister_client(client).unwrap();
    executor.unregister_client(caller).unwrap();
}

#[test]
fn actual_two_node_preferences_use_pinned_groups_and_legal_remote_fallback() {
    // Requires hard affinity and two OS-reported NUMA nodes with two allowed CPUs each.
    let profile = HardwareProfile::detect();
    if profile.pinning() != PinningSupport::HardAffinity {
        return;
    }

    let groups: Vec<_> = profile
        .numa_nodes()
        .iter()
        .filter_map(|node| {
            let cpus: Vec<_> = profile
                .cores()
                .iter()
                .filter(|core| core.numa() == Some(*node))
                .take(2)
                .map(|core| core.logical())
                .collect();
            (cpus.len() == 2).then_some((*node, cpus))
        })
        .take(2)
        .collect();
    if groups.len() != 2 {
        return;
    }

    // Needs the whole process capacity: another test's persistent shared worker would
    // shrink it, so run in a fresh process.
    #[cfg(feature = "parallel")]
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_TWO_NODE_LOCALITY",
        "runtime::executor::tests::locality::actual_two_node_preferences_use_pinned_groups_and_legal_remote_fallback",
    ) {
        return;
    }

    let cpus: Vec<_> = groups.iter().flat_map(|(_, cpus)| cpus).copied().collect();

    let options = CpuExecutionOptions::new()
        .with_max_workers(4)
        .with_allowed_cpus(&cpus)
        .with_placement(super::super::super::PlacementPreference::Logical)
        .with_affinity(AffinityPolicy::Required);

    let executor = CpuExecutor::try_new(options.clone()).unwrap();
    let client = executor.register_client(options).unwrap();

    for (node, _) in &groups {
        let request = AdmissionRequest::new(client, 2, AdmissionPriority::Production)
            .with_preferred_numa(Some(*node));
        executor
            .scoped_with(request, |grant| {
                let exact = grant.exact_team(client, 2).unwrap();
                assert_eq!(
                    exact.numa_location(),
                    crate::memory::NumaLocation::Node(*node)
                );
                exact.run(|_| {}).unwrap();
            })
            .unwrap();
    }

    let request = AdmissionRequest::new(client, 2, AdmissionPriority::Production)
        .with_preferred_numa(Some(u32::MAX));
    executor
        .scoped_with(request, |grant| {
            let exact = grant.exact_team(client, 2).unwrap();
            assert!(matches!(
                exact.numa_location(),
                crate::memory::NumaLocation::Node(_) | crate::memory::NumaLocation::Mixed
            ));
            exact.run(|_| {}).unwrap();
        })
        .unwrap();

    executor.unregister_client(client).unwrap();
}
