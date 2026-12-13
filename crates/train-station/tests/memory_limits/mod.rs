//! Default backing and transactional backward under an explicit pool budget.

use train_station::memory::{MemoryPolicy, RetentionMode};
use train_station::{BackwardOptions, ErrorKind, Runtime, Tensor};

use crate::{ELEMENTS, MIB, build, burst};

#[cfg(target_arch = "x86_64")]
#[test]
fn refused_gemm_panels_use_live_strides_without_retaining_partial_scratch() {
    if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
        return;
    }
    bounded_packed_matmul::<f32>(("matmul_cpu_avx2", "1.0.0"), "serial-mnk-avx2-6x16-packed");
    bounded_packed_matmul::<f64>(
        ("matmul_f64_cpu_avx2", "1.0.0"),
        "serial-mnk-avx2-6x8-packed",
    );
}

#[cfg(target_arch = "x86_64")]
fn bounded_packed_matmul<T: train_station::Element + From<f32> + PartialEq + std::fmt::Debug>(
    kernel: (&'static str, &'static str),
    serial: &'static str,
) {
    use train_station::kernel::DispatchMode;
    use train_station::runtime::CpuExecutionOptions;
    use train_station::{BuiltinCpuProvider, no_grad};

    let _guard = no_grad();
    for workers in [1, 2]
        .into_iter()
        .filter(|&workers| workers == 1 || cfg!(feature = "parallel"))
    {
        // Serial caps refuse A, then B; team schedules can use smaller A panels.
        for bytes_per_element in [192 << 8, 768 << 8] {
            let cap = bytes_per_element * size_of::<T>();
            let schedule = if workers == 1 {
                serial
            } else {
                "team2-mnk-packed-dynamic"
            };

            let runtime = Runtime::builder()
                .memory_policy(MemoryPolicy::bounded(cap, 0).unwrap())
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .dispatch_mode(DispatchMode::force_schedule(kernel, (schedule, workers)))
                .dispatch_trace_limit(4)
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            assert_eq!(
                runtime
                    .cpu_executor()
                    .client_worker_limit(runtime.cpu_client()),
                workers as usize
            );

            runtime.enter(|| {
                let left =
                    Tensor::from_iter((0..65 * 128).map(|_| T::from(1.0)), &[65, 128]).unwrap();
                let right =
                    Tensor::from_iter((0..128 * 128).map(|_| T::from(2.0)), &[128, 128]).unwrap();
                let resident = runtime.memory_stats();

                for _ in 0..2 {
                    let output = left.matmul(&right).unwrap();
                    assert_eq!(
                        output.to_vec::<T>().unwrap(),
                        vec![T::from(256.0); 65 * 128]
                    );
                    drop(output);
                    assert_eq!(runtime.memory_stats(), resident);
                }

                assert_eq!(left.to_vec::<T>().unwrap(), vec![T::from(1.0); 65 * 128]);
                assert_eq!(right.to_vec::<T>().unwrap(), vec![T::from(2.0); 128 * 128]);
            });

            assert!(runtime.memory_diagnostics().peak_charged <= cap);
            assert_eq!(runtime.memory_stats().backing_charge(), 0);
            assert!(runtime.selected_paths().iter().all(|path| {
                path.name == kernel.0
                    && path.version == kernel.1
                    && path.configuration().name() == schedule
                    && path.workers() == workers
            }));
            assert_eq!(runtime.selected_paths().len(), 2);
        }
    }
}

#[test]
fn default_recipe_allocates_past_256_mib_and_keeps_a_finite_ready_cache() {
    let policy = MemoryPolicy::unbounded();
    assert_eq!(MemoryPolicy::DEFAULT, policy);
    assert_eq!(policy.backing_limit(), usize::MAX);
    assert_eq!(policy.cache_limit(), 64 * MIB);
    assert_eq!(policy.retention(), RetentionMode::Adaptive);
    let runtime = build(Runtime::builder());
    assert_eq!(runtime.memory_policy(), policy);

    let live = burst(&runtime, 5, 64);
    let stats = runtime.memory_stats();
    assert_eq!(stats.requested_live_bytes(), 320 * MIB);
    assert_eq!(stats.backing_charge(), 320 * MIB);
    assert_eq!(stats.cached_charge(), 0);
    for tensor in &live {
        assert!(
            tensor
                .host_read::<f32>()
                .unwrap()
                .as_ref()
                .iter()
                .all(|value| *value == 1.0)
        );
    }

    drop(live);
    let stats = runtime.memory_stats();
    assert_eq!(stats.requested_live_bytes(), 0);
    assert!(stats.cached_charge() <= policy.cache_limit());
    assert_eq!(stats.backing_charge(), stats.cached_charge());
    assert_eq!(runtime.trim_memory(), stats.backing_charge());
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
}

#[test]
fn effective_policy_follows_builder_forks_shared_owners_and_live_replacements() {
    let bounded = MemoryPolicy::bounded(8 * MIB, 2 * MIB)
        .unwrap()
        .with_retention(RetentionMode::Fixed);
    let runtime = build(Runtime::builder().memory_policy(bounded));
    let fork = runtime.fork();
    let shared = Runtime::from_shared(
        std::sync::Arc::clone(runtime.catalog()),
        std::sync::Arc::clone(runtime.pool()),
        train_station::runtime::CpuExecutionOptions::new().with_max_workers(1),
    )
    .unwrap();
    assert_eq!(runtime.memory_policy(), bounded);
    assert_eq!(fork.memory_policy(), bounded);
    assert_eq!(shared.memory_policy(), bounded);

    assert_eq!(fork.set_memory_policy(MemoryPolicy::unbounded()), 0);
    assert_eq!(runtime.memory_policy(), MemoryPolicy::DEFAULT);
    assert_eq!(shared.memory_policy(), MemoryPolicy::DEFAULT);
    assert_eq!(shared.set_memory_policy(bounded), 0);
    assert_eq!(runtime.memory_policy(), bounded);
    assert_eq!(fork.memory_policy(), bounded);
}

#[test]
fn backward_allocation_refusal_publishes_no_gradient_and_recovers_after_a_limit_raise() {
    // Keep both MiB-sized forward tensors live. The two scalar blocks fit too,
    // but the square VJP's MiB-sized result does not.
    let cap = 2 * MIB + 128;
    let runtime = build(
        Runtime::builder()
            .memory_policy(MemoryPolicy::bounded(cap, 0).unwrap())
            .fusion(false),
    );
    runtime.enter(|| {
        let input = Tensor::full(&[ELEMENTS], 2.0)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let squared = input.square().unwrap();
        let loss = squared.sum().unwrap();
        loss.eval().unwrap();

        let before = runtime.memory_stats();
        assert!(runtime.memory_diagnostics().peak_charged < cap);

        // Retain history explicitly so a failure during a VJP can be retried.
        let error = loss
            .backward_with(BackwardOptions::new().with_retain(true))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Allocation);
        assert!(input.grad().is_none());
        assert_eq!(runtime.memory_stats(), before);
        assert!(runtime.memory_diagnostics().peak_charged <= cap);

        assert_eq!(
            runtime.set_memory_policy(MemoryPolicy::bounded(4 * MIB, 0).unwrap()),
            0
        );
        loss.backward().unwrap();
        assert!(
            input
                .grad()
                .unwrap()
                .host_read::<f32>()
                .unwrap()
                .as_ref()
                .iter()
                .all(|value| *value == 4.0)
        );

        drop((loss, squared, input));
        let stats = runtime.memory_stats();
        assert_eq!(stats.backing_charge(), 0);
        assert_eq!(stats.installed_backing(), 0);
        assert_eq!(stats.requested_live_bytes(), 0);
        assert_eq!(stats.cached_charge(), 0);
    });
}
