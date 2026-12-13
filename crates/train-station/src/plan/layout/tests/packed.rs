//! Resident preparation, memory pressure and transactional publication.
use crate::ops::Matmul;
use crate::plan::{
    compile::tests::{spec, traced_runtime},
    layout::tests::pair,
};
use crate::runtime::{CpuExecutionOptions, CpuFeatures, CpuThreading};
use crate::{BuiltinCpuProvider, Runtime, Tensor};

#[test]
fn direct_layout_preserves_pack_budget() {
    use crate::kernel::{IsaLane, MatmulSpec, PackingChoice, Proposal, matmul_candidates};
    use crate::operation::TensorSpec;
    use crate::tensor::Layout;

    let runtime = traced_runtime(CpuFeatures::none(), 1, true);
    let make_spec = |shape: &[usize], strides: &[isize]| {
        TensorSpec::new(
            crate::F32_DTYPE.identity(),
            Layout::with_offset_strides(shape, 0, strides, 4).unwrap(),
            crate::runtime::CPU_DEVICE,
        )
    };

    // Only metadata is planned: neither large backing nor AVX2 execution is needed.
    let configurations = matmul_candidates(MatmulSpec {
        isa: IsaLane::Avx2,
        jobs: 65,
        worker_limit: 1,
        batch: 1,
        rows: 65,
        columns: 2048,
        k: 4097,
        dtype_bytes: 4,
        blocked: true,
        l1_bytes: None,
        l2_bytes: None,
        l3_bytes: None,
        hybrid_or_unknown: true,
        proposal: Proposal::SEED,
        feed: crate::kernel::TileFeed::PerTile,
    });

    let configuration = *configurations
        .as_slice()
        .iter()
        .find(|configuration| configuration.packing() == PackingChoice::SharedPanel)
        .unwrap();

    let limit = 64 * 1024 * 1024;
    let pack_bytes = 4097 * 8192;
    assert!(pack_bytes < limit && 2 * pack_bytes > limit);

    for (direct_slot, direct_columns) in [
        (Some(0), 2048),
        (Some(1), 2048),
        (Some(0), 4096),
        (Some(1), 4096),
        (None, 2048),
    ] {
        let direct = make_spec(&[4097, direct_columns], &[(direct_columns * 4) as isize, 4]);
        let packable = make_spec(&[4097, 2048], &[4, 4097 * 4]);

        let inputs = vec![
            make_spec(&[65, 4097], &[4097 * 4, 4]),
            if direct_slot == Some(0) {
                direct.clone()
            } else {
                packable.clone()
            },
            if direct_slot == Some(1) {
                direct
            } else {
                packable
            },
        ];

        let representations = repeated_weight_representations(&runtime, inputs, configuration);
        let charged: usize = representations
            .iter()
            .flatten()
            .map(|value| value.bytes)
            .sum();

        assert_eq!(charged, pack_bytes);
        assert_eq!(limit - charged, 32 * 1024 * 1024 - 8192);

        if let Some(direct_slot) = direct_slot {
            let direct = representations[1 + direct_slot].as_ref().unwrap();
            let packed = representations[2 - direct_slot].as_ref().unwrap();
            assert_eq!(
                (direct.preparation, direct.bytes),
                (super::super::Preparation::Direct, 0)
            );
            assert_eq!(
                (packed.preparation, packed.bytes),
                (super::super::Preparation::Pack, pack_bytes)
            );
        } else {
            assert_eq!(
                representations[1].as_ref().unwrap().preparation,
                super::super::Preparation::Pack
            );
            assert!(representations[2].is_none());
        }
    }
}

fn repeated_weight_representations(
    runtime: &Runtime,
    inputs: Vec<crate::operation::TensorSpec>,
    configuration: crate::kernel::KernelConfiguration,
) -> Vec<Option<super::super::Representation>> {
    let mut builder = crate::plan::Fusion::builder(runtime);
    let slots: Vec<_> = inputs
        .iter()
        .map(|spec| builder.input(spec.clone()).unwrap())
        .collect();

    let mut outputs = Vec::new();
    for &right in &slots[1..] {
        for _ in 0..2 {
            outputs.push(
                builder
                    .operation(Matmul::new(false, false), &[slots[0], right])
                    .unwrap()[0],
            );
        }
    }

    let fusion = builder.finish(&outputs).unwrap();
    let binding = crate::plan::region::bind_nodes(&fusion, inputs).unwrap();
    let region = binding.region(&fusion);
    let mut originals = super::super::select_originals(runtime, region)
        .unwrap()
        .unwrap();
    for plan in &mut originals {
        plan.configuration = configuration;
    }

    let context = super::super::represent::SlotContext {
        region,
        originals: &originals,
    };
    let mut last = super::super::last_readers(region, region.specs().len());
    super::super::represent::represent_slots(&context, &mut last).unwrap()
}

#[test]
fn resident_preparation_reuses_only_the_same_live_snapshot() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let runtime = traced_runtime(CpuFeatures::detect(), 2, true);
    runtime.enter(|| {
        let left = Tensor::from_iter(
            (0..65 * 65).map(|i| (i % 11) as f32 * 0.125 - 0.5),
            &[65, 65],
        )
        .unwrap();
        let base = Tensor::from_iter(
            (0..65 * 65).map(|i| (i % 13) as f32 * 0.25 - 0.75),
            &[65, 65],
        )
        .unwrap();
        let mut right = base.transpose(0, 1).unwrap();

        let fusion = pair(&runtime, (&left, &right), false);
        let binding =
            crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
        let executable = super::super::compile_physical(&runtime, binding.region(&fusion))
            .unwrap()
            .unwrap()
            .into_executable(&runtime)
            .unwrap();

        assert!(
            executable.plan().physical.as_ref().unwrap().representations[1]
                .as_ref()
                .is_some_and(|value| value.preparation == super::super::Preparation::Pack)
        );

        for iteration in 0..3 {
            let expected = fusion
                .apply_unfused(&runtime, &[&left, &right])
                .unwrap()
                .remove(0)
                .to_vec::<f32>()
                .unwrap();

            let before = runtime.packed_cache_stats();
            runtime.clear_selected_paths();

            let actual = executable
                .run(&runtime, &[&left, &right])
                .unwrap()
                .remove(0)
                .to_vec::<f32>()
                .unwrap();

            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );

            let after = runtime.packed_cache_stats();
            if iteration == 0 {
                assert_eq!(after.misses, before.misses + 1);
                assert_eq!(after.entries, 1);
                assert!(after.packed_bytes > before.packed_bytes);
            } else {
                assert_eq!(after.hits, before.hits + 1);
                assert_eq!(after.packed_bytes, before.packed_bytes);
                assert!(
                    runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.name == "physical_resident")
                );
                assert!(
                    !runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.name == "physical_pack")
                );
            }
        }

        assert_eq!(runtime.packed_cache_stats().borrowed_bytes, 0);

        let old = std::rc::Rc::downgrade(right.value());
        let _guard = crate::no_grad();
        right = right.contiguous().unwrap();
        right
            .host_write::<f32, _>(|values| values.fill(0.5))
            .unwrap();
        right = right.transpose(0, 1).unwrap();

        let expected = fusion
            .apply_unfused(&runtime, &[&left, &right])
            .unwrap()
            .remove(0)
            .to_vec::<f32>()
            .unwrap();

        let actual = fusion
            .apply(&runtime, &[&left, &right])
            .unwrap()
            .remove(0)
            .to_vec::<f32>()
            .unwrap();

        assert_eq!(actual, expected);
        assert!(old.upgrade().is_none());

        runtime.clear_packed_cache();
        assert_eq!(runtime.packed_cache_stats().cache_bytes, 0);
    });
}

/// Fault provider that is invisible to selection until armed, so planning keeps
/// the real packed schedule before one numeric entry is replaced.
struct FailedMatmul(std::sync::Arc<std::sync::atomic::AtomicBool>);
// SAFETY: test-only fault provider returns an error after one bounded output
// write; no output is published, and all input/output borrows remain scoped.
unsafe impl crate::kernel::Kernel for FailedMatmul {
    type Attributes = <Matmul as crate::operation::Operation>::Attributes;
    fn supports(
        &self,
        _attributes: &Self::Attributes,
        signature: crate::kernel::KernelSignature<'_>,
    ) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
            && signature.outputs.len() == 1
            && signature.outputs[0].dtype == crate::F32_DTYPE.identity()
            && signature.outputs[0].device == crate::runtime::CPU_DEVICE
            && signature.outputs[0].layout.numel() != 0
    }

    fn run(
        &self,
        _attributes: &Self::Attributes,
        mut call: crate::kernel::KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, crate::TensorError> {
        // SAFETY: this fault is bound only to the checked nonempty F32 output below.
        unsafe {
            call.outputs()[0].as_mut_ptr().cast::<f32>().write(123.0);
        }
        Err(crate::TensorError::new(
            crate::ErrorKind::Execution,
            "failure after partial output",
        ))
    }
}

#[test]
fn late_failure_discards_unpublished_preparation_and_all_outputs() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    for limits in [(0, 0), (8, 4096), (8, 20800), (8, 32 << 20)] {
        // Same schedule-affecting options as the shared fixture runtime, so the real
        // packed schedule is selected before one numeric entry is replaced.
        let armed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));

        let mut builder = Runtime::builder()
            .packed_cache_limits(limits.0, limits.1)
            .cpu_features(CpuFeatures::detect())
            .cpu_execution(
                CpuExecutionOptions::new()
                    .with_max_workers(2)
                    .with_threading(CpuThreading::CallerOnly),
            )
            .dispatch_trace_limit(128)
            .install(BuiltinCpuProvider)
            .unwrap();

        let identity = crate::operation::OperationIdentity {
            name: "matmul",
            version: "1.0.0",
        };

        builder
            .register_kernel(
                crate::kernel::KernelSpec {
                    operation: identity,
                    identity: crate::kernel::KernelIdentity {
                        name: "failed_matmul",
                        version: "1",
                    },
                    priority: i32::MIN,
                    provider: crate::runtime::ProviderIdentity::of::<FailedMatmul>("1"),
                },
                FailedMatmul(std::sync::Arc::clone(&armed)),
            )
            .unwrap();

        let runtime = builder.build().unwrap();

        runtime.enter(|| {
            let left = Tensor::ones(&[65, 65]).unwrap();
            let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();
            left.eval().unwrap();
            right.eval().unwrap();

            let fusion = pair(&runtime, (&left, &right), false);
            let binding =
                crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
            let mut plan = super::super::compile_physical(&runtime, binding.region(&fusion))
                .unwrap()
                .unwrap();

            assert!(
                plan.physical.as_ref().unwrap().representations[1]
                    .as_ref()
                    .is_some_and(|value| value.preparation == super::super::Preparation::Pack)
            );

            // Deliberately replace only the second numeric entry to exercise late
            // failure through the production physical publication/rollback path.
            let index = runtime
                .catalog()
                .kernels()
                .iter()
                .position(|kernel| kernel.identity().name == "failed_matmul")
                .unwrap();
            plan.physical.as_mut().unwrap().nodes[1].kernel_index = index;
            armed.store(true, std::sync::atomic::Ordering::Relaxed);

            let executable = plan.into_executable(&runtime).unwrap();
            let before = runtime.memory_stats().requested_live_bytes();

            let outputs = executable.run(&runtime, &[&left, &right]).unwrap();
            let error = outputs[0].eval().expect_err("injected failure");
            assert_eq!(error.message(), "failure after partial output");

            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "physical_pack"),
                "{:?}",
                runtime
                    .selected_paths()
                    .iter()
                    .map(|path| path.name)
                    .collect::<Vec<_>>()
            );
            assert_eq!(runtime.packed_cache_stats().entries, 0);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), before);
            assert_eq!(right.to_vec::<f32>().unwrap(), vec![1.0; 65 * 65]);
        });
    }
}

#[test]
fn prelaunch_retry_releases_obsolete_ownership_once_and_preserves_active_readers() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    use crate::memory::{AllocationRequest, packed::PackedKey};

    for active in [false, true] {
        let runtime = traced_runtime(CpuFeatures::detect(), 2, true);

        runtime.enter(|| {
            let left = Tensor::ones(&[65, 65]).unwrap();
            let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();
            left.eval().unwrap();
            right.eval().unwrap();
            let fusion = pair(&runtime, (&left, &right), false);

            let original = spec(&left);
            let key = PackedKey {
                source: original.clone(),
                packed: original,
                format: b"obsolete-test/v1",
                numerics: runtime.numerics(),
                target: runtime.cpu_features(),
                epoch: runtime.cpu_hardware().epoch(),
                placement: crate::memory::AllocationPlacement::default(),
            };

            let mut allocation = runtime
                .pool()
                .checkout(&AllocationRequest {
                    kind: crate::runtime::MemoryKind::Host,
                    bytes: 1024 * 1024,
                    alignment: 64,
                    device: *runtime.cpu_device().unwrap(),
                })
                .unwrap();

            // SAFETY: uniquely held complete pack, initialized before publication.
            unsafe {
                allocation.as_mut_ptr().write_bytes(0x6b, 1024 * 1024);
            }

            runtime
                .packed_cache()
                .borrow_mut()
                .insert(left.value(), (key.clone(), allocation.into_lease()));

            let reader = active.then(|| {
                runtime
                    .packed_cache()
                    .borrow_mut()
                    .get(left.value(), &key)
                    .unwrap()
            });

            let live = runtime.memory_stats().backing_charge();
            runtime.pool().set_limits(live + 1, 0);
            runtime.clear_selected_paths();

            let result = fusion.apply(&runtime, &[&left, &right]);

            assert_eq!(runtime.packed_cache_stats().pressure_retries, 1);

            if active {
                assert_eq!(
                    result.expect_err("genuine live capacity failure").kind(),
                    crate::ErrorKind::Allocation
                );
                let reader = reader.as_ref().unwrap();
                // SAFETY: independent initialized lease outlives owner-local eviction.
                assert_eq!(unsafe { *reader.span().0.add(1024 * 1024 - 1) }, 0x6b);
                assert!(
                    !runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.name.starts_with("matmul"))
                );
            } else {
                assert_eq!(
                    result.unwrap()[0].to_vec::<f32>().unwrap(),
                    vec![130.0; 65 * 65]
                );
                assert_eq!(
                    runtime
                        .selected_paths()
                        .iter()
                        .filter(|path| path.name.starts_with("matmul"))
                        .count(),
                    2
                );
                assert_eq!(runtime.packed_cache_stats().entries, 1);
            }
        });
    }
}

#[test]
fn duplicate_value_slots_share_one_pack_past_the_first_slots_last_reader() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    use crate::ops::Add;

    for retained in [false, true] {
        let runtime = Runtime::builder()
            .packed_cache_limits(usize::from(retained), 32 * 1024 * 1024)
            .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
            .dispatch_trace_limit(64)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let left = Tensor::ones(&[65, 65]).unwrap();
            let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();
            left.eval().unwrap();
            right.eval().unwrap();

            let mut builder = crate::plan::Fusion::builder(&runtime);
            let x = builder.input(spec(&left)).unwrap();
            let y = builder.input(spec(&right)).unwrap();
            let z = builder.input(spec(&right)).unwrap();
            let first = builder
                .operation(Matmul::new(false, false), &[x, y])
                .unwrap()[0];
            let second = builder
                .operation(Matmul::new(false, false), &[x, y])
                .unwrap()[0];
            let third = builder
                .operation(Matmul::new(false, false), &[x, z])
                .unwrap()[0];
            let fourth = builder
                .operation(Matmul::new(false, false), &[x, z])
                .unwrap()[0];
            let first_pair = builder.operation(Add, &[first, second]).unwrap()[0];
            let second_pair = builder.operation(Add, &[third, fourth]).unwrap()[0];
            let output = builder.operation(Add, &[first_pair, second_pair]).unwrap()[0];

            let fusion = builder.finish(&[output]).unwrap();

            for iteration in 0..2 {
                runtime.clear_selected_paths();
                assert_eq!(
                    fusion.apply(&runtime, &[&left, &right, &right]).unwrap()[0]
                        .to_vec::<f32>()
                        .unwrap(),
                    vec![260.0; 65 * 65]
                );

                let packs = runtime
                    .selected_paths()
                    .iter()
                    .filter(|path| path.name == "physical_pack")
                    .count();

                assert_eq!(packs, usize::from(iteration == 0 || !retained));
                assert_eq!(runtime.packed_cache_stats().entries, usize::from(retained));
                assert_eq!(
                    runtime.packed_cache_stats().packed_bytes,
                    (65 * 320 * if iteration == 0 || retained { 1 } else { 2 }) as u64
                );
            }
        });
    }
}
