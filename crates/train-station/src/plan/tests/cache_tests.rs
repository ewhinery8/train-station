//! Resident identity, budget, guard and live-ownership acceptance contracts.
use std::rc::Rc;
use std::sync::Arc;

use super::super::identity::Identity;
use crate::plan::Executable;
use crate::runtime::{CpuExecutionOptions, CpuThreading};
use crate::tests::Arm;
use crate::{BuiltinCpuProvider, Runtime, Tensor};

fn runtime(limits: (usize, usize)) -> Runtime {
    Runtime::builder()
        .plan_cache_limit(limits.0, limits.1)
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(2)
                .with_threading(CpuThreading::CallerOnly),
        )
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn capture(input: &Tensor) -> Arc<Executable> {
    input.square().unwrap().executable().unwrap()
}

#[test]
fn tiny_add_mul_sum_replay_binds_fresh_values_without_retaining_inputs() {
    let owner = runtime((256, 8 * 1024 * 1024));
    owner.enter(|| {
        for count in [1, 8] {
            let input = Tensor::ones(&[count]).unwrap();
            let add = input.add(&input).unwrap().executable().unwrap();
            let mul = input.mul(&input).unwrap().executable().unwrap();
            let sum = input.sum().unwrap().executable().unwrap();
            let weak = Rc::downgrade(input.value());
            drop(input);
            assert!(weak.upgrade().is_none());

            for value in [2.0f32, -0.5, 3.0] {
                let fresh = Tensor::from_iter(std::iter::repeat_n(value, count), &[count]).unwrap();
                assert_eq!(
                    add.run(&owner, &[&fresh, &fresh]).unwrap()[0]
                        .to_vec::<f32>()
                        .unwrap(),
                    vec![2.0 * value; count]
                );
                assert_eq!(
                    mul.run(&owner, &[&fresh, &fresh]).unwrap()[0]
                        .to_vec::<f32>()
                        .unwrap(),
                    vec![value * value; count]
                );
                assert_eq!(
                    sum.run(&owner, &[&fresh]).unwrap()[0]
                        .to_vec::<f32>()
                        .unwrap(),
                    [value * count as f32]
                );
            }
        }
    });

    assert_eq!(owner.memory_stats().requested_live_bytes(), 0);
}

#[test]
fn resident_equivalent_graphs_reuse_before_generation_without_retaining_operands() {
    let owner = runtime((256, 8 * 1024 * 1024));
    owner.enter(|| {
        let input = Tensor::ones(&[17]).unwrap();
        let weak = Rc::downgrade(input.value());
        let first = capture(&input);
        let stats = owner.plan_cache_stats();

        drop(input);
        assert!(weak.upgrade().is_none());

        let fresh = Tensor::from_slice(&[3.0f32; 17]).unwrap();
        let second = capture(&fresh);
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(owner.plan_cache_stats().generations, stats.generations);
        assert_eq!(owner.plan_cache_stats().hits, stats.hits + 1);

        assert_eq!(
            second.run(&owner, &[&fresh]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap(),
            [9.0; 17]
        );
        assert_eq!(owner.fork().plan_cache_stats().entries, 0);
    });
}

#[test]
fn unequal_shapes_strides_dtypes_and_exact_attribute_bits_miss() {
    let owner = runtime((256, 8 * 1024 * 1024));
    owner.enter(|| {
        let input = Tensor::ones(&[2, 3]).unwrap();
        let first = capture(&input);
        let same_bytes = input.reshape(&[3, 2]).unwrap();
        assert!(!Arc::ptr_eq(&first, &capture(&same_bytes)));
        let strided = same_bytes.transpose(0, 1).unwrap();
        assert_eq!(strided.shape(), input.shape());
        assert!(!Arc::ptr_eq(&first, &capture(&strided)));

        let double = Tensor::from_slice(&[1.0f64; 6])
            .unwrap()
            .reshape(&[2, 3])
            .unwrap();
        assert!(!Arc::ptr_eq(&first, &capture(&double)));

        let lower = input.pow_scalar(1.0).unwrap().executable().unwrap();
        let upper = input
            .pow_scalar(f32::from_bits(1.0f32.to_bits() + 1))
            .unwrap()
            .executable()
            .unwrap();
        assert!(!Arc::ptr_eq(&lower, &upper));
        assert!(lower.run(&owner, &[&strided]).is_err());
    });
}

#[test]
fn byte_and_entry_saturation_preserve_live_deferred_invocation() {
    for limits in [
        (1, 8 * 1024 * 1024),
        (256, 4096),
        (0, 4096),
        (256, 0),
        (256, 1),
    ] {
        let owner = runtime(limits);
        owner.enter(|| {
            let input = Tensor::from_slice(&[2.0f32, 3.0]).unwrap();
            let artifact = capture(&input);
            let pending = artifact.run(&owner, &[&input]).unwrap();

            for n in 3..100 {
                let fresh = Tensor::ones(&[n]).unwrap();
                let _ = capture(&fresh);
                let stats = owner.plan_cache_stats();
                assert!(stats.entries <= limits.0);
                assert!(stats.retained_bytes <= limits.1);
            }

            assert_eq!(pending[0].to_vec::<f32>().unwrap(), [4.0, 9.0]);
            assert_eq!(
                artifact.run(&owner, &[&input]).unwrap()[0]
                    .to_vec::<f32>()
                    .unwrap(),
                [4.0, 9.0]
            );

            if limits.0 == 0 || limits.1 <= 1 {
                assert_eq!(owner.plan_cache_stats().retained_bytes, 0);
            } else {
                assert!(owner.plan_cache_stats().evictions > 0);
            }
        });
    }
}

#[test]
fn repeated_chains_hit_with_exact_edges_and_observer_boundaries() {
    let owner = runtime((256, 8 * 1024 * 1024));
    owner.enter(|| {
        let input = Tensor::ones(&[65537]).unwrap();
        let other = Tensor::ones(&[65537]).unwrap();
        let chain = || input.add(&other).unwrap().square().unwrap().neg().unwrap();
        let first = chain().executable().unwrap();
        assert_eq!(first.plan().operation_count(), 3);
        assert!(!first.plan().scratch.is_empty());
        let placements = first.plan().scratch[0].placements.as_ptr();
        let retained = owner.plan_cache_stats().retained_bytes;

        assert!(
            retained
                >= std::mem::size_of_val(first.plan().scratch.as_ref())
                    + first
                        .plan()
                        .scratch
                        .iter()
                        .map(|plan| {
                            std::mem::size_of_val(plan.placements.as_ref())
                                + std::mem::size_of_val(plan.slots.as_ref())
                        })
                        .sum::<usize>()
        );

        let generation = owner.plan_cache_stats().generations;
        let second = chain().executable().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(second.plan().scratch[0].placements.as_ptr(), placements);
        assert_eq!(owner.plan_cache_stats().retained_bytes, retained);
        assert_eq!(owner.plan_cache_stats().generations, generation);

        let repeated_source = input.add(&input).unwrap().square().unwrap().neg().unwrap();
        let repeated = repeated_source.executable().unwrap();
        assert_eq!(repeated.plan().operation_count(), 3);
        assert!(!Arc::ptr_eq(&first, &repeated));

        let saved = input.add(&other).unwrap();
        let observable = saved.clone();
        let boundary_source = saved.square().unwrap().neg().unwrap();
        let boundary = boundary_source.executable().unwrap();
        assert_eq!(boundary.plan().operation_count(), 2);
        assert!(!Arc::ptr_eq(&first, &boundary));

        assert_eq!(observable.to_vec::<f32>().unwrap(), vec![2.0; 65537]);
        assert_eq!(
            first.run(&owner, &[&input, &other]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap(),
            vec![-4.0; 65537]
        );
    });
}

#[test]
fn collisions_and_failed_applicability_guards_never_hit() {
    let owner = runtime((8, 65536));
    owner.enter(|| {
        let input = Tensor::ones(&[17]).unwrap();
        let original = capture(&input);

        // Corrupt only the candidate fingerprint. Exact bytes must still reject.
        let encode = |identity: &mut Identity<'_>| {
            identity.word(9182);
            identity.field(&1.0000000000000002f64.to_bits().to_le_bytes());
        };
        super::super::cache::force_collision(&owner, &encode);
        assert!(owner.cached_plan(&encode).is_none());

        // A stale artifact still runs through ordinary invocation-time rebinding.
        let output = input.square().unwrap();
        let mut stale = Arc::try_unwrap(
            owner
                .capture_executable(output.value().execution().unwrap(), false)
                .unwrap(),
        )
        .unwrap();
        stale.plan.hardware_epoch = original.plan().hardware_epoch().wrapping_add(1);
        let stale = Arc::new(stale);

        let encode = |identity: &mut Identity<'_>| identity.word(42);
        owner.cache_plan(&encode, &stale);
        assert!(owner.cached_plan(&encode).is_none());
        assert!(owner.plan_cache_stats().guard_misses > 0);

        assert_eq!(
            stale.run(&owner, &[&input]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap(),
            vec![1.0; 17]
        );
    });
}

#[test]
fn exact_f64_numerics_and_save_fields_survive_forced_collisions() {
    let owner = runtime((8, 65536));
    owner.enter(|| {
        let artifact = capture(&Tensor::ones(&[17]).unwrap());
        let encode = |bits, numerics, save| {
            move |identity: &mut Identity<'_>| {
                identity.field(&u64::to_le_bytes(bits));
                identity.word(numerics);
                identity.word(save);
            }
        };

        let base = encode(1.0f64.to_bits(), 0, 0);
        owner.cache_plan(&base, &artifact);

        let allocations = Arm::new();
        for _ in 0..16 {
            let cached = owner.cached_plan(&base).unwrap();
            assert!(Arc::ptr_eq(&cached, &artifact));
        }

        assert_eq!(allocations.hits(), 0);
        drop(allocations);

        for changed in [
            encode(1.0f64.to_bits() + 1, 0, 0),
            encode(1.0f64.to_bits(), 1, 0),
            encode(1.0f64.to_bits(), 0, 1),
        ] {
            super::super::cache::force_collision(&owner, &changed);
            assert!(owner.cached_plan(&changed).is_none());
        }
    });
}

#[test]
fn unavailable_schedule_failure_does_not_retain_partial_artifacts() {
    let owner = Runtime::builder()
        .dispatch_mode(crate::kernel::DispatchMode::force_schedule(
            ("absent", "1"),
            ("absent", 1),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    owner.enter(|| {
        let output = Tensor::ones(&[17]).unwrap().square().unwrap();
        assert!(output.executable().is_err());

        let stats = owner.plan_cache_stats();
        assert_eq!(stats.entries, 0);
        assert_eq!(stats.retained_bytes, 0);
        assert_eq!(stats.generations, 0);
        assert_eq!(stats.misses, 1);
    });
}

#[test]
fn opaque_heap_attributes_execute_without_unaccounted_retention() {
    let owner = runtime((256, 65536));
    owner.enter(|| {
        let input = Tensor::ones(&[2, 3]).unwrap();
        let options = crate::ReduceOptions::new([0], false);
        let first = input.sum_dims(&options).unwrap().executable().unwrap();
        let second = input.sum_dims(&options).unwrap().executable().unwrap();

        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(owner.plan_cache_stats().entries, 0);
        assert_eq!(owner.plan_cache_stats().retained_bytes, 0);
        assert_eq!(
            first.run(&owner, &[&input]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap(),
            [2.0; 3]
        );
    });
}

#[test]
fn aligned_attribute_arcs_charge_header_and_tail_padding() {
    #[repr(align(256))]
    struct Aligned([u8; 256]);
    #[repr(C)]
    struct CountedPayload<T> {
        strong: std::sync::atomic::AtomicUsize,
        weak: std::sync::atomic::AtomicUsize,
        payload: T,
    }

    let value = Aligned([0; 256]);
    assert_eq!(value.0[0], 0);
    let actual = size_of::<CountedPayload<Aligned>>().next_multiple_of(64);
    assert_eq!(actual, 512);
    assert_eq!(
        super::super::cache::arc_bytes(size_of_val(&value), align_of_val(&value)),
        actual
    );
    assert_eq!(
        super::super::cache::arc_bytes(0, 1),
        size_of::<CountedPayload<()>>().next_multiple_of(64)
    );
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
struct ForbiddenTile<const RELAXED: bool>;
// SAFETY: these fault-injection hooks only panic and never access storage.
// Feature and numerical admission must exclude them before any hook is called.
unsafe impl<const RELAXED: bool> crate::kernel::Kernel for ForbiddenTile<RELAXED> {
    type Attributes = ();
    const REQUIRED_NUMERICS: crate::operation::Numerics = if RELAXED {
        crate::operation::Numerics::STRICT.allow_contraction()
    } else {
        crate::operation::Numerics::STRICT
    };
    const TILE: Option<crate::kernel::TileImplementation<()>> =
        Some(crate::kernel::TileImplementation {
            supports: |_, _| panic!("ineligible tile metadata was probed"),
            run: |_, _| panic!("ineligible tile was executed"),
            pair: None,
        });

    fn supports(&self, _: &(), _: crate::kernel::KernelSignature<'_>) -> bool {
        panic!("ineligible kernel metadata was probed")
    }

    fn run(
        &self,
        _: &(),
        _: crate::kernel::KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, crate::TensorError> {
        panic!("ineligible kernel was executed")
    }
}

#[test]
fn warm_discovery_never_probes_disabled_or_numerically_ineligible_kernels() {
    let mut builder = Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(1)
                .with_threading(CpuThreading::CallerOnly),
        )
        .install(BuiltinCpuProvider)
        .unwrap();

    let operation = builder
        .operations
        .iter()
        .find(|operation| operation.identity().name == "square")
        .unwrap()
        .identity();

    let spec = |name: &'static str| crate::kernel::KernelSpec {
        operation,
        identity: crate::kernel::KernelIdentity { name, version: "1" },
        priority: if name == "disabled-tile-probe" {
            101
        } else {
            100
        },
        provider: crate::runtime::ProviderIdentity::of::<ForbiddenTile<false>>("1"),
    };

    let disabled = spec("disabled-tile-probe");
    let feature = crate::kernel::KernelFeature::new("disabled-tile-probe");

    builder
        .register_kernel_with_features(
            disabled,
            ForbiddenTile::<false>,
            &[
                crate::kernel::KernelFeature::new("enabled-tile-probe"),
                feature,
            ],
        )
        .unwrap();
    builder
        .register_kernel(spec("relaxed-tile-probe"), ForbiddenTile::<true>)
        .unwrap();

    let owner = builder.disable_kernel_feature(feature).build().unwrap();
    owner.enter(|| {
        let input = Tensor::ones(&[65537]).unwrap();
        for _ in 0..2 {
            let output = input.square().unwrap().neg().unwrap();
            let _ = output.executable().unwrap();
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![-1.0; 65537]);
        }
    });
}

#[test]
fn alternating_shapes_reuse_two_artifacts_and_bind_fresh_operands_each_call() {
    let owner = runtime((256, 8 * 1024 * 1024));
    owner.enter(|| {
        let chain = |input: &Tensor| input.square().unwrap().neg().unwrap();
        let small = Tensor::from_slice(&[3.0f32; 4097]).unwrap();
        let large = Tensor::from_slice(&[2.0f32; 8193]).unwrap();

        let first_small = chain(&small).executable().unwrap();
        let first_large = chain(&large).executable().unwrap();
        assert!(!Arc::ptr_eq(&first_small, &first_large));
        let stats = owner.plan_cache_stats();
        assert_eq!(stats.entries, 2);

        for round in 1..=4u32 {
            let value = round as f32;
            let small = Tensor::from_slice(&vec![value; 4097]).unwrap();
            let large = Tensor::from_slice(&vec![value + 0.5; 8193]).unwrap();

            let again_small = chain(&small).executable().unwrap();
            let again_large = chain(&large).executable().unwrap();

            assert!(Arc::ptr_eq(&first_small, &again_small));
            assert!(Arc::ptr_eq(&first_large, &again_large));

            let ran = again_small.run(&owner, &[&small]).unwrap().remove(0);
            assert_eq!(ran.to_vec::<f32>().unwrap(), vec![-value * value; 4097]);
            let wrong_extent = again_small.run(&owner, &[&large]);
            assert!(wrong_extent.is_err(), "a mismatched extent is rejected");
            let ran = again_large.run(&owner, &[&large]).unwrap().remove(0);
            let expected = -(value + 0.5) * (value + 0.5);
            assert_eq!(ran.to_vec::<f32>().unwrap(), vec![expected; 8193]);
        }

        let after = owner.plan_cache_stats();
        assert_eq!(after.generations, stats.generations);
        assert_eq!(after.entries, 2);
        assert_eq!(after.retained_bytes, stats.retained_bytes);
    });
}
