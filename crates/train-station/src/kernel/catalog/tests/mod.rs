pub(super) mod avx512_policy;
pub(super) mod builtin_configurations;
pub(super) mod foreign_devices;

use super::{FallbackReason, Ranked, RankedSet, rank_one};
use crate::dtype::{CatalogToken, F32_DTYPE, F64_DTYPE};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, CostInput, Kernel, KernelCall, KernelConfiguration,
    KernelDescriptor, KernelDomain, KernelIdentity, KernelOutcome, KernelSignature, WorkFacts,
    estimate_cost,
};
use crate::layout::Layout;
use crate::operation::{Numerics, OperationIdentity, OutputAlias, TensorSpec};
use crate::runtime::{CPU_DEVICE, ProviderIdentity};

#[test]
fn the_builtin_catalog_freezes_with_unique_default_priorities() {
    let runtime = crate::Runtime::builder()
        .install(crate::BuiltinCpuProvider)
        .expect("builtin registration")
        .build()
        .expect("builtin catalog freezes");

    let catalog = runtime.catalog();
    assert!(!catalog.operations().is_empty());
    assert!(!catalog.kernels().is_empty());

    for operation in catalog.operations() {
        let defaults = operation
            .all_candidates()
            .iter()
            .filter(|&&index| {
                catalog.kernels()[index as usize].priority()
                    == crate::kernel::DEFAULT_KERNEL_PRIORITY
            })
            .count();

        assert!(
            defaults <= 1,
            "{:?}: {defaults} defaults",
            operation.identity()
        );
    }
}

#[test]
fn the_builtin_catalog_rejects_an_injected_duplicate_default() {
    let mut builder = crate::Runtime::builder()
        .install(crate::BuiltinCpuProvider)
        .expect("builtin registration");
    let original = builder
        .kernels
        .iter()
        .find(|kernel| kernel.priority() == crate::kernel::DEFAULT_KERNEL_PRIORITY)
        .expect("builtin default");
    let mut duplicate = cost_kernel(None);
    duplicate.operation = original.operation;
    duplicate.op_index = original.op_index;
    duplicate.catalog = original.catalog;
    duplicate.provider_order = original.provider_order + 1;
    duplicate.priority = crate::kernel::DEFAULT_KERNEL_PRIORITY;
    builder.kernels.push(duplicate);

    let error = super::freeze_kernels(builder.operations, builder.kernels).unwrap_err();
    assert_eq!(error.kind(), crate::ErrorKind::Catalog);
    assert_eq!(error.to_string(), "ambiguous equal-priority defaults");
}

#[test]
fn streamed_rank_keeps_a_later_winner() {
    let mut ranked = RankedSet::empty();

    for index in 0..64 {
        ranked.push(Ranked {
            kernel_index: index as u32,
            configuration: KernelConfiguration::OPAQUE,
            cost: estimate_cost(CostInput::new(1, (1_000, 1_000, false))),
            priority: 0,
            fallback: FallbackReason::Selected,
        });
    }

    ranked.push(Ranked {
        kernel_index: 99,
        configuration: KernelConfiguration::OPAQUE,
        cost: estimate_cost(CostInput::new(1, (1, 1, false))),
        priority: 0,
        fallback: FallbackReason::Selected,
    });

    assert_eq!(ranked.best.expect("best").kernel_index, 99);
    assert!(!ranked.priority_tie);
}

#[test]
fn streamed_rank_keeps_cross_kernel_cost_ties() {
    let mut ranked = RankedSet::empty();

    for (kernel_index, priority) in [(1, 0), (2, 9), (2, 10)] {
        ranked.push(Ranked {
            kernel_index,
            configuration: KernelConfiguration::OPAQUE,
            cost: estimate_cost(CostInput::new(1, (1, 1, false))),
            priority,
            fallback: FallbackReason::Selected,
        });
    }

    assert_eq!(ranked.best.expect("best").priority, 10);
    assert!(ranked.priority_tie);
}

#[test]
fn opaque_cost_counts_materialized_outputs_in_any_order() {
    let dense_layout = Layout::from_shape(&[16], 4).unwrap();
    let scalar_layout = Layout::scalar(8).unwrap();
    let empty_layout = Layout::from_shape(&[0], 4).unwrap();
    let dense = TensorSpec::new(F32_DTYPE.identity(), &dense_layout, CPU_DEVICE);
    let scalar = TensorSpec::new(F64_DTYPE.identity(), &scalar_layout, CPU_DEVICE);
    let empty = TensorSpec::new(F32_DTYPE.identity(), &empty_layout, CPU_DEVICE);
    let fresh = OutputAlias::Fresh;
    let alias = OutputAlias::ViewOf { input: 0 };
    let kernel = cost_kernel(None);

    let estimate =
        |inputs: &[TensorSpec<&Layout>],
         outputs: &[TensorSpec<&Layout>],
         aliases: &[OutputAlias]| { ranked_cost(&kernel, (inputs, outputs, aliases)) };

    // One F32 input: 16 * 4 bytes. Fresh F64 scalar + F32 dense: 8 + 16 * 4.
    let expected_bytes = 16 * 4 + 8 + 16 * 4;
    let scalar_first = estimate(&[dense], &[scalar, dense], &[fresh, fresh]);
    let dense_first = estimate(&[dense], &[dense, scalar], &[fresh, fresh]);

    assert_eq!(
        scalar_first.configuration.work(),
        dense_first.configuration.work()
    );
    assert_eq!(scalar_first.cost, dense_first.cost);
    assert_eq!(scalar_first.cost.logical_bytes(), expected_bytes);
    assert_eq!(scalar_first.cost.bytes(), expected_bytes);
    assert_eq!(scalar_first.cost.cache_bytes(), expected_bytes);
    assert_eq!(scalar_first.cost.flops(), 1 + 16); // Approximate ranking proxy.
    assert!(!scalar_first.cost.peak_known());
    assert!(!scalar_first.cost.bandwidth_known());
    assert!(!scalar_first.cost.cache_known());

    // Two fresh dense outputs each write 16 * 4 bytes, in addition to the read.
    let two_dense = estimate(&[dense], &[dense, dense], &[fresh, fresh]);

    assert_eq!(two_dense.cost.logical_bytes(), 3 * 16 * 4);
    assert_eq!(two_dense.cost.bytes(), 3 * 16 * 4);

    let alias_first = estimate(&[dense], &[dense, scalar], &[alias, fresh]);
    let alias_last = estimate(&[dense], &[scalar, dense], &[fresh, alias]);

    assert_eq!(alias_first.cost, alias_last.cost);
    assert_eq!(alias_first.cost.logical_bytes(), 16 * 4 + 8);
    assert_eq!(alias_first.cost.bytes(), 16 * 4 + 8);
    assert_eq!(alias_first.cost.flops(), 1);

    let alias_only = estimate(&[dense], &[dense], &[alias]);
    assert_eq!(alias_only.cost.logical_bytes(), 16 * 4);
    assert_eq!(alias_only.cost.flops(), 0);

    let all_empty = estimate(&[empty], &[empty, empty], &[fresh, fresh]);
    assert_eq!(all_empty.cost.logical_bytes(), 0);
    assert_eq!(all_empty.cost.bytes(), 0);
    assert_eq!(all_empty.cost.flops(), 0);

    let empty_first = estimate(&[dense], &[empty, dense], &[fresh, fresh]);
    let empty_last = estimate(&[dense], &[dense, empty], &[fresh, fresh]);

    assert_eq!(empty_first.cost, empty_last.cost);
    assert_eq!(empty_first.cost.logical_bytes(), 2 * 16 * 4);
    assert_eq!(empty_first.cost.bytes(), 2 * 16 * 4);
    assert_eq!(empty_first.cost.flops(), 16);

    let supplied = WorkFacts::analytical((777, 123, 91, 83), (4, 1, 1), false);
    let specialist = cost_kernel(Some(supplied));
    let selected = ranked_cost(&specialist, (&[dense], &[scalar, dense], &[fresh, fresh]));

    assert_eq!(selected.configuration.work(), supplied);
    assert_eq!(selected.cost.flops(), 777);
    assert_eq!(selected.cost.logical_bytes(), 123);
    assert_eq!(selected.cost.bytes(), 91);
    assert_eq!(selected.cost.cache_bytes(), 83);

    // Matched statistic+copy work: 16 additions, one input read and both writes.
    let explicit = cost_kernel(Some(WorkFacts::analytical(
        (16, expected_bytes, expected_bytes, expected_bytes),
        (8, 1, 1),
        false,
    )));
    let explicit = ranked_cost(&explicit, (&[dense], &[scalar, dense], &[fresh, fresh]));

    assert_eq!(scalar_first.cost.ranking(), 4253);
    assert_eq!(explicit.cost.ranking(), 4252);

    let mut competition = RankedSet::empty();
    competition.push(scalar_first);
    competition.push(explicit);
    assert_eq!(competition.best.unwrap().cost, explicit.cost);

    let mut reversed = RankedSet::empty();
    reversed.push(explicit);
    reversed.push(dense_first);
    assert_eq!(reversed.best.unwrap().cost, explicit.cost);
}

#[test]
fn opaque_cost_counts_logical_reads_without_charging_address_holes() {
    let strided = Layout::with_offset_strides(&[3], 0, &[16], 4).unwrap();
    let broadcast = Layout::with_offset_strides(&[5], 0, &[0], 4).unwrap();
    let output = Layout::from_shape(&[3], 4).unwrap();
    let inputs = [
        TensorSpec::new(F32_DTYPE.identity(), &strided, CPU_DEVICE),
        TensorSpec::new(F32_DTYPE.identity(), &broadcast, CPU_DEVICE),
    ];
    let outputs = [TensorSpec::new(F32_DTYPE.identity(), &output, CPU_DEVICE)];

    let ranked = ranked_cost(
        &cost_kernel(None),
        (&inputs, &outputs, &[OutputAlias::Fresh]),
    );

    // Logical: three strided reads + five repeated reads + three writes, all F32.
    assert_eq!(ranked.cost.logical_bytes(), (3 + 5 + 3) * 4);
    // Issued: the repeated input contributes one read; stride holes contribute none.
    assert_eq!(ranked.cost.bytes(), (3 + 1 + 3) * 4);
    assert_eq!(ranked.cost.cache_bytes(), (3 + 1 + 3) * 4);
}

#[test]
fn opaque_cost_saturates_large_metadata_without_allocating_tensor_storage() {
    let elements = usize::MAX / 4;
    let layout = Layout::from_shape(&[elements], 4).unwrap();
    let spec = TensorSpec::new(F32_DTYPE.identity(), &layout, CPU_DEVICE);

    let ranked = ranked_cost(
        &cost_kernel(None),
        (&[], &[spec; 5], &[OutputAlias::Fresh; 5]),
    );

    let expected_elements = (elements as u64).saturating_mul(5);
    let expected_bytes = (elements as u64).saturating_mul(4).saturating_mul(5);

    assert_eq!(ranked.cost.flops(), expected_elements);
    assert_eq!(ranked.cost.logical_bytes(), expected_bytes);
    assert_eq!(ranked.cost.bytes(), expected_bytes);
    assert_eq!(ranked.cost.cache_bytes(), expected_bytes);
}

fn ranked_cost(
    kernel: &KernelDescriptor,
    (inputs, outputs, aliases): (
        &[TensorSpec<&Layout>],
        &[TensorSpec<&Layout>],
        &[OutputAlias],
    ),
) -> Ranked {
    let signature = KernelSignature {
        inputs,
        outputs,
        numerics: Numerics::STRICT,
    };

    rank_one(
        kernel,
        (aliases, 0, &(), ConfigurationQuery::new(signature, None, 1)),
        None,
    )
    .best
    .expect("one serial candidate")
}

fn cost_kernel(work: Option<WorkFacts>) -> KernelDescriptor {
    KernelDescriptor {
        kernel: Box::new(CostKernel { work }),
        features: Box::new([]),
        priority: 0,
        op_index: 0,
        requirements: (Numerics::STRICT, KernelDomain::Any, false, true),
        provider_order: 0,
        catalog: CatalogToken::UNBOUND,
        operation: OperationIdentity {
            name: "cost-fixture",
            version: "1",
        },
        identity: KernelIdentity {
            name: "cost-fixture",
            version: "1",
        },
        provider: ProviderIdentity::of::<CostKernel>("1"),
    }
}

struct CostKernel {
    work: Option<WorkFacts>,
}

// SAFETY: this metadata-only fixture admits no execution and never accesses storage.
unsafe impl Kernel for CostKernel {
    type Attributes = ();

    fn supports(&self, _: &(), _: KernelSignature<'_>) -> bool {
        false
    }

    fn configurations(&self, _: &(), _: ConfigurationQuery<'_>) -> ConfigurationSet {
        let mut configurations = ConfigurationSet::EMPTY;
        if let Some(work) = self.work {
            configurations.push(KernelConfiguration::OPAQUE.with_work(work));
        }
        configurations
    }

    fn run(&self, _: &(), _: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        Err(TensorError::execution(
            "cost fixture does not admit execution",
        ))
    }
}
