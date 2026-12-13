use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::execution::SelectionMemo;
use crate::execution::tests::dispatch_tests::{EchoKernel, copy_f32, kernel_spec, unary_spec};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DispatchMode, Kernel, KernelCall, KernelOutcome,
    KernelSignature, SelectedSchedule, select_kernel,
};
use crate::layout::Layout;
use crate::operation::{
    InferredOutputs, Numerics, Operation, OperationIdentity, OperationKey, TensorSpec,
};
use crate::runtime::{
    BuiltinCpuProvider, CPU_DEVICE, Catalog, CpuFeatures, Provider, ProviderIdentity, Runtime,
    RuntimeBuilder,
};
use crate::tensor::Tensor;
use crate::{F32_DTYPE, TensorError};

const IDENTITY: OperationIdentity = OperationIdentity {
    name: "memo_copy",
    version: "1.0.0",
};

#[derive(Default)]
struct Counters {
    supports: AtomicUsize,
    configurations: AtomicUsize,
}

impl Counters {
    fn read(&self) -> (usize, usize) {
        (
            self.supports.load(Ordering::Relaxed),
            self.configurations.load(Ordering::Relaxed),
        )
    }
}

#[derive(Clone)]
struct MemoOperation {
    tag: u32,
    cacheable: bool,
    padding: usize,
}

impl MemoOperation {
    const DEFAULT: Self = Self {
        tag: 0,
        cacheable: true,
        padding: 0,
    };
}

impl Operation for MemoOperation {
    type Attributes = Self;
    type Output = Tensor;

    fn attributes(&self) -> &Self {
        self
    }

    fn infer(_: &Self, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), 4)?,
            input.device,
        )))
    }

    fn key(attributes: &Self) -> Option<OperationKey> {
        attributes.cacheable.then(|| {
            let mut bytes = attributes.tag.to_le_bytes().to_vec();
            bytes.resize(4 + attributes.padding, 0);
            OperationKey::new(bytes)
        })
    }
}

struct CountingKernel(Arc<Counters>);

// SAFETY: Echo's complete F32 CPU signature admits the logical copy; run
// initializes every fresh output element and retains no invocation bindings.
unsafe impl Kernel for CountingKernel {
    type Attributes = MemoOperation;

    fn supports(&self, _: &MemoOperation, signature: KernelSignature<'_>) -> bool {
        self.0.supports.fetch_add(1, Ordering::Relaxed);
        EchoKernel::Copy.supports(&(), signature)
    }

    fn configurations(&self, _: &MemoOperation, _: ConfigurationQuery<'_>) -> ConfigurationSet {
        self.0.configurations.fetch_add(1, Ordering::Relaxed);
        ConfigurationSet::EMPTY
    }

    fn run(
        &self,
        _: &MemoOperation,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        copy_f32(&mut call, 1);
        Ok(KernelOutcome::Ready)
    }
}

struct CountingProvider(Arc<Counters>);

impl Provider for CountingProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        builder.register_operation::<MemoOperation>(unary_spec(IDENTITY))?;
        builder.register_kernel(
            kernel_spec(
                IDENTITY,
                "memo_copy_cpu",
                ProviderIdentity::of::<Self>("1.0.0"),
            ),
            CountingKernel(Arc::clone(&self.0)),
        )
    }
}

struct AdditionalProvider(Arc<Counters>);

impl Provider for AdditionalProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let mut spec = kernel_spec(
            IDENTITY,
            "memo_copy_additional",
            ProviderIdentity::of::<Self>("1.0.0"),
        );
        spec.priority = 10;
        builder.register_kernel(spec, CountingKernel(Arc::clone(&self.0)))
    }
}

fn builder(counters: &Arc<Counters>) -> RuntimeBuilder {
    Runtime::builder()
        .fusion(false)
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(CountingProvider(Arc::clone(counters)))
        .unwrap()
}

fn signature<'a>(
    inputs: &'a [TensorSpec<&'a Layout>],
    outputs: &'a [TensorSpec<&'a Layout>],
) -> KernelSignature<'a> {
    KernelSignature {
        inputs,
        outputs,
        numerics: Numerics::STRICT,
    }
}

#[allow(clippy::too_many_arguments)] // The memo owner plus the ordinary selector inputs.
fn select<'a>(
    memo: &SelectionMemo,
    catalog: &'a Catalog,
    attributes: &MemoOperation,
    query: ConfigurationQuery<'_>,
) -> SelectedSchedule<'a> {
    let operation = catalog.operation_for::<MemoOperation>().unwrap().id();
    memo.select(catalog, (operation, attributes), query)
        .unwrap()
}

fn same_selection(left: SelectedSchedule<'_>, right: SelectedSchedule<'_>) {
    assert_eq!(left.kernel.identity(), right.kernel.identity());
    assert_eq!(left.kernel.provider(), right.kernel.provider());
    assert_eq!(left.configuration, right.configuration);
    assert_eq!(left.cost, right.cost);
    assert_eq!(left.fallback, right.fallback);
}

#[test]
fn a_second_eager_call_skips_supports_and_configurations() {
    let counters = Arc::new(Counters::default());
    let runtime = builder(&counters).build().unwrap();
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32, -0.0, 3.0]).unwrap();
        let output = input.apply(MemoOperation::DEFAULT).unwrap();
        assert_eq!(output.to_vec::<f32>().unwrap()[0], 1.0);
        let cold = counters.read();
        assert_eq!(cold, (1, 1));
        drop((input, output));

        // New values and payloads reuse metadata, never the first call's data.
        let fresh = Tensor::from_slice(&[7.0f32, 0.0, 9.0]).unwrap();
        assert_eq!(
            fresh
                .apply(MemoOperation::DEFAULT)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [7.0, 0.0, 9.0]
        );
        assert_eq!(counters.read(), cold);

        runtime.selection_memo().without(|| {
            fresh.apply(MemoOperation::DEFAULT).unwrap().eval().unwrap();
        });
        assert_eq!(counters.read(), (cold.0 + 1, cold.1 + 1));

        fresh.apply(MemoOperation::DEFAULT).unwrap().eval().unwrap();
        assert_eq!(counters.read(), (cold.0 + 1, cold.1 + 1));
    });
}

#[test]
fn worker_limit_and_hardware_epoch_changes_miss() {
    let counters = Arc::new(Counters::default());
    let runtime = builder(&counters).build().unwrap();
    let memo = SelectionMemo::new();
    let layout = Layout::from_shape(&[4], 4).unwrap();
    let specs = [TensorSpec::new(F32_DTYPE.identity(), &layout, CPU_DEVICE)];
    let hardware = runtime.cpu_executor().hardware();

    for workers in [1, 2, 1] {
        let query = ConfigurationQuery::new(signature(&specs, &specs), Some(&hardware), workers);
        let before = counters.read();
        let cold = select(&memo, runtime.catalog(), &MemoOperation::DEFAULT, query);
        let after = counters.read();
        assert_eq!(after, (before.0 + 1, before.1 + 1));
        same_selection(
            cold,
            select(&memo, runtime.catalog(), &MemoOperation::DEFAULT, query),
        );
        assert_eq!(counters.read(), after);
    }

    runtime.cpu_executor().refresh_topology().unwrap();
    let refreshed = runtime.cpu_executor().hardware();
    assert_ne!(hardware.epoch(), refreshed.epoch());

    let before = counters.read();
    select(
        &memo,
        runtime.catalog(),
        &MemoOperation::DEFAULT,
        ConfigurationQuery::new(signature(&specs, &specs), Some(&refreshed), 1),
    );
    assert_eq!(counters.read(), (before.0 + 1, before.1 + 1));
}

#[test]
fn forced_dispatch_and_proposals_always_bypass_the_memo() {
    let counters = Arc::new(Counters::default());
    let runtime = builder(&counters)
        .dispatch_mode(DispatchMode::force("memo_copy_cpu", "1.0.0"))
        .build()
        .unwrap();
    let automatic = builder(&counters).build().unwrap();
    let memo = SelectionMemo::new();
    let layout = Layout::from_shape(&[4], 4).unwrap();
    let specs = [TensorSpec::new(F32_DTYPE.identity(), &layout, CPU_DEVICE)];
    let query = ConfigurationQuery::new(signature(&specs, &specs), None, 1);

    select(&memo, automatic.catalog(), &MemoOperation::DEFAULT, query);

    for (catalog, query) in [
        (&**runtime.catalog(), query),
        (&**runtime.catalog(), query),
        (&**automatic.catalog(), query.proposing(0)),
        (&**automatic.catalog(), query.proposing(0)),
    ] {
        let before = counters.read();
        select(&memo, catalog, &MemoOperation::DEFAULT, query);
        assert_eq!(counters.read(), (before.0 + 1, before.1 + 1));
    }
}

#[test]
fn feature_masks_and_provider_registration_miss() {
    let counters = Arc::new(Counters::default());
    let scalar = builder(&counters)
        .cpu_features(CpuFeatures::NONE)
        .catalog_for_host(CpuFeatures::ALL)
        .unwrap();
    let vector = builder(&counters)
        .cpu_features(CpuFeatures::NONE.with_sse2(true))
        .catalog_for_host(CpuFeatures::ALL)
        .unwrap();
    let additional = builder(&counters)
        .install(AdditionalProvider(Arc::clone(&counters)))
        .unwrap()
        .build()
        .unwrap();

    assert_ne!(scalar.cpu_features(), vector.cpu_features());
    let memo = SelectionMemo::new();
    let layout = Layout::from_shape(&[4], 4).unwrap();
    let specs = [TensorSpec::new(F32_DTYPE.identity(), &layout, CPU_DEVICE)];
    let query = ConfigurationQuery::new(signature(&specs, &specs), None, 1);

    for catalog in [&scalar, &vector, &**additional.catalog()] {
        let before = counters.read();
        let cold = select(&memo, catalog, &MemoOperation::DEFAULT, query);
        assert!(counters.read().0 > before.0);
        assert!(counters.read().1 > before.1);
        let after = counters.read();
        same_selection(cold, select(&memo, catalog, &MemoOperation::DEFAULT, query));
        assert_eq!(counters.read(), after);
    }
}

#[test]
fn exact_layouts_attributes_and_uncacheable_operations_are_guarded() {
    let counters = Arc::new(Counters::default());
    let runtime = builder(&counters).build().unwrap();
    let memo = SelectionMemo::new();
    let output = Layout::from_shape(&[2, 2], 4).unwrap();
    let layouts = [
        Layout::from_shape(&[2, 2], 4).unwrap(),
        Layout::with_offset_strides(&[2, 2], 0, &[4, 8], 4).unwrap(),
        Layout::with_offset_strides(&[2, 2], 4, &[4, 8], 4).unwrap(),
        Layout::with_offset_strides(&[2, 2], 12, &[-4, -8], 4).unwrap(),
    ];

    for layout in &layouts {
        let inputs = [TensorSpec::new(F32_DTYPE.identity(), layout, CPU_DEVICE)];
        let outputs = [TensorSpec::new(F32_DTYPE.identity(), &output, CPU_DEVICE)];
        let query = ConfigurationQuery::new(signature(&inputs, &outputs), None, 1);
        let before = counters.read();
        let cold = select(&memo, runtime.catalog(), &MemoOperation::DEFAULT, query);
        assert_eq!(counters.read(), (before.0 + 1, before.1 + 1));
        let after = counters.read();
        same_selection(
            cold,
            select(&memo, runtime.catalog(), &MemoOperation::DEFAULT, query),
        );
        assert_eq!(counters.read(), after);
    }

    let specs = [TensorSpec::new(F32_DTYPE.identity(), &output, CPU_DEVICE)];
    let query = ConfigurationQuery::new(signature(&specs, &specs), None, 1);
    for attributes in [
        MemoOperation {
            tag: 1,
            ..MemoOperation::DEFAULT
        },
        MemoOperation {
            cacheable: false,
            ..MemoOperation::DEFAULT
        },
        MemoOperation {
            cacheable: false,
            ..MemoOperation::DEFAULT
        },
        MemoOperation {
            padding: 256,
            ..MemoOperation::DEFAULT
        },
        MemoOperation {
            padding: 256,
            ..MemoOperation::DEFAULT
        },
    ] {
        let before = counters.read();
        select(&memo, runtime.catalog(), &attributes, query);
        assert_eq!(counters.read(), (before.0 + 1, before.1 + 1));
    }
}

#[test]
fn changing_shapes_and_collisions_preserve_exact_work_costs() {
    let counters = Arc::new(Counters::default());
    let runtime = builder(&counters).build().unwrap();
    let memo = SelectionMemo::new();
    let operation = runtime
        .catalog()
        .operation_for::<MemoOperation>()
        .unwrap()
        .id();

    // More shapes than slots force collisions; replay checks exact equality,
    // including different extents inside the same span/team size class.
    for extent in (0..130).chain((0..130).rev()) {
        let layout = Layout::from_shape(&[extent], 4).unwrap();
        let specs = [TensorSpec::new(F32_DTYPE.identity(), &layout, CPU_DEVICE)];
        let query = ConfigurationQuery::new(signature(&specs, &specs), None, 1);
        let expected = select_kernel(
            runtime.catalog(),
            (operation, &MemoOperation::DEFAULT),
            query,
        )
        .unwrap();
        same_selection(
            expected,
            select(&memo, runtime.catalog(), &MemoOperation::DEFAULT, query),
        );
    }
}

#[test]
fn output_layout_dtype_and_numerics_changes_do_not_reuse_a_selection() {
    let counters = Arc::new(Counters::default());
    let runtime = builder(&counters).build().unwrap();
    let memo = SelectionMemo::new();
    let input = Layout::from_shape(&[2, 2], 4).unwrap();
    let reshaped = Layout::from_shape(&[4], 4).unwrap();
    let inputs = [TensorSpec::new(F32_DTYPE.identity(), &input, CPU_DEVICE)];

    for (layout, numerics) in [
        (&input, Numerics::STRICT),
        (&reshaped, Numerics::STRICT),
        (&reshaped, Numerics::STRICT.allow_contraction()),
    ] {
        let outputs = [TensorSpec::new(F32_DTYPE.identity(), layout, CPU_DEVICE)];
        let before = counters.read();
        select(
            &memo,
            runtime.catalog(),
            &MemoOperation::DEFAULT,
            ConfigurationQuery::new(
                KernelSignature {
                    inputs: &inputs,
                    outputs: &outputs,
                    numerics,
                },
                None,
                1,
            ),
        );
        assert_eq!(counters.read(), (before.0 + 1, before.1 + 1));
    }

    let operation = runtime
        .catalog()
        .operation_for::<MemoOperation>()
        .unwrap()
        .id();

    for (inputs, outputs) in [
        (
            [TensorSpec::new(
                crate::F64_DTYPE.identity(),
                &input,
                CPU_DEVICE,
            )],
            inputs,
        ),
        (
            inputs,
            [TensorSpec::new(
                crate::F64_DTYPE.identity(),
                &input,
                CPU_DEVICE,
            )],
        ),
    ] {
        let before = counters.read();
        assert!(
            memo.select(
                runtime.catalog(),
                (operation, &MemoOperation::DEFAULT),
                ConfigurationQuery::new(signature(&inputs, &outputs), None, 1),
            )
            .is_err()
        );
        assert_eq!(counters.read(), (before.0 + 1, before.1));
    }
}

#[test]
fn clones_reuse_selection_and_forks_start_empty() {
    let counters = Arc::new(Counters::default());
    let runtime = builder(&counters).build().unwrap();
    let evaluate = |owner: &Runtime| {
        owner.enter(|| {
            let input = Tensor::from_slice(&[5.0f32]).unwrap();
            assert_eq!(
                input
                    .apply(MemoOperation::DEFAULT)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap(),
                [5.0]
            );
        });
    };

    evaluate(&runtime);
    assert_eq!(counters.read(), (1, 1));
    evaluate(&runtime.clone());
    assert_eq!(counters.read(), (1, 1));
    evaluate(&runtime.fork());
    assert_eq!(counters.read(), (2, 2));
    evaluate(&runtime);
    assert_eq!(counters.read(), (2, 2));
}
