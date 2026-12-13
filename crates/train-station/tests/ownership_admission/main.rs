//! Retained-footprint admission never trusts a canonical key as a heap bound.
//!
//! Each carrier has a one-byte semantic key and inert ballast of one mebibyte owned by
//! its operation, its attributes or a shared pointer. Direct execution stays available.
//! Unsized payloads compile but are never retained by the plan cache, because the
//! catalog cannot size memory a custom type owns. A drop-free carrier is admitted.

use std::marker::PhantomData;
use std::sync::Arc;

use train_station::kernel::{
    DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::plan::{CompileOptions, Dimension, Fusion};
use train_station::runtime::{CPU_DEVICE, Provider, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{
    BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, RuntimeBuilder, Tensor, TensorError,
};

const BALLAST: usize = 1 << 20;

/// Identity copy of its input. `A` is the attribute type and `X` extra operation state.
#[derive(Clone)]
struct Carrier<A, X, const ID: u8> {
    attributes: A,
    #[allow(dead_code, reason = "inert ballast that only owns memory")]
    extra: X,
}

type Plain = Carrier<u8, (), 0>;
type OwnedByAttributes = Carrier<Vec<u8>, (), 1>;
type OwnedByOperation = Carrier<u8, Vec<u8>, 2>;
type SharedPayload = Carrier<Arc<Vec<u8>>, (), 3>;

impl<A, X, const ID: u8> Carrier<A, X, ID> {
    const IDENTITY: OperationIdentity = OperationIdentity {
        name: ["own_plain", "own_attributes", "own_operation", "own_shared"][ID as usize],
        version: "1",
    };
}

impl<A: Clone + Send + Sync + 'static, X: Clone + 'static, const ID: u8> Operation
    for Carrier<A, X, ID>
{
    type Attributes = A;
    type Output = Tensor;

    fn attributes(&self) -> &A {
        &self.attributes
    }

    fn infer(_: &A, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let input = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "carrier requires one input"))?;

        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
            input.device,
        )))
    }

    /// One byte whatever the payload: semantic identity, not a storage bound.
    fn key(_: &A) -> Option<OperationKey> {
        Some(OperationKey::new([ID]))
    }
}

struct CopyKernel<A>(PhantomData<fn() -> A>);

fn is_packed_f32(signature: KernelSignature<'_>) -> bool {
    signature.inputs.len() == 1
        && signature.outputs.len() == 1
        && signature
            .inputs
            .iter()
            .chain(signature.outputs)
            .all(|spec| {
                spec.dtype == F32_DTYPE.identity()
                    && spec.device == CPU_DEVICE
                    && spec.layout.is_contiguous()
                    && spec.layout.element_stride() == 4
                    && spec.shape() == signature.outputs[0].shape()
            })
}

// SAFETY: `is_packed_f32` establishes initialized native F32 spans of equal length and an
// exclusive fresh output; every output element is written once and nothing is retained.
unsafe impl<A: Send + Sync + 'static> Kernel for CopyKernel<A> {
    type Attributes = A;

    fn supports(&self, _: &A, signature: KernelSignature<'_>) -> bool {
        is_packed_f32(signature)
    }

    fn run(&self, _: &A, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let source = call.inputs()[0];
        let count = source.spec().layout.numel();
        for index in 0..count {
            // SAFETY: `supports` proved packed aligned F32 input and an exclusive output.
            unsafe {
                let value = source
                    .as_ptr()
                    .add(source.spec().layout.byte_offset())
                    .cast::<f32>()
                    .add(index)
                    .read();
                call.outputs()[0]
                    .as_mut_ptr()
                    .cast::<f32>()
                    .add(index)
                    .write(value);
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

struct CarrierProvider;

fn register<A, X, const ID: u8>(
    builder: &mut RuntimeBuilder,
    provider: ProviderIdentity,
) -> Result<(), TensorError>
where
    A: Clone + Send + Sync + 'static,
    X: Clone + Send + Sync + 'static,
{
    builder.register_operation::<Carrier<A, X, ID>>(OperationSpec {
        identity: Carrier::<A, X, ID>::IDENTITY,
        domain: OperationDomain::ANY,
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;
    builder.register_kernel(
        KernelSpec {
            operation: Carrier::<A, X, ID>::IDENTITY,
            identity: KernelIdentity {
                name: "own_copy",
                version: "1",
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider,
        },
        CopyKernel::<A>(PhantomData),
    )?;

    Ok(())
}

impl Provider for CarrierProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let provider = ProviderIdentity::of::<Self>("1");
        register::<u8, (), 0>(builder, provider)?;
        register::<Vec<u8>, (), 1>(builder, provider)?;
        register::<u8, Vec<u8>, 2>(builder, provider)?;
        register::<Arc<Vec<u8>>, (), 3>(builder, provider)
    }
}

fn owner() -> Runtime {
    Runtime::builder()
        .plan_cache_limit(256, 64 << 20)
        .install(BuiltinCpuProvider)
        .expect("builtin provider")
        .install(CarrierProvider)
        .expect("carrier provider")
        .build()
        .expect("freeze catalog")
}

/// `carrier(x)` over one runtime-labelled axis.
fn definition(
    runtime: &Runtime,
    carrier: impl Operation<Output = Tensor> + Clone + Send + Sync,
) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let x = builder
        .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
        .unwrap();
    let out = builder.operation(carrier, &[x]).unwrap()[0];

    builder.finish(&[out]).unwrap()
}

fn input() -> Tensor {
    Tensor::from_iter((0..4096).map(|index| index as f32), &[4096]).unwrap()
}

/// Compiles the definition, checks its result against the input and returns the
/// cache's entry count and retained bytes afterwards.
fn compile_and_run(
    runtime: &Runtime,
    carrier: impl Operation<Output = Tensor> + Clone + Send + Sync,
) -> (usize, usize) {
    let compiled = runtime
        .compile(&definition(runtime, carrier), CompileOptions::new())
        .expect("explicit compilation of the definition");
    let input = input();
    let output = compiled.apply(&[&input]).unwrap();
    assert_eq!(
        output[0].to_vec::<f32>().unwrap(),
        input.to_vec::<f32>().unwrap()
    );

    // An unsized carrier is reported by its inline objects only, never by a guess at the
    // ballast, so the figure stays a lower bound rather than a false hard limit.
    let report = compiled.report().unwrap();
    assert!(report.bytes() > 0 && report.bytes() < BALLAST);
    assert!(report.variants().is_empty());
    let stats = runtime.plan_cache_stats();

    (stats.entries, stats.retained_bytes)
}

fn owned_by_operation(tag: u8) -> OwnedByOperation {
    OwnedByOperation {
        attributes: tag,
        extra: vec![tag; BALLAST],
    }
}

#[test]
fn drop_free_carrier_is_admitted_and_bounded() {
    let runtime = owner();
    runtime.enter(|| {
        let plain = Plain {
            attributes: 7,
            extra: (),
        };
        let (entries, retained) = compile_and_run(&runtime, plain);
        assert_eq!(entries, 1);
        assert!(retained > 0 && retained < BALLAST);
    });
}

#[test]
fn compact_key_never_bounds_operation_owned_heap() {
    let runtime = owner();
    runtime.enter(|| {
        // Compiles and runs, but the one-byte key must not be charged as its size.
        assert_eq!(compile_and_run(&runtime, owned_by_operation(2)), (0, 0));
        // A second compilation misses: nothing was retained to hit.
        assert_eq!(compile_and_run(&runtime, owned_by_operation(2)), (0, 0));
        assert_eq!(runtime.plan_cache_stats().hits, 0);
    });
}

#[test]
fn unsized_carrier_does_not_displace_a_bounded_entry() {
    let runtime = owner();
    runtime.enter(|| {
        let plain = Plain {
            attributes: 9,
            extra: (),
        };
        let bounded = compile_and_run(&runtime, plain);
        assert_eq!(bounded.0, 1);
        assert_eq!(compile_and_run(&runtime, owned_by_operation(3)), bounded);
        assert_eq!(
            compile_and_run(
                &runtime,
                OwnedByAttributes {
                    attributes: vec![1; BALLAST],
                    extra: (),
                },
            ),
            bounded
        );
        assert_eq!(
            compile_and_run(
                &runtime,
                SharedPayload {
                    attributes: Arc::new(vec![3; BALLAST]),
                    extra: (),
                },
            ),
            bounded
        );
    });
}

#[test]
fn attribute_owned_payloads_bypass_cache_and_run_directly() {
    let runtime = owner();
    runtime.enter(|| {
        let shared = Arc::new(vec![3u8; BALLAST]);
        let attribute_owned = OwnedByAttributes {
            attributes: vec![1; BALLAST],
            extra: (),
        };
        let shared_payload = SharedPayload {
            attributes: Arc::clone(&shared),
            extra: (),
        };

        for _ in 0..2 {
            assert_eq!(compile_and_run(&runtime, attribute_owned.clone()), (0, 0));
            assert_eq!(compile_and_run(&runtime, shared_payload.clone()), (0, 0));
            assert_eq!(Arc::strong_count(&shared), 2);
        }

        let stats = runtime.plan_cache_stats();
        assert_eq!((stats.entries, stats.retained_bytes), (0, 0));
        assert_eq!(stats.hits, 0);

        // Direct execution is unaffected and retains nothing of the payload afterwards.
        let input = input();
        let expected = input.to_vec::<f32>().unwrap();
        assert_eq!(
            input
                .apply(attribute_owned)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            expected
        );
        assert_eq!(
            input
                .apply(shared_payload)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            expected
        );
        assert_eq!(runtime.plan_cache_stats().entries, 0);
        assert_eq!(Arc::strong_count(&shared), 1);

        let compiled = runtime
            .compile(
                &definition(
                    &runtime,
                    SharedPayload {
                        attributes: Arc::clone(&shared),
                        extra: (),
                    },
                ),
                CompileOptions::new(),
            )
            .unwrap();
        // The temporary definition is gone; the caller's artifact owns the fallback.
        assert!(Arc::strong_count(&shared) > 1);
        assert_eq!(
            compiled.apply(&[&input]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap(),
            expected
        );
        drop(compiled);
        assert_eq!(Arc::strong_count(&shared), 1);
        let stats = runtime.plan_cache_stats();
        assert_eq!((stats.entries, stats.retained_bytes, stats.hits), (0, 0, 0));
    });
}
