//! Public catalog extension: custom Element, Operation, Kernel, and Provider.

use std::any::TypeId;
use std::sync::OnceLock;

use train_station::dtype::{DtypeCaps, DtypeIdentity, DtypeSpec};
use train_station::kernel::{
    DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, FromTensors, InferredOutputs, Numerics, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{CPU_DEVICE, Provider, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{
    BuiltinCpuProvider, Dtype, Element, ErrorKind, Runtime, RuntimeBuilder, Tensor, TensorError,
};

const SAMPLE_ZERO: [u8; 2] = [0, 0];
const SCALE: OperationIdentity = OperationIdentity {
    name: "scale",
    version: "1.0.0",
};
const PAIR: OperationIdentity = OperationIdentity {
    name: "pair",
    version: "1.0.0",
};
const OPAQUE: OperationIdentity = OperationIdentity {
    name: "opaque",
    version: "1.0.0",
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(transparent)]
struct Sample(u16);

// SAFETY: `Sample` is a fixed-width `Copy` integer with no destructor. The
// descriptor width, alignment, packed stride, and zero encoding match `u16`.
unsafe impl Element for Sample {
    fn descriptor() -> &'static Dtype {
        static DTYPE: OnceLock<Dtype> = OnceLock::new();
        DTYPE.get_or_init(|| {
            Dtype::try_new(DtypeSpec {
                identity: DtypeIdentity {
                    name: "sample",
                    version: "1.0.0",
                },
                width: 2,
                alignment: 2,
                element_stride: 2,
                caps: DtypeCaps {
                    host_native: true,
                    real_float: false,
                    complex: false,
                    integer: true,
                    boolean: false,
                },
                zero: &SAMPLE_ZERO,
            })
            .expect("sample dtype")
        })
    }
}

#[derive(Clone, Copy)]
struct ScaleAttributes {
    factor: f32,
}

struct Scale {
    attributes: ScaleAttributes,
}

impl Operation for Scale {
    type Attributes = ScaleAttributes;
    type Output = Tensor;

    fn attributes(&self) -> &Self::Attributes {
        &self.attributes
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "scale requires one input"))?;
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
            input.device,
        )))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.factor.to_bits().to_le_bytes()))
    }
}

#[derive(Clone, Copy)]
struct PairAttributes {
    tag: u32,
}

struct Pair {
    attributes: PairAttributes,
}

impl Operation for Pair {
    type Attributes = PairAttributes;
    type Output = (Tensor, Tensor);

    fn attributes(&self) -> &Self::Attributes {
        &self.attributes
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "pair requires one input"))?;
        let layout = Layout::from_shape(input.shape(), input.layout_ref().element_stride())?;
        Ok(InferredOutputs::two(
            TensorSpec::new(input.dtype, layout.clone(), input.device),
            TensorSpec::new(input.dtype, layout, input.device),
        ))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.tag.to_le_bytes()))
    }
}

struct Opaque;

impl Operation for Opaque {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &Self::Attributes {
        &()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "opaque requires one input"))?;
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
            input.device,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        None
    }
}

trait TestAttributes: Send + Sync + 'static {
    fn factor(&self) -> u16;
    fn fail_after_first(&self) -> bool {
        false
    }
}

impl TestAttributes for ScaleAttributes {
    fn factor(&self) -> u16 {
        self.factor as u16
    }
}

impl TestAttributes for PairAttributes {
    fn factor(&self) -> u16 {
        1
    }

    fn fail_after_first(&self) -> bool {
        self.tag == 99
    }
}

impl TestAttributes for () {
    fn factor(&self) -> u16 {
        1
    }
}

struct TestKernel<A> {
    rank0: bool,
    attributes: std::marker::PhantomData<A>,
}

impl<A> TestKernel<A> {
    fn new(rank0: bool) -> Self {
        Self {
            rank0,
            attributes: std::marker::PhantomData,
        }
    }
}
// SAFETY: eligibility establishes packed Sample inputs/outputs and equal element
// counts. Every fresh output scalar is initialized; no padding is read.
unsafe impl<A: TestAttributes> Kernel for TestKernel<A> {
    type Attributes = A;
    fn supports(&self, _attributes: &A, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        inputs.len() == 1
            && inputs.iter().chain(outputs).all(|spec| {
                spec.dtype == Sample::descriptor().identity()
                    && spec.device == CPU_DEVICE
                    && spec.layout.is_contiguous()
                    && spec.layout.byte_offset() == 0
                    && spec.layout.element_stride() == 2
                    && spec.layout.numel() == inputs[0].layout.numel()
                    && (!self.rank0 || spec.rank() == 0)
            })
    }

    fn run(&self, attributes: &A, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let source = call.inputs()[0];

        for (ordinal, output) in call.outputs().iter_mut().enumerate() {
            for index in 0..source.spec().layout.numel() {
                // SAFETY: supports establishes packed, aligned Sample storage;
                // input is initialized and the output allocation is exclusive.
                unsafe {
                    let value = source.as_ptr().cast::<Sample>().add(index).read();
                    output
                        .as_mut_ptr()
                        .cast::<Sample>()
                        .add(index)
                        .write(Sample(value.0.wrapping_mul(attributes.factor())));
                }
            }

            if ordinal == 0 && attributes.fail_after_first() {
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    "late failure after first output initialization",
                ));
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

struct ExtensionProvider;

impl Provider for ExtensionProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        builder.register_dtype(*Sample::descriptor())?;
        register_scale(builder)?;
        register_pair(builder)?;
        register_opaque(builder)
    }
}

fn register_scale(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Scale>(OperationSpec {
        identity: SCALE,
        domain: OperationDomain::ANY,
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    let provider = ProviderIdentity::of::<ExtensionProvider>("1.0.0");
    builder.register_kernel(
        KernelSpec {
            operation: SCALE,
            identity: KernelIdentity {
                name: "scale_rank0",
                version: "1.0.0",
            },
            priority: 10,
            provider,
        },
        TestKernel::<ScaleAttributes>::new(true),
    )?;
    builder.register_kernel(
        KernelSpec {
            operation: SCALE,
            identity: KernelIdentity {
                name: "scale_any",
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider,
        },
        TestKernel::<ScaleAttributes>::new(false),
    )
}

fn register_pair(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Pair>(OperationSpec {
        identity: PAIR,
        domain: OperationDomain::ANY,
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh, OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: PAIR,
            identity: KernelIdentity {
                name: "pair_cpu",
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<ExtensionProvider>("1.0.0"),
        },
        TestKernel::<PairAttributes>::new(false),
    )
}

fn register_opaque(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Opaque>(OperationSpec {
        identity: OPAQUE,
        domain: OperationDomain::ANY,
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: OPAQUE,
            identity: KernelIdentity {
                name: "opaque_cpu",
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<ExtensionProvider>("1.0.0"),
        },
        TestKernel::<()>::new(false),
    )
}

fn extension_runtime() -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .install(ExtensionProvider)
        .expect("extension")
        .build()
        .expect("freeze")
}

mod contracts;
mod schedules;

mod tiled;
