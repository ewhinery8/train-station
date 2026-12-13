use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::thread;

use crate::error::ErrorKind;
use crate::kernel::{
    DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec,
};
use crate::layout::{Layout, LogicalCopy, copy_logical};
use crate::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use crate::runtime::{
    BuiltinCpuProvider, Provider, ProviderIdentity, Runtime, RuntimeBuilder, default_runtime,
};
use crate::tensor::Tensor;
use crate::{F32_DTYPE, TensorError};

pub(in super::super) const ECHO: OperationIdentity = OperationIdentity {
    name: "echo",
    version: "1.0.0",
};
pub(in super::super) const ECHO_TAGGED: OperationIdentity = OperationIdentity {
    name: "echo_tagged",
    version: "1.0.0",
};
pub(in super::super) const ECHO_OPAQUE: OperationIdentity = OperationIdentity {
    name: "echo_opaque",
    version: "1.0.0",
};
pub(in super::super) const ECHO_PAIR: OperationIdentity = OperationIdentity {
    name: "echo_pair",
    version: "1.0.0",
};
pub(in super::super) const ECHO_BINARY: OperationIdentity = OperationIdentity {
    name: "echo_binary",
    version: "1.0.0",
};
pub(in super::super) const ECHO_REENTER: OperationIdentity = OperationIdentity {
    name: "echo_reenter",
    version: "1.0.0",
};
pub(in super::super) const ECHO_PANIC: OperationIdentity = OperationIdentity {
    name: "echo_panic",
    version: "1.0.0",
};
pub(in super::super) const ECHO_BARE: OperationIdentity = OperationIdentity {
    name: "echo_bare",
    version: "1.0.0",
};

pub(in super::super) struct Echo;
pub(in super::super) struct EchoOpaque;
pub(in super::super) struct EchoPair;
pub(in super::super) struct EchoBinary;
pub(in super::super) struct EchoReenter;
pub(in super::super) struct EchoPanic;
pub(in super::super) struct EchoBare;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in super::super) struct EchoTagged {
    attributes: EchoTag,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in super::super) struct EchoTag {
    pub(in super::super) tag: u32,
}

thread_local! {
    pub(in super::super) static REENTER: RefCell<Option<Tensor>> = const { RefCell::new(None) };
}

macro_rules! unary_infer {
    ($name:literal) => {
        fn infer(
            _attributes: &Self::Attributes,
            inputs: &[TensorSpec<&Layout>],
        ) -> Result<InferredOutputs, TensorError> {
            let input = inputs.first().ok_or_else(|| {
                TensorError::new(ErrorKind::Shape, concat!($name, " requires one input"))
            })?;

            Ok(InferredOutputs::one(TensorSpec::new(
                input.dtype,
                Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
                input.device,
            )))
        }
    };
}

impl Operation for Echo {
    type Attributes = ();
    type Output = Tensor;
    fn attributes(&self) -> &Self::Attributes {
        static UNIT: () = ();
        &UNIT
    }
    unary_infer!("echo");
    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Operation for EchoTagged {
    type Attributes = EchoTag;
    type Output = Tensor;
    fn attributes(&self) -> &Self::Attributes {
        &self.attributes
    }
    unary_infer!("echo_tagged");
    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.tag.to_le_bytes()))
    }
}

impl Operation for EchoOpaque {
    type Attributes = ();
    type Output = Tensor;
    fn attributes(&self) -> &Self::Attributes {
        static UNIT: () = ();
        &UNIT
    }
    unary_infer!("echo_opaque");
    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        None
    }
}

impl Operation for EchoPair {
    type Attributes = ();
    type Output = (Tensor, Tensor);
    fn attributes(&self) -> &Self::Attributes {
        static UNIT: () = ();
        &UNIT
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "echo_pair requires one input"))?;
        let layout = Layout::from_shape(input.shape(), input.layout_ref().element_stride())?;

        Ok(InferredOutputs::two(
            TensorSpec::new(input.dtype, layout.clone(), input.device),
            TensorSpec::new(input.dtype, layout, input.device),
        ))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Operation for EchoBinary {
    type Attributes = ();
    type Output = Tensor;
    fn attributes(&self) -> &Self::Attributes {
        static UNIT: () = ();
        &UNIT
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "echo_binary requires two inputs"))?;

        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
            input.device,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Operation for EchoReenter {
    type Attributes = ();
    type Output = Tensor;
    fn attributes(&self) -> &Self::Attributes {
        static UNIT: () = ();
        &UNIT
    }
    unary_infer!("echo_reenter");
    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Operation for EchoPanic {
    type Attributes = ();
    type Output = Tensor;
    fn attributes(&self) -> &Self::Attributes {
        static UNIT: () = ();
        &UNIT
    }
    unary_infer!("echo_panic");
    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Operation for EchoBare {
    type Attributes = ();
    type Output = Tensor;
    fn attributes(&self) -> &Self::Attributes {
        static UNIT: () = ();
        &UNIT
    }
    unary_infer!("echo_bare");
    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in super::super) enum EchoKernel {
    Copy,
    Pair,
    Reenter,
    Panic,
}

pub(in super::super) fn copy_f32(call: &mut KernelCall<'_>, outputs: usize) {
    let source = call.inputs()[0];
    let source_spec = source.spec();
    let source_layout = source_spec.layout_ref();

    if source_layout.numel() == 0 {
        return;
    }

    let dests = call.outputs();
    for output in dests.iter_mut().take(outputs) {
        // SAFETY: test kernel copies initialized f32 encodings into exclusive
        // checkout storage; source and dest do not alias.
        unsafe {
            copy_logical(
                LogicalCopy {
                    source: source.as_ptr(),
                    destination: output.as_mut_ptr(),
                    width: F32_DTYPE.width(),
                },
                source_layout,
                output.spec().layout_ref().element_stride(),
            );
        }
    }
}

// SAFETY: test kernels write only KernelCall outputs; Copy/Pair initialize every
// logical f32; Reenter/Panic do not publish partial buffers.
unsafe impl Kernel for EchoKernel {
    type Attributes = ();
    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs: specs,
            outputs,
            ..
        } = signature;

        !specs.is_empty()
            && specs.iter().chain(outputs).all(|spec| {
                spec.dtype == F32_DTYPE.identity()
                    && spec.device == crate::runtime::CPU_DEVICE
                    && spec.layout.element_stride() == 4
            })
            && outputs.len() == if matches!(self, Self::Pair) { 2 } else { 1 }
            && outputs.iter().all(|spec| {
                spec.layout.is_contiguous()
                    && spec.layout.byte_offset() == 0
                    && spec.layout.numel() == specs[0].layout.numel()
            })
    }

    fn run(
        &self,
        _attributes: &(),
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        match self {
            Self::Copy => copy_f32(&mut call, 1),
            Self::Pair => copy_f32(&mut call, 2),
            Self::Reenter => {
                let _result = REENTER.with(|slot| {
                    slot.borrow()
                        .as_ref()
                        .map(|tensor| tensor.eval().map(|_| ()))
                });
                // Even swallowed reentry must poison the enclosing invocation.
                copy_f32(&mut call, 1);
            }
            Self::Panic => panic!("dispatch unwind"),
        }

        Ok(KernelOutcome::Ready)
    }
}

pub(in super::super) struct EchoProvider;

impl Provider for EchoProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let provider = ProviderIdentity::of::<EchoProvider>("1.0.0");

        builder.register_operation::<Echo>(unary_spec(ECHO))?;
        builder.register_kernel(kernel_spec(ECHO, "echo_cpu", provider), EchoKernel::Copy)?;

        builder.register_operation::<EchoTagged>(unary_spec(ECHO_TAGGED))?;
        builder.register_kernel(
            kernel_spec(ECHO_TAGGED, "echo_tagged_cpu", provider),
            crate::execution::tests::dispatch_contract::TaggedKernel,
        )?;

        builder.register_operation::<EchoOpaque>(unary_spec(ECHO_OPAQUE))?;
        builder.register_kernel(
            kernel_spec(ECHO_OPAQUE, "echo_opaque_cpu", provider),
            EchoKernel::Copy,
        )?;

        builder.register_operation::<EchoPair>(OperationSpec {
            identity: ECHO_PAIR,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh, OutputAlias::Fresh],
        })?;
        builder.register_kernel(
            kernel_spec(ECHO_PAIR, "echo_pair_cpu", provider),
            EchoKernel::Pair,
        )?;

        builder.register_operation::<EchoBinary>(OperationSpec {
            identity: ECHO_BINARY,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(2),
            aliases: &[OutputAlias::Fresh],
        })?;
        builder.register_kernel(
            kernel_spec(ECHO_BINARY, "echo_binary_cpu", provider),
            EchoKernel::Copy,
        )?;

        builder.register_operation::<EchoReenter>(unary_spec(ECHO_REENTER))?;
        builder.register_kernel(
            kernel_spec(ECHO_REENTER, "echo_reenter_cpu", provider),
            EchoKernel::Reenter,
        )?;

        builder.register_operation::<EchoPanic>(unary_spec(ECHO_PANIC))?;
        builder.register_kernel(
            kernel_spec(ECHO_PANIC, "echo_panic_cpu", provider),
            EchoKernel::Panic,
        )?;

        builder.register_operation::<EchoBare>(unary_spec(ECHO_BARE))?;

        Ok(())
    }
}

pub(in super::super) fn unary_spec(identity: OperationIdentity) -> OperationSpec {
    OperationSpec {
        identity,
        domain: OperationDomain::ANY,
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    }
}

pub(in super::super) fn kernel_spec(
    operation: OperationIdentity,
    name: &'static str,
    provider: ProviderIdentity,
) -> KernelSpec {
    KernelSpec {
        operation,
        identity: KernelIdentity {
            name,
            version: "1.0.0",
        },
        priority: DEFAULT_KERNEL_PRIORITY,
        provider,
    }
}

pub(in super::super) fn echo_runtime() -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .install(EchoProvider)
        .expect("echo")
        .build()
        .expect("freeze")
}

mod errors;
mod roundtrip;
mod warmup;
