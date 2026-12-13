//! The `discover` hook through the public extension surface: a toy operation
//! whose scale factor is read from a second input before inference.

use std::cell::Cell;

use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::operation::{
    Arity, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::runtime::ProviderIdentity;
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor, TensorError};

thread_local! {
    /// Evaluations of the factor input that `discover` performed on this thread.
    static DISCOVERED: Cell<usize> = const { Cell::new(0) };
}

/// `output = input * factor`, where `factor` is the single element of a second input.
struct Scaled {
    factor: Option<f32>,
}

const F32_ONLY: &[crate::dtype::DtypeIdentity] = &[crate::dtype::DtypeIdentity {
    name: "f32",
    version: "1.0.0",
}];

impl Operation for Scaled {
    type Attributes = Option<f32>;
    type Output = Tensor;

    fn attributes(&self) -> &Option<f32> {
        &self.factor
    }

    fn discover(self, inputs: &[&Tensor]) -> Result<Self, TensorError> {
        // Domain checks already ran; this check also runs before any evaluation.
        if inputs[1].numel() != 1 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "the factor input is one element",
            ));
        }

        DISCOVERED.with(|count| count.set(count.get() + 1));
        let factor = inputs[1].to_vec::<f32>()?[0];

        Ok(Self {
            factor: Some(factor),
        })
    }

    fn infer(
        factor: &Option<f32>,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if factor.is_none() {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "factor was not discovered",
            ));
        }

        let input = inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), 4)?,
            input.device,
        )))
    }

    fn key(_: &Option<f32>) -> Option<OperationKey> {
        None
    }
}

impl Differentiation for Scaled {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::from_bits(2, 0b01);

    fn vjp(
        factor: &Option<f32>,
        _: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let scale = Tensor::scalar(factor.expect("discovered before recording"))?;
        Ok(vec![cotangents[0].mul(&scale)?, Tensor::zeros(&[])?])
    }
}

struct ScaledKernel;

// SAFETY: `supports` admits packed native F32 input and output of equal shape; the
// output is fully written and the factor input is not read.
unsafe impl Kernel for ScaledKernel {
    type Attributes = Option<f32>;

    fn supports(&self, factor: &Option<f32>, signature: KernelSignature<'_>) -> bool {
        factor.is_some()
            && signature.outputs.len() == 1
            && signature.inputs[0].layout.is_contiguous()
            && signature.outputs[0].layout.is_contiguous()
            && signature.inputs[0].layout.byte_offset() == 0
            && signature.inputs[0].shape() == signature.outputs[0].shape()
    }

    fn run(
        &self,
        factor: &Option<f32>,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let input = call.inputs()[0];
        let count = input.spec().layout.numel();
        let (factor, source) = (factor.expect("supports"), input.as_ptr().cast::<f32>());
        let output = call.outputs()[0].as_mut_ptr().cast::<f32>();

        for slot in 0..count {
            // SAFETY: packed F32 spans of `count` elements; the output is exclusive.
            unsafe { output.add(slot).write(source.add(slot).read() * factor) };
        }

        Ok(KernelOutcome::Ready)
    }
}

fn runtime() -> Runtime {
    let identity = OperationIdentity {
        name: "discover_scaled",
        version: "1",
    };

    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<Scaled>(OperationSpec {
            identity,
            domain: OperationDomain {
                dtypes: DtypeDomain::OneOf(F32_ONLY),
                devices: crate::operation::DeviceDomain::Any,
                ranks: RankConstraint::Any,
            },
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(2),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "discover_scaled_cpu",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            ScaledKernel,
        )
        .unwrap();

    builder.register_differentiation::<Scaled>().unwrap();
    builder.build().unwrap()
}

#[test]
fn domain_errors_precede_evaluation_and_discovery_resolves_attributes() {
    runtime().enter(|| {
        let deferred_factor = Tensor::scalar(3.0f32)
            .unwrap()
            .add(&Tensor::scalar(0.0f32).unwrap())
            .unwrap();
        assert!(!deferred_factor.value().is_ready());
        let before = DISCOVERED.with(Cell::get);

        // An i64 input is outside the registered dtype domain: no discovery, no evaluation.
        let ints = Tensor::from_slice(&[1i64, 2]).unwrap();
        let error = ints
            .apply_inputs(Scaled { factor: None }, &[&deferred_factor])
            .map(|_| ())
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Dtype);
        assert!(!deferred_factor.value().is_ready());
        assert_eq!(DISCOVERED.with(Cell::get), before);

        // Discovery's own check also runs before it evaluates anything.
        let two = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
        let pending = Tensor::from_slice(&[1.0f32, 2.0])
            .unwrap()
            .add(&two)
            .unwrap();
        let error = two
            .apply_inputs(Scaled { factor: None }, &[&pending])
            .map(|_| ())
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Shape);
        assert!(!pending.value().is_ready());

        // A passing call evaluates the factor, not the other input.
        let source = Tensor::from_slice(&[1.0f32, 2.0])
            .unwrap()
            .add(&two)
            .unwrap();
        let out = source
            .apply_inputs(Scaled { factor: None }, &[&deferred_factor])
            .unwrap();
        assert!(deferred_factor.value().is_ready());
        assert!(!source.value().is_ready());
        assert_eq!(out.to_vec::<f32>().unwrap(), [6.0, 12.0]);
    });
}

#[test]
fn discovered_attributes_ride_with_the_recorded_node() {
    runtime().enter(|| {
        let leaf = Tensor::from_slice(&[1.0f32, 2.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let factor = Tensor::scalar(4.0f32).unwrap();
        let out = leaf
            .apply_inputs(Scaled { factor: None }, &[&factor])
            .unwrap();

        assert_eq!(out.to_vec::<f32>().unwrap(), [4.0, 8.0]);
        out.sum().unwrap().backward().unwrap();
        assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [4.0, 4.0]);
    });
}
