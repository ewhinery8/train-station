//! Derivative extension boundaries and independent multi-output slots.

use super::super::{BackwardOptions, Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use crate::runtime::ProviderIdentity;
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, Runtime, Tensor, TensorError};

struct Pair(f32);
impl Operation for Pair {
    type Attributes = f32;
    type Output = (Tensor, Tensor);
    fn attributes(&self) -> &f32 {
        &self.0
    }

    fn infer(_: &f32, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
        let layout = input.layout.clone();
        Ok(InferredOutputs::two(
            TensorSpec::new(input.dtype, layout.clone(), input.device),
            TensorSpec::new(input.dtype, layout, input.device),
        ))
    }

    fn key(_: &f32) -> Option<OperationKey> {
        None
    }
}

impl Differentiation for Pair {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(2));
    const EDGES: SaveSet = SaveSet::all(1);
    fn vjp(
        factor: &f32,
        _: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        if *factor == -3. {
            panic!("planted owner VJP panic");
        }

        if *factor == -1. {
            return Ok(vec![]);
        }

        if *factor == -2. {
            return Ok(vec![Tensor::zeros(&[3])?]);
        }

        Ok(vec![
            cotangents[0].add(&cotangents[1].mul(&Tensor::scalar(*factor)?)?)?,
        ])
    }
}

struct PairKernel;
// SAFETY: eligibility requires a packed native F32 input and same-shaped packed
// outputs. Each exclusive output is fully initialized without input aliasing.
unsafe impl Kernel for PairKernel {
    type Attributes = f32;
    fn supports(&self, _: &f32, signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.outputs.len() == 2
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.dtype == crate::F32_DTYPE.identity()
                        && spec.device == crate::runtime::CPU_DEVICE
                        && spec.layout.is_contiguous()
                        && spec.layout.byte_offset() == 0
                        && spec.layout.element_stride() == 4
                        && spec.shape() == signature.inputs[0].shape()
                })
    }

    fn run(&self, factor: &f32, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let input = call.inputs()[0];

        for (ordinal, output) in call.outputs().iter_mut().enumerate() {
            for index in 0..input.spec().layout.numel() {
                // SAFETY: supports checked packed aligned F32 spans; output is exclusive.
                unsafe {
                    output.as_mut_ptr().cast::<f32>().add(index).write(
                        input.as_ptr().cast::<f32>().add(index).read()
                            * if ordinal == 0 { 1. } else { *factor },
                    );
                }
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

fn runtime(differentiate: bool) -> Runtime {
    let identity = OperationIdentity {
        name: "gradient_pair",
        version: "1",
    };

    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<Pair>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh, OutputAlias::Fresh],
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "gradient_pair_cpu",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            PairKernel,
        )
        .unwrap();

    if differentiate {
        builder.register_differentiation::<Pair>().unwrap();
    }

    builder.build().unwrap()
}

#[test]
fn attributes_unused_outputs_and_retained_ordinals() {
    let owner = runtime(true);
    owner.enter(|| {
        let leaf = Tensor::from_slice(&[2f32, 3.])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let (first, second) = leaf.apply(Pair(3.)).unwrap();
        first.retain_grad().unwrap();
        second.retain_grad().unwrap();
        let seed = Tensor::from_slice(&[2f32, 4.]).unwrap();

        // Entering another runtime must not move derivative-created tensors there.
        owner
            .fork()
            .enter(|| {
                second.backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: true,
                })
            })
            .unwrap();

        assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [6., 12.]);
        assert_eq!(first.grad().unwrap().to_vec::<f32>().unwrap(), [0., 0.]);
        assert_eq!(second.grad().unwrap().to_vec::<f32>().unwrap(), [2., 4.]);

        first.zero_grad().unwrap();
        assert!(first.grad().is_none());
        assert!(second.grad().is_some());

        first
            .add(&second)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [10., 16.]);
        assert_eq!(first.grad().unwrap().to_vec::<f32>().unwrap(), [1., 1.]);
        assert_eq!(second.grad().unwrap().to_vec::<f32>().unwrap(), [3., 5.]);
    });
}

#[test]
fn malformed_derivatives_publish_no_slots() {
    runtime(true).enter(|| {
        for factor in [-1., -2.] {
            let leaf = Tensor::from_slice(&[2f32, 3.])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let (_, second) = leaf.apply(Pair(factor)).unwrap();

            assert_eq!(
                second.sum().unwrap().backward().unwrap_err().kind(),
                crate::ErrorKind::Gradient
            );
            assert!(leaf.grad().is_none());
        }
    });

    runtime(false).enter(|| {
        let leaf = Tensor::scalar(1f32).unwrap().requires_grad(true).unwrap();
        assert!(
            matches!(leaf.apply(Pair(1.)), Err(error) if error.kind() == crate::ErrorKind::Gradient)
        );
    });
}

#[test]
fn worker_merge_preserves_multi_output_ordinals_and_runs_shared_node_once() {
    runtime(true).enter(|| {
        let leaf = Tensor::from_slice(&[2f32, 3.])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let (first, second) = leaf.apply(Pair(3.)).unwrap();
        first.retain_grad().unwrap();
        second.retain_grad().unwrap();

        let (work, receipt) = Tensor::gradient_work(&[&second, &first, &second]).unwrap();
        let batch = work
            .run(|inputs| inputs[0].add(&inputs[1])?.add(&inputs[2])?.sum())
            .unwrap();

        receipt.backward(batch).unwrap();

        assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [7., 7.]);
        assert_eq!(first.grad().unwrap().to_vec::<f32>().unwrap(), [1., 1.]);
        assert_eq!(second.grad().unwrap().to_vec::<f32>().unwrap(), [2., 2.]);
    });
}

#[test]
fn worker_merge_late_malformed_vjp_preserves_all_published_slots() {
    runtime(true).enter(|| {
        for factor in [-1., -2.] {
            let leaf = Tensor::from_slice(&[2f32, 3.])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let retained = leaf.square().unwrap();
            retained.retain_grad().unwrap();

            retained
                .sum()
                .unwrap()
                .backward_with(BackwardOptions {
                    seed: None,
                    retain: true,
                })
                .unwrap();

            let prior_leaf = leaf.grad().unwrap().to_vec::<f32>().unwrap();
            let prior_retained = retained.grad().unwrap().to_vec::<f32>().unwrap();

            let (bad, _) = leaf.apply(Pair(factor)).unwrap();
            let (work, receipt) = Tensor::gradient_work(&[&retained, &bad, &leaf]).unwrap();
            let batch = work
                .run(|inputs| inputs[0].add(&inputs[1])?.add(&inputs[2])?.sum())
                .unwrap();

            assert!(receipt.backward(batch).is_err());
            assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), prior_leaf);
            assert_eq!(
                retained.grad().unwrap().to_vec::<f32>().unwrap(),
                prior_retained
            );
        }
    });
}

#[test]
fn worker_merge_owner_vjp_panic_is_transactional_and_releases_air_brake() {
    runtime(true).enter(|| {
        let leaf = Tensor::scalar(2f32).unwrap().requires_grad(true).unwrap();
        leaf.backward().unwrap();

        let (bad, _) = leaf.apply(Pair(-3.)).unwrap();
        let (work, receipt) = Tensor::gradient_work(&[&leaf, &bad]).unwrap();
        let batch = work.run(|inputs| inputs[0].add(&inputs[1])).unwrap();

        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| receipt.backward(batch)))
                .is_err()
        );

        assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [1.]);

        leaf.backward().unwrap();
        assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [2.]);
    });
}
