//! `apply` and `apply_inputs` with a registered custom operation: admission order, recording
//! with and without a derivative declaration, effects of mode and failure state.
use train_station::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use train_station::kernel::{
    DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use train_station::runtime::{CPU_DEVICE, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, Runtime};

use crate::common::*;

const TRIPLE: OperationIdentity = OperationIdentity {
    name: "triple",
    version: "1.0.0",
};

/// Multiplies every element by three; registered for ranks one and two only.
struct Triple;

impl Operation for Triple {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &Self::Attributes {
        &()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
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

impl Differentiation for Triple {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        _attributes: &Self::Attributes,
        _saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        Ok(vec![cotangents[0].mul(&Tensor::scalar(3.0f32)?)?])
    }
}

/// An operation type that no catalog registers.
struct Stray;

impl Operation for Stray {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &Self::Attributes {
        &()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            input.layout_ref().clone(),
            input.device,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        None
    }
}

struct TripleKernel;

// SAFETY: `supports` admits only packed, aligned F32 input and output of equal length; every
// output element is written from an initialized input element and no allocation aliases.
unsafe impl Kernel for TripleKernel {
    type Attributes = ();

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.dtype == F32_DTYPE.identity()
                        && spec.device == CPU_DEVICE
                        && spec.layout.is_contiguous()
                        && spec.layout.byte_offset() == 0
                        && spec.layout.element_stride() == 4
                        && spec.layout.numel() == signature.inputs[0].layout.numel()
                })
    }

    fn run(
        &self,
        _attributes: &(),
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let input = call.inputs()[0];
        for index in 0..input.spec().layout.numel() {
            // SAFETY: `supports` established packed aligned F32 spans; the output is exclusive.
            unsafe {
                let value = input.as_ptr().cast::<f32>().add(index).read();
                call.outputs()[0]
                    .as_mut_ptr()
                    .cast::<f32>()
                    .add(index)
                    .write(value * 3.0);
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

fn runtime(differentiate: bool) -> Runtime {
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<Triple>(OperationSpec {
            identity: TRIPLE,
            domain: OperationDomain {
                ranks: RankConstraint::Inclusive { min: 1, max: 2 },
                ..OperationDomain::ANY
            },
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: TRIPLE,
                identity: KernelIdentity {
                    name: "triple_cpu",
                    version: "1.0.0",
                },
                priority: DEFAULT_KERNEL_PRIORITY,
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            TripleKernel,
        )
        .unwrap();

    if differentiate {
        builder.register_differentiation::<Triple>().unwrap();
    }

    builder.build().unwrap()
}

#[test]
fn a_registered_operation_defers_and_matches_its_values_for_ready_and_deferred_inputs() {
    runtime(true).enter(|| {
        let ready = plain(&[1.0, 2.0]);
        let deferred = ready.add(&plain(&[1.0, 1.0])).unwrap();
        let chained = deferred.apply(Triple).unwrap().apply(Triple).unwrap();

        assert_eq!(values(&ready.apply(Triple).unwrap()), [3.0, 6.0]);
        assert_eq!(values(&chained), [18.0, 27.0]);
        assert_eq!(values(&ready), [1.0, 2.0]);

        let matrix = base(&[2, 3], &F32_DTYPE);
        assert_eq!(
            values(&matrix.apply(Triple).unwrap()),
            values(&matrix)
                .iter()
                .map(|value| value * 3.0)
                .collect::<Vec<_>>()
        );
    });
}

#[test]
fn a_kernel_that_declines_a_layout_fails_at_realization_not_at_application() {
    runtime(true).enter(|| {
        let matrix = base(&[3, 4], &F32_DTYPE);
        let transposed = matrix.transpose(0, 1).unwrap();
        let window = matrix.narrow(0, 1, 2).unwrap();
        let broadcast = plain(&[1.0, 2.0]).expand(&[3, 2]).unwrap();

        for view in [&transposed, &window, &broadcast] {
            // The operation admits the input; only the kernel selection at run time declines.
            let tripled = view.apply(Triple).unwrap();
            assert_eq!(tripled.shape(), view.shape());
            assert_eq!(kind(tripled.to_vec::<f32>()), ErrorKind::Catalog);
            assert_eq!(kind(tripled.to_vec::<f32>()), ErrorKind::Catalog);

            // A compact copy (offset zero, packed) of the same logical values is eligible and exact.
            let packed = view.compact().unwrap().apply(Triple).unwrap();
            let want: Vec<f32> = values(view).iter().map(|value| value * 3.0).collect();
            assert_eq!(values(&packed), want);
        }
    });
}

#[test]
fn an_empty_input_applies_to_an_empty_output() {
    runtime(true).enter(|| {
        let none = Tensor::zeros(&[0, 3]).unwrap().apply(Triple).unwrap();

        assert_eq!(none.shape(), [0, 3]);
        assert!(values(&none).is_empty());
    });
}

#[test]
fn the_registered_domain_refuses_before_any_work_and_changes_nothing() {
    runtime(true).enter(|| {
        let scalar = Tensor::scalar(1.0f32).unwrap();
        let cube = Tensor::ones(&[1, 1, 1]).unwrap();
        for outside in [&scalar, &cube] {
            assert_eq!(kind(outside.apply(Triple)), ErrorKind::Shape);
        }

        let first = plain(&[1.0]);
        assert_eq!(
            kind(first.apply_inputs(Triple, &[&first])),
            ErrorKind::Catalog
        );
        assert_eq!(values(&first), [1.0]);
        assert_eq!(values(&first.apply(Triple).unwrap()), [3.0]);
    });
}

#[test]
fn an_unregistered_operation_and_mixed_owners_are_refused() {
    let owner = runtime(true);
    let other = owner.fork();
    let local = owner.enter(|| plain(&[1.0, 2.0]));
    let foreign = other.enter(|| plain(&[1.0, 2.0]));

    owner.enter(|| {
        assert_eq!(kind(local.apply(Stray)), ErrorKind::Catalog);
        assert_eq!(
            kind(local.apply_inputs(Triple, &[&foreign])),
            ErrorKind::Execution
        );
        assert_eq!(
            kind(foreign.apply_inputs(Triple, &[&local])),
            ErrorKind::Execution
        );
        assert_eq!(values(&local.apply(Triple).unwrap()), [3.0, 6.0]);
    });

    let missing = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    missing.enter(|| {
        assert_eq!(kind(plain(&[1.0]).apply(Triple)), ErrorKind::Catalog);
    });
}

#[test]
fn a_declared_derivative_records_and_scales_the_seed() {
    runtime(true).enter(|| {
        let leaf = plain(&[1.0, 2.0]).requires_grad(true).unwrap();
        let output = leaf.apply(Triple).unwrap();
        let loss = output.mul(&plain(&[2.0, 5.0])).unwrap().sum().unwrap();
        loss.backward().unwrap();

        assert_eq!(values(&leaf.grad().unwrap()), [6.0, 15.0]);

        // An untracked operand records nothing, so it has no gradient to publish.
        let untracked = plain(&[1.0]);
        assert!(
            untracked
                .apply(Triple)
                .unwrap()
                .sum()
                .unwrap()
                .backward()
                .is_err()
        );
        assert!(untracked.grad().is_none());
    });
}

#[test]
fn no_grad_and_detach_skip_recording_even_without_a_derivative_declaration() {
    runtime(false).enter(|| {
        let leaf = plain(&[1.0, 2.0]).requires_grad(true).unwrap();

        // Recording a tracked input needs a declaration; nothing is built when it refuses.
        assert_eq!(kind(leaf.apply(Triple)), ErrorKind::Gradient);
        assert_eq!(values(&leaf), [1.0, 2.0]);

        let guarded = {
            let _guard = no_grad();
            leaf.apply(Triple).unwrap()
        };
        assert_eq!(values(&guarded), [3.0, 6.0]);
        assert_eq!(kind(guarded.sum().unwrap().backward()), ErrorKind::Gradient);

        let detached = leaf.detach().apply(Triple).unwrap();
        assert_eq!(values(&detached), [3.0, 6.0]);
        assert_eq!(
            kind(detached.sum().unwrap().backward()),
            ErrorKind::Gradient
        );
        assert!(leaf.grad().is_none());

        // An untracked input needs no declaration.
        assert_eq!(values(&plain(&[2.0]).apply(Triple).unwrap()), [6.0]);
    });
}

#[test]
fn a_declared_derivative_is_ignored_under_no_grad_and_for_detached_inputs() {
    runtime(true).enter(|| {
        let leaf = plain(&[1.0, 2.0]).requires_grad(true).unwrap();
        let guarded = {
            let _guard = no_grad();
            leaf.apply(Triple).unwrap()
        };
        assert_eq!(kind(guarded.sum().unwrap().backward()), ErrorKind::Gradient);
        assert!(leaf.grad().is_none());

        let detached = leaf.detach().apply(Triple).unwrap();
        assert_eq!(
            kind(detached.sum().unwrap().backward()),
            ErrorKind::Gradient
        );

        // A later recorded use still reaches the leaf.
        leaf.apply(Triple)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(values(&leaf.grad().unwrap()), [3.0, 3.0]);
    });
}
