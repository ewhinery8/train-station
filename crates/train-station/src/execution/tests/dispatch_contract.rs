//! Load-bearing extension, effect, and failure contracts.
use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use crate::execution::tests::dispatch_tests::{
    Echo, EchoBare, EchoKernel, EchoPair, EchoPanic, EchoTag, EchoTagged, REENTER, copy_f32,
    echo_runtime, kernel_spec, unary_spec,
};
use crate::kernel::{Kernel, KernelCall, KernelOutcome, KernelSignature};
use crate::operation::{
    Arity, EffectSet, InferredOutputs, Operation, OperationIdentity, OperationKey, OutputAlias,
    TensorSpec,
};
use crate::runtime::{CPU_DEVICE, ProviderIdentity};
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor, TensorError};

pub(in super::super) struct TaggedKernel;
// SAFETY: Echo checks the full f32 signature; copy initializes packed outputs
// before the typed attribute is used to update those initialized scalars.
unsafe impl Kernel for TaggedKernel {
    type Attributes = EchoTag;
    fn supports(&self, _attributes: &EchoTag, signature: KernelSignature<'_>) -> bool {
        EchoKernel::Copy.supports(&(), signature)
    }

    fn run(
        &self,
        attributes: &EchoTag,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        copy_f32(&mut call, 1);

        let output = &mut call.outputs()[0];
        for index in 0..output.spec().layout.numel() {
            // SAFETY: copy initialized each packed f32 in this exclusive allocation.
            unsafe {
                *output.as_mut_ptr().cast::<f32>().add(index) *= attributes.tag as f32;
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

#[derive(Clone)]
struct ContractAttributes {
    tag: u32,
    invalid_alias: bool,
}

struct Contract<const EFFECT: bool>(ContractAttributes);
impl<const EFFECT: bool> Operation for Contract<EFFECT> {
    type Attributes = ContractAttributes;
    type Output = Vec<Tensor>;
    fn attributes(&self) -> &Self::Attributes {
        &self.0
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if EFFECT {
            return Ok(InferredOutputs::empty());
        }

        let input = inputs[0];
        let layout = if attributes.invalid_alias {
            Layout::from_shape(&[input.layout.numel()], 4)?
        } else {
            input.layout.clone()
        };

        Ok(InferredOutputs::two(
            TensorSpec::new(input.dtype, layout, input.device),
            TensorSpec::new(
                input.dtype,
                Layout::from_shape(input.shape(), 4)?,
                input.device,
            ),
        ))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(
            attributes
                .tag
                .to_le_bytes()
                .into_iter()
                .chain([u8::from(attributes.invalid_alias)])
                .collect::<Vec<_>>(),
        ))
    }
}
thread_local! { static EFFECTS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) }; }
struct ContractKernel;
// SAFETY: aliases are read-only; the sole fresh output is a complete logical f32
// copy. Effect-only calls have no outputs and record exactly one ordered event.
unsafe impl Kernel for ContractKernel {
    type Attributes = ContractAttributes;
    fn supports(&self, _attributes: &Self::Attributes, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        inputs.len() == 1
            && inputs[0].dtype == F32_DTYPE.identity()
            && inputs[0].device == CPU_DEVICE
            && (outputs.is_empty()
                || (outputs.len() == 2
                    && outputs[0] == inputs[0]
                    && EchoKernel::Copy.supports(
                        &(),
                        KernelSignature {
                            inputs,
                            outputs: &outputs[1..],
                            numerics: signature.numerics,
                        },
                    )))
    }

    fn run(
        &self,
        attributes: &Self::Attributes,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if call.outputs().is_empty() {
            EFFECTS.with(|events| events.borrow_mut().push(attributes.tag));
        } else {
            assert_eq!(call.outputs()[0].alias_input(), Some(0));
            assert!(catch_unwind(AssertUnwindSafe(|| call.outputs()[0].as_mut_ptr())).is_err());

            let source = call.inputs()[0];
            let output = &mut call.outputs()[1];
            // SAFETY: eligibility verifies CPU f32 with a packed exclusive output.
            unsafe {
                crate::layout::copy_logical(
                    crate::layout::LogicalCopy {
                        source: source.as_ptr(),
                        destination: output.as_mut_ptr(),
                        width: 4,
                    },
                    source.spec().layout,
                    4,
                );
            }
        }

        if attributes.tag == u32::MAX {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "failure after writing output",
            ));
        }

        Ok(KernelOutcome::Ready)
    }
}

fn contract_runtime() -> Runtime {
    let mut builder = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin");

    let provider = ProviderIdentity::of::<ContractKernel>("1");
    let alias = OperationIdentity {
        name: "alias",
        version: "1",
    };
    let effect = OperationIdentity {
        name: "effect",
        version: "1",
    };

    let mut alias_spec = unary_spec(alias);
    alias_spec.aliases = &[OutputAlias::ViewOf { input: 0 }, OutputAlias::Fresh];
    builder
        .register_operation::<Contract<false>>(alias_spec)
        .expect("alias");

    let mut effect_spec = unary_spec(effect);
    effect_spec.effects = EffectSet::HOST_CALLBACK;
    effect_spec.aliases = &[];
    builder
        .register_operation::<Contract<true>>(effect_spec)
        .expect("effect");

    builder
        .register_kernel(kernel_spec(alias, "alias", provider), ContractKernel)
        .expect("kernel");
    builder
        .register_kernel(kernel_spec(effect, "effect", provider), ContractKernel)
        .expect("kernel");

    builder.build().expect("freeze")
}

#[test]
fn plan_aliases_rebind_current_initialized_mapping() {
    let runtime = contract_runtime();
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
        let outputs = input
            .apply(Contract::<false>(ContractAttributes {
                tag: 0,
                invalid_alias: false,
            }))
            .unwrap();

        let artifact = outputs[0].executable().unwrap();
        drop(outputs);
        drop(input);

        let fresh = Tensor::from_slice(&[7.0f32, 11.0]).unwrap();
        let outputs = artifact.run(&runtime, &[&fresh]).unwrap();
        let source = crate::execution::Value::realize(fresh.value()).unwrap();
        let alias = crate::execution::Value::realize(outputs[0].value()).unwrap();

        assert_eq!(source.as_ptr(), alias.as_ptr());
        assert_eq!(outputs[1].to_vec::<f32>().unwrap(), [7.0, 11.0]);
        assert_eq!(outputs[0].to_vec::<f32>().unwrap(), [7.0, 11.0]);
    });
}

#[test]
fn aliases_share_initialized_mapping_and_effects_run_in_call_order() {
    contract_runtime().enter(|| {
        let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])
            .unwrap()
            .reshape(&[2, 2])
            .unwrap()
            .transpose(0, 1)
            .unwrap();

        let outputs = input
            .apply(Contract::<false>(ContractAttributes {
                tag: 0,
                invalid_alias: false,
            }))
            .unwrap();

        let input_lease = crate::execution::Value::realize(input.value()).unwrap();
        let alias_lease = crate::execution::Value::realize(outputs[0].value()).unwrap();

        assert_eq!(alias_lease.as_ptr(), input_lease.as_ptr());
        assert_eq!(outputs[0].to_vec::<f32>().unwrap(), [1., 3., 2., 4.]);
        assert_eq!(outputs[1].to_vec::<f32>().unwrap(), [1., 3., 2., 4.]);
        assert!(
            input
                .apply(Contract::<false>(ContractAttributes {
                    tag: 0,
                    invalid_alias: true
                }))
                .is_err()
        );

        EFFECTS.with(|events| events.borrow_mut().clear());
        for tag in [2, 1] {
            assert!(
                input
                    .apply(Contract::<true>(ContractAttributes {
                        tag,
                        invalid_alias: false
                    }))
                    .unwrap()
                    .is_empty()
            );
        }

        EFFECTS.with(|events| assert_eq!(*events.borrow(), [2, 1]));
    });
}

#[test]
fn panic_and_missing_kernel_release_waiting_consumers() {
    echo_runtime().enter(|| {
        for panic in [false, true] {
            let input = Tensor::from_slice(&[1.0f32]).unwrap();
            let seed = Rc::downgrade(input.value());
            let failing = if panic {
                input.apply(EchoPanic).unwrap()
            } else {
                input.apply(EchoBare).unwrap()
            };

            let (left, right) = failing.apply(EchoPair).unwrap();
            let consumer = left.apply(Echo).unwrap();
            drop((input, failing, left));

            let result = catch_unwind(AssertUnwindSafe(|| consumer.eval().map(|_| ())));

            if panic {
                assert!(result.is_err());
            } else {
                assert!(result.unwrap().is_err());
            }

            assert!(seed.upgrade().is_none());
            assert!(consumer.eval().is_err());
            assert!(right.eval().is_err());
        }
    });
}

#[test]
fn descriptors_reject_wrong_attributes_and_ambiguous_types() {
    let mut builder = Runtime::builder();
    let identity = OperationIdentity {
        name: "tagged",
        version: "1",
    };

    builder
        .register_operation::<EchoTagged>(unary_spec(identity))
        .unwrap();

    let provider = ProviderIdentity::of::<TaggedKernel>("1");
    assert!(
        builder
            .register_kernel(kernel_spec(identity, "wrong", provider), EchoKernel::Copy)
            .is_err()
    );

    let other = OperationIdentity {
        name: "different",
        version: "1",
    };

    assert!(
        builder
            .register_operation::<EchoTagged>(unary_spec(other))
            .is_err()
    );

    let runtime = builder.build().unwrap();
    let descriptor = runtime.catalog().lookup_operation(identity).unwrap();

    assert_eq!(
        descriptor.infer(&(), &[]).unwrap_err().kind(),
        ErrorKind::Catalog
    );
    assert_eq!(descriptor.key(&()).unwrap_err().kind(), ErrorKind::Catalog);
    assert_eq!(
        descriptor.key(&EchoTag { tag: 7 }).unwrap(),
        Some(OperationKey::new(7u32.to_le_bytes()))
    );
    assert!(crate::operation::RankConstraint::Any.permits(usize::from(u16::MAX) + 1));
    assert!(Arity::AtLeast(1).permits(usize::from(u16::MAX) + 1));
    REENTER.with(|slot| assert!(slot.borrow().is_none()));
}

#[test]
fn kernel_error_discards_partial_outputs_and_releases_inputs() {
    let runtime = contract_runtime();
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
        let weak = Rc::downgrade(input.value());

        let outputs = input
            .apply(Contract::<false>(ContractAttributes {
                tag: u32::MAX,
                invalid_alias: false,
            }))
            .unwrap();

        drop(input);
        let returned = runtime.pool().return_count();

        assert!(outputs[1].eval().is_err());
        assert!(outputs[0].eval().is_err());
        assert!(weak.upgrade().is_none());
        assert_eq!(runtime.pool().return_count(), returned + 2);
    });
}
