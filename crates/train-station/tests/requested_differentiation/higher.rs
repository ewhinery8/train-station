//! External authors reconnect two distinct saved-output ordinals through the public API.
use train_station::GradientOptions;
use train_station::gradtrack::HigherOrderVjp;

use super::{
    Arity, BuiltinCpuProvider, CPU_DEVICE, Differentiation, EffectSet, F32_DTYPE, FailureBehavior,
    InferredOutputs, InputGradient, Kernel, KernelCall, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec, Layout, Operation, OperationDomain, OperationIdentity,
    OperationKey, OperationSpec, OutputAlias, ProviderIdentity, Runtime, SaveRequirements, SaveSet,
    SavedOrigin, SavedValue, Tensor, TensorError, TensorSpec,
};

struct Pair;
impl Operation for Pair {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = (Tensor, Tensor);
    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
        Ok(InferredOutputs::two(
            TensorSpec::new(input.dtype, input.layout.clone(), input.device),
            TensorSpec::new(input.dtype, input.layout.clone(), input.device),
        ))
    }

    fn key(_: &()) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for Pair {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::all(2));
    const EDGES: SaveSet = SaveSet::all(1);
    const HIGHER_ORDER: bool = true;
    fn vjp(
        _: &(),
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let output = |ordinal| {
            saved
                .iter()
                .find(|save| save.origin() == SavedOrigin::output(ordinal))
                .unwrap()
                .tensor()
        };

        Ok(vec![cotangents[0].mul(&output(0)?)?.add(
            &cotangents[1].mul(&output(1)?.mul(&Tensor::scalar(2.0f32)?)?)?,
        )?])
    }

    fn vjp_graph(_: &(), request: HigherOrderVjp<'_>) -> Result<Vec<InputGradient>, TensorError> {
        request.map(|_| {
            let first = request.tensor(SavedOrigin::output(0))?;
            let second = request.tensor(SavedOrigin::output(1))?;
            request.cotangents()[0]
                .mul(&first)?
                .add(&request.cotangents()[1].mul(&second.mul(&Tensor::scalar(2.0f32)?)?)?)
        })
    }
}

struct PairKernel;
// SAFETY: supports admits only scalar packed F32 spans and exclusive matching outputs.
unsafe impl Kernel for PairKernel {
    type Attributes = ();
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.outputs.len() == 2
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.dtype == F32_DTYPE.identity()
                        && spec.device == CPU_DEVICE
                        && spec.shape().is_empty()
                        && spec.layout.byte_offset() == 0
                })
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        // SAFETY: supports proves one native scalar and two exclusive F32 outputs.
        unsafe {
            let value = call.inputs()[0].as_ptr().cast::<f32>().read();

            for (ordinal, output) in call.outputs().iter_mut().enumerate() {
                output
                    .as_mut_ptr()
                    .cast::<f32>()
                    .write((value * (ordinal + 1) as f32).exp());
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

fn runtime() -> Runtime {
    let identity = OperationIdentity {
        name: "external_output_pair",
        version: "1",
    };

    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<Pair>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentTotal,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh, OutputAlias::Fresh],
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "external_output_pair_cpu",
                    version: "1",
                },
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
                priority: 0,
            },
            PairKernel,
        )
        .unwrap();
    builder.register_differentiation::<Pair>().unwrap();
    builder.build().unwrap()
}

#[test]
fn public_output_saves_keep_distinct_ordinals_multiple_roots_and_history() {
    runtime().enter(|| {
        let x = Tensor::scalar(0.0f32).unwrap().requires_grad(true).unwrap();
        let (first, second) = x.apply(Pair).unwrap();

        for both in [false, true] {
            let mut roots = vec![&second];
            let mut seeds = vec![Tensor::scalar(3.0f32).unwrap()];
            if both {
                roots.insert(0, &first);
                seeds.insert(0, Tensor::scalar(2.0f32).unwrap());
            }

            let first = Tensor::gradients(
                &roots,
                &[&x],
                GradientOptions::new()
                    .with_seeds(seeds)
                    .with_create_graph(true),
            )
            .unwrap()
            .remove(0)
            .unwrap();
            assert_eq!(first.to_vec::<f32>().unwrap(), [if both { 8. } else { 6. }]);

            let second = Tensor::gradients(&[&first], &[&x], GradientOptions::default())
                .unwrap()
                .remove(0)
                .unwrap();
            assert_eq!(
                second.to_vec::<f32>().unwrap(),
                [if both { 14. } else { 12. }]
            );

            assert!(x.grad().is_none());
        }
    });
}
