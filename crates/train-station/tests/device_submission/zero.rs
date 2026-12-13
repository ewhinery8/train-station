//! Missing sibling and empty view cotangents ignore the runtime's default placement.

use std::sync::Arc;

use train_station::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{CPU_DEVICE, CpuExecutionOptions, CpuThreading, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{
    BackwardOptions, BuiltinCpuProvider, DeviceInstance, F32_DTYPE, GradientOptions, Runtime,
    SliceRange, Tensor, TensorError, TensorOptions,
};

use super::support::{FOREIGN, Fake, State};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Pair((DeviceInstance, usize));

impl Operation for Pair {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = (DeviceInstance, usize);
    type Output = (Tensor, Tensor);

    fn attributes(&self) -> &Self::Attributes {
        &self.0
    }

    fn infer(
        _: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
        Ok(InferredOutputs::two(
            TensorSpec::new(input.dtype, input.layout.clone(), input.device),
            TensorSpec::new(input.dtype, input.layout.clone(), input.device),
        ))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([attributes.1 as u8]))
    }
}

impl Differentiation for Pair {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(2));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        &(cpu, active): &Self::Attributes,
        _: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let live = &cotangents[active];
        let missing = &cotangents[1 - active];

        assert_eq!(missing.device(), live.device());
        assert_eq!(missing.dtype(), live.dtype());
        assert_eq!(missing.shape(), live.shape());
        assert!(
            missing
                .to_vec::<f32>()?
                .iter()
                .all(|value| value.to_bits() == 0)
        );

        // The mock has no arithmetic kernel. Sum on CPU explicitly, then return to the operand.
        Ok(vec![
            cotangents[0]
                .to_device(&cpu)?
                .add(&cotangents[1].to_device(&cpu)?)?
                .to_device(live.device())?,
        ])
    }
}

struct PairKernel;

// SAFETY: both outputs are declared read-only aliases. This body never reads or writes storage.
unsafe impl Kernel for PairKernel {
    type Attributes = (DeviceInstance, usize);
    const CPU_ONLY: bool = false;

    fn supports(&self, _: &Self::Attributes, signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.outputs.len() == 2
            && signature.inputs[0].dtype == F32_DTYPE.identity()
            && (signature.inputs[0].device == CPU_DEVICE || signature.inputs[0].device == FOREIGN)
    }

    fn run(&self, _: &Self::Attributes, _: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        Ok(KernelOutcome::Ready)
    }
}

fn runtime(foreign_default: bool) -> (Runtime, DeviceInstance) {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();

    let device = builder
        .register_device_backend(FOREIGN, Fake(Arc::new(State::default())))
        .unwrap();

    let identity = OperationIdentity {
        name: "zero-cotangent-pair",
        version: "1",
    };

    builder
        .register_operation::<Pair>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            input_arity: Arity::Exact(1),
            failure: FailureBehavior::ContentTotal,
            aliases: &[
                OutputAlias::ViewOf { input: 0 },
                OutputAlias::ViewOf { input: 0 },
            ],
            effects: EffectSet::PURE,
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "zero-cotangent-pair",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<PairKernel>("1"),
            },
            PairKernel,
        )
        .unwrap();
    builder.register_differentiation::<Pair>().unwrap();

    let runtime = if foreign_default {
        builder.default_device(device)
    } else {
        builder
    }
    .build()
    .unwrap();

    (runtime, device)
}

#[test]
fn zero_cotangents_follow_the_original_device() {
    for foreign_default in [false, true] {
        let (runtime, foreign) = runtime(foreign_default);
        let cpu = *runtime.cpu_device().unwrap();
        let operand = if foreign_default { cpu } else { foreign };
        runtime.enter(|| {
            let options = TensorOptions::new(&F32_DTYPE).with_device(operand);

            for active in 0..2 {
                let input = Tensor::ones_with(&[2], options)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let pair = input.apply(Pair((cpu, active))).unwrap();
                let (output, sibling) = if active == 0 { pair } else { (pair.1, pair.0) };
                drop(sibling);
                check_gradients(&output, &input, &[1.0, 1.0]);
            }

            for shape in [&[2][..], &[2, 0][..]] {
                let input = Tensor::ones_with(shape, options)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let output = input.slice(0, SliceRange::new(0, 0)).unwrap();
                check_gradients(&output, &input, &vec![0.0; input.numel()]);
            }

            let input = Tensor::ones_with(&[1], options)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let output = input.expand(&[0]).unwrap();
            check_gradients(&output, &input, &[0.0]);

            if foreign_default {
                check_unused_worker_gradient(cpu);
            }
        });
    }
}

fn check_gradients(output: &Tensor, input: &Tensor, expected: &[f32]) {
    let seed = output.ones_like().unwrap();
    let functional = || {
        let before = input
            .grad()
            .map(|gradient| gradient.to_vec::<f32>().unwrap());

        let gradients = Tensor::gradients(
            &[output],
            &[input],
            GradientOptions::new().with_seeds(vec![seed.clone()]),
        )
        .unwrap();

        assert_gradient(gradients[0].as_ref().unwrap(), input, expected);
        assert_eq!(
            input
                .grad()
                .map(|gradient| gradient.to_vec::<f32>().unwrap()),
            before
        );
    };

    functional();
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(seed.clone())
                .with_retain(true),
        )
        .unwrap();
    assert_gradient(&input.grad().unwrap(), input, expected);
    functional();
}

fn check_unused_worker_gradient(cpu: DeviceInstance) {
    let options = TensorOptions::new(&F32_DTYPE).with_device(cpu);
    let used = Tensor::ones_with(&[2], options)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let unused = Tensor::ones_with(&[2], options)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let (work, receipt) = Tensor::gradient_work(&[&used, &unused]).unwrap();
    let batch = work.run(|inputs| inputs[0].sum()).unwrap();
    receipt.backward(batch).unwrap();

    assert_gradient(&used.grad().unwrap(), &used, &[1.0, 1.0]);
    assert_gradient(&unused.grad().unwrap(), &unused, &[0.0, 0.0]);
}

fn assert_gradient(gradient: &Tensor, input: &Tensor, expected: &[f32]) {
    assert_eq!(gradient.shape(), input.shape());
    assert_eq!(gradient.dtype(), input.dtype());
    assert_eq!(gradient.device(), input.device());
    assert_eq!(gradient.to_vec::<f32>().unwrap(), expected);
}
