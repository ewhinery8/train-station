//! A VJP's placement follows its tracked input ordinal, including metadata-only saves.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use train_station::gradtrack::{
    Differentiation, HigherOrderVjp, InputGradient, RequestedDifferentiation, RequestedInputs,
    RequestedVjp, SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedValue,
};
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
    BackwardOptions, BuiltinCpuProvider, DeviceInstance, ErrorKind, F32_DTYPE, GradientOptions,
    Runtime, RuntimeBuilder, Tensor, TensorError,
};

use super::support::{FOREIGN, Fake, State};

#[derive(Clone, Debug)]
struct Controlled<const SELECTIVE: bool>((DeviceInstance, Arc<AtomicBool>));

impl<const SELECTIVE: bool> Operation for Controlled<SELECTIVE> {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = (DeviceInstance, Arc<AtomicBool>);
    type Output = Tensor;

    fn attributes(&self) -> &Self::Attributes {
        &self.0
    }

    fn infer(
        _: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs[1];
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            input.layout.clone(),
            input.device,
        )))
    }

    fn key(_: &Self::Attributes) -> Option<OperationKey> {
        None
    }
}

impl<const SELECTIVE: bool> Differentiation for Controlled<SELECTIVE> {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<Self::Attributes>> = if SELECTIVE {
        Some(RequestedDifferentiation {
            save: save_nothing,
            vjp: requested,
        })
    } else {
        None
    };
    const HIGHER_ORDER: bool = true;

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        assert_eq!(saved[1].origin(), SavedOrigin::input(1));
        assert_eq!(saved[1].tensor().err().unwrap().kind(), ErrorKind::Gradient);

        Ok(vec![
            cotangents[0].clone(),
            contribution(attributes, &cotangents[0])?,
        ])
    }

    fn vjp_graph(
        attributes: &Self::Attributes,
        request: HigherOrderVjp<'_>,
    ) -> Result<Vec<InputGradient>, TensorError> {
        request.map(|ordinal| {
            assert_eq!(ordinal, 1);
            contribution(attributes, &request.cotangents()[0])
        })
    }
}

fn save_nothing(
    _: &(DeviceInstance, Arc<AtomicBool>),
    _: RequestedInputs<'_>,
    _: SavedOrigin,
) -> SaveKind {
    SaveKind::None
}

fn requested(
    attributes: &(DeviceInstance, Arc<AtomicBool>),
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    assert_eq!(request.demand().ordinals().collect::<Vec<_>>(), [1]);
    let saved = request.saved(SavedOrigin::input(1)).unwrap();
    assert_eq!(saved.tensor().err().unwrap().kind(), ErrorKind::Gradient);

    Ok(vec![InputGradient {
        input_ordinal: 1,
        gradient: contribution(attributes, &request.cotangents()[0])?,
    }])
}

fn contribution(
    (wrong_device, invalid): &(DeviceInstance, Arc<AtomicBool>),
    seed: &Tensor,
) -> Result<Tensor, TensorError> {
    if invalid.load(Ordering::Relaxed) {
        seed.to_device(wrong_device)
    } else {
        Ok(seed.clone())
    }
}

struct AliasKernel;

// SAFETY: the output is a declared read-only alias of input 1; no storage is accessed.
unsafe impl Kernel for AliasKernel {
    type Attributes = (DeviceInstance, Arc<AtomicBool>);

    fn supports(&self, _: &Self::Attributes, signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 2
            && signature.outputs.len() == 1
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| spec.device == CPU_DEVICE && spec.dtype == F32_DTYPE.identity())
    }

    fn run(&self, _: &Self::Attributes, _: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        Ok(KernelOutcome::Ready)
    }
}

fn install<const SELECTIVE: bool>(builder: &mut RuntimeBuilder) {
    let identity = OperationIdentity {
        name: if SELECTIVE {
            "requested-placement-control"
        } else {
            "legacy-placement-control"
        },
        version: "1",
    };

    builder
        .register_operation::<Controlled<SELECTIVE>>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            input_arity: Arity::Exact(2),
            failure: FailureBehavior::ContentTotal,
            aliases: &[OutputAlias::ViewOf { input: 1 }],
            effects: EffectSet::PURE,
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: identity.name,
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<AliasKernel>("1"),
            },
            AliasKernel,
        )
        .unwrap();

    builder
        .register_differentiation::<Controlled<SELECTIVE>>()
        .unwrap();
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Route {
    Backward,
    Functional,
    HigherOrder,
}

fn run(output: &Tensor, input: &Tensor, route: Route) -> Result<(), TensorError> {
    let seed = output.ones_like()?;

    match route {
        Route::Backward => {
            output.backward_with(BackwardOptions::new().with_seed(seed).with_retain(true))
        }
        Route::Functional | Route::HigherOrder => {
            let parts = Tensor::gradients(
                &[output],
                &[input],
                GradientOptions::new()
                    .with_seeds(vec![seed])
                    .with_create_graph(route == Route::HigherOrder),
            )?;

            let gradient = parts[0].as_ref().unwrap();
            assert_eq!(gradient.device(), input.device());
            assert_eq!(gradient.dtype(), input.dtype());
            assert_eq!(gradient.shape(), input.shape());
            assert_eq!(gradient.to_vec::<f32>()?, [1.0, 1.0]);
            Ok(())
        }
    }
}

fn slots(tensors: &[&Tensor]) -> Vec<Option<Vec<f32>>> {
    tensors
        .iter()
        .map(|tensor| {
            tensor.grad().map(|gradient| {
                assert_eq!(gradient.device(), tensor.device());
                gradient.to_vec::<f32>().unwrap()
            })
        })
        .collect()
}

fn check_routes<const SELECTIVE: bool>(wrong_device: DeviceInstance, retained: bool) {
    let invalid = Arc::new(AtomicBool::new(true));
    let leaf = Tensor::from_slice(&[2.0f32, -3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let input = if retained {
        leaf.unsqueeze(0).unwrap()
    } else {
        leaf.clone()
    };
    input.retain_grad().unwrap();
    let untracked = input.detach();

    let output = untracked
        .apply_inputs(
            Controlled::<SELECTIVE>((wrong_device, Arc::clone(&invalid))),
            &[&input],
        )
        .unwrap();
    output.retain_grad().unwrap();

    for populated in [false, true] {
        let before = slots(&[&leaf, &input, &output]);

        if populated {
            assert!(before.iter().all(Option::is_some));
        } else {
            assert!(before.iter().all(Option::is_none));
        }

        for route in [Route::Backward, Route::Functional, Route::HigherOrder] {
            invalid.store(true, Ordering::Relaxed);
            assert_eq!(
                run(&output, &leaf, route).unwrap_err().kind(),
                ErrorKind::Gradient,
                "selective={SELECTIVE}, retained={retained}, populated={populated}, route={route:?}"
            );
            assert_eq!(slots(&[&leaf, &input, &output]), before);

            invalid.store(false, Ordering::Relaxed);
            if route != Route::Backward {
                run(&output, &leaf, route).unwrap();
                assert_eq!(slots(&[&leaf, &input, &output]), before);
            }
        }

        run(&output, &leaf, Route::Backward).unwrap();
        let expected = if populated { 2.0 } else { 1.0 };
        assert_eq!(
            slots(&[&leaf, &input, &output]),
            vec![Some(vec![expected; 2]); 3]
        );
    }
}

#[test]
fn vjp_contribution_checks_original_input_placement() {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();

    let foreign = builder
        .register_device_backend(FOREIGN, Fake(Arc::new(State::default())))
        .unwrap();

    install::<false>(&mut builder);
    install::<true>(&mut builder);

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        for retained in [false, true] {
            check_routes::<false>(foreign, retained);
            check_routes::<true>(foreign, retained);
        }

        let source = Tensor::from_slice(&[2.0f32, -3.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = source.to_device(&foreign).unwrap();
        let seed = Tensor::from_slice(&[0.25f32, -0.75])
            .unwrap()
            .to_device(&foreign)
            .unwrap();

        let parts = Tensor::gradients(
            &[&output],
            &[&source],
            GradientOptions::new().with_seeds(vec![seed.clone()]),
        )
        .unwrap();
        let functional = parts[0].as_ref().unwrap();
        assert_eq!(functional.device(), source.device());
        assert_eq!(functional.to_vec::<f32>().unwrap(), [0.25, -0.75]);
        assert!(source.grad().is_none());

        output
            .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .unwrap();

        let published = source.grad().unwrap();
        assert_eq!(published.device(), source.device());
        assert_eq!(published.to_vec::<f32>().unwrap(), [0.25, -0.75]);
    });
}
