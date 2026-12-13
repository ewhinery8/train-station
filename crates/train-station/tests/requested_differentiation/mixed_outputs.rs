//! Mixed output dtypes keep their public ordinals in saves and cotangents.

use train_station::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue,
};
use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{CPU_DEVICE, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{
    BackwardOptions, BuiltinCpuProvider, ErrorKind, F32_DTYPE, GradientOptions, I64_DTYPE, Runtime,
    Tensor, TensorError,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct MixedOutputs<const REQUESTED: bool>;

impl<const REQUESTED: bool> Operation for MixedOutputs<REQUESTED> {
    type Attributes = ();
    type Output = (Tensor, Tensor, Tensor);

    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), _: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        Ok(InferredOutputs::Many(vec![
            TensorSpec::new(
                F32_DTYPE.identity(),
                Layout::from_shape(&[], 4)?,
                CPU_DEVICE,
            ),
            TensorSpec::new(
                I64_DTYPE.identity(),
                Layout::from_shape(&[], 8)?,
                CPU_DEVICE,
            ),
            TensorSpec::new(
                F32_DTYPE.identity(),
                Layout::from_shape(&[], 4)?,
                CPU_DEVICE,
            ),
        ]))
    }

    fn key(_: &()) -> Option<OperationKey> {
        None
    }
}

impl<const REQUESTED: bool> Differentiation for MixedOutputs<REQUESTED> {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::all(3));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<RequestedDifferentiation<()>> = if REQUESTED {
        Some(RequestedDifferentiation {
            save: mixed_save,
            vjp: mixed_requested_vjp,
        })
    } else {
        None
    };

    fn vjp(
        _: &(),
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        assert!(!REQUESTED, "requested VJP must bypass the legacy callback");
        let origins: Vec<_> = saved.iter().map(SavedValue::origin).collect();
        assert_eq!(
            origins,
            [
                SavedOrigin::input(0),
                SavedOrigin::output(0),
                SavedOrigin::output(1),
                SavedOrigin::output(2),
            ]
        );

        Ok(vec![mixed_gradient(
            [&saved[1], &saved[2], &saved[3]],
            cotangents,
        )?])
    }
}

fn mixed_save(_: &(), demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    assert_eq!(demand.ordinals().collect::<Vec<_>>(), [0]);
    if origin.kind() == SavedOriginKind::Output {
        assert!(origin.ordinal() < 3);
        SaveKind::Tensor
    } else {
        assert_eq!(origin, SavedOrigin::input(0));
        SaveKind::Layout
    }
}

fn mixed_requested_vjp(
    _: &(),
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    assert_eq!(request.demand().ordinals().collect::<Vec<_>>(), [0]);
    let saved = [0, 1, 2].map(|ordinal| request.saved(SavedOrigin::output(ordinal)).unwrap());

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient: mixed_gradient(saved, request.cotangents())?,
    }])
}

fn mixed_gradient(saved: [&SavedValue; 3], cotangents: &[Tensor]) -> Result<Tensor, TensorError> {
    for (ordinal, save) in saved.iter().enumerate() {
        assert_eq!(save.origin(), SavedOrigin::output(ordinal));
    }

    assert_eq!(saved[0].tensor()?.to_vec::<f32>()?, [4.0]);
    assert_eq!(saved[1].dtype(), I64_DTYPE.identity());
    assert_eq!(saved[2].tensor()?.to_vec::<f32>()?, [6.0]);
    let index = saved[1].tensor()?.to_vec::<i64>()?[0];
    assert_eq!(index, 3);

    assert_eq!(cotangents.len(), 3);
    for (cotangent, dtype) in cotangents.iter().zip([F32_DTYPE, I64_DTYPE, F32_DTYPE]) {
        assert_eq!(cotangent.dtype().identity(), dtype.identity());
        assert!(cotangent.shape().is_empty());
        assert_eq!(cotangent.device().identity(), CPU_DEVICE);
    }
    assert_eq!(cotangents[1].to_vec::<i64>()?, [0]);

    cotangents[0]
        .mul(&Tensor::scalar(2.0f32)?)?
        .add(&cotangents[2].mul(&Tensor::scalar(index as f32)?)?)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct MixedKernel;

// SAFETY: supports admits one packed scalar F32 input and three fresh scalar
// outputs with dtypes F32/I64/F32. run initializes every output with its native type.
unsafe impl Kernel for MixedKernel {
    type Attributes = ();

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.outputs.len() == 3
            && signature.inputs[0].dtype == F32_DTYPE.identity()
            && signature
                .outputs
                .iter()
                .zip([F32_DTYPE, I64_DTYPE, F32_DTYPE])
                .all(|(spec, dtype)| spec.dtype == dtype.identity())
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.device == CPU_DEVICE
                        && spec.shape().is_empty()
                        && spec.layout.byte_offset() == 0
                })
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        // SAFETY: supports proves the scalar representations and the exclusive
        // output spans; all three outputs are initialized before publication.
        unsafe {
            let input = call.inputs()[0].as_ptr().cast::<f32>().read();
            call.outputs()[0]
                .as_mut_ptr()
                .cast::<f32>()
                .write(2.0 * input);
            call.outputs()[1].as_mut_ptr().cast::<i64>().write(3);
            call.outputs()[2]
                .as_mut_ptr()
                .cast::<f32>()
                .write(3.0 * input);
        }

        Ok(KernelOutcome::Ready)
    }
}

fn runtime<const REQUESTED: bool>() -> Runtime {
    let identity = OperationIdentity {
        name: "mixed_output_ordinals",
        version: "1",
    };
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<MixedOutputs<REQUESTED>>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh; 3],
        })
        .unwrap();
    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "mixed_output_ordinals_cpu",
                    version: "1",
                },
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
                priority: 0,
            },
            MixedKernel,
        )
        .unwrap();
    builder
        .register_differentiation::<MixedOutputs<REQUESTED>>()
        .unwrap();
    builder.build().unwrap()
}

#[test]
fn mixed_output_indices_remain_untracked() {
    check_mixed_outputs::<false>();
    check_mixed_outputs::<true>();
}

fn check_mixed_outputs<const REQUESTED: bool>() {
    runtime::<REQUESTED>().enter(|| {
        let input = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();
        let (first, indices, last) = input.apply(MixedOutputs::<REQUESTED>).unwrap();

        assert!(first.tracks_grad());
        assert!(!indices.tracks_grad());
        assert!(last.tracks_grad());
        assert_eq!(indices.backward().unwrap_err().kind(), ErrorKind::Gradient);
        assert!(input.grad().is_none());

        let transfer = indices.transfer().unwrap();
        std::thread::spawn(move || {
            let received = transfer.receive().unwrap();
            assert!(!received.tracks_grad());
            assert_eq!(received.to_vec::<i64>().unwrap(), [3]);
        })
        .join()
        .unwrap();

        let gradient = Tensor::gradients(
            &[&first, &last],
            &[&input],
            (GradientOptions::default()).with_seeds(vec![
                Tensor::scalar(5.0f32).unwrap(),
                Tensor::scalar(-2.0f32).unwrap(),
            ]),
        )
        .unwrap()
        .remove(0)
        .unwrap();
        assert_eq!(gradient.to_vec::<f32>().unwrap(), [4.0]);
        assert!(input.grad().is_none());

        // Only ordinal 2 survives as a root. Its VJP still needs both saved
        // siblings and a typed zero at each absent ordinal, including I64.
        drop(first);
        drop(indices);
        let gradient = Tensor::gradients(
            &[&last],
            &[&input],
            (GradientOptions::default()).with_seeds(vec![Tensor::scalar(-2.0f32).unwrap()]),
        )
        .unwrap()
        .remove(0)
        .unwrap();
        assert_eq!(gradient.to_vec::<f32>().unwrap(), [-6.0]);
        assert!(input.grad().is_none());

        last.backward_with((BackwardOptions::default()).with_seed(Tensor::scalar(7.0f32).unwrap()))
            .unwrap();
        assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), [21.0]);
    });
}
