//! Public requested-gradient boundary: legacy errors, extra saves, malformed results.

use train_station::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue,
};
use train_station::kernel::{DEFAULT_KERNEL_PRIORITY, KernelIdentity, KernelSpec};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::ProviderIdentity;
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, Runtime, Tensor, TensorError};

use super::{ModeKernel, register_sum, scalar_output};

struct OpenSave;

impl Operation for OpenSave {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        scalar_output(inputs[0])
    }

    fn key(_: &()) -> Option<OperationKey> {
        None
    }
}

impl Differentiation for OpenSave {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: open_save,
        vjp: open_vjp,
    });

    fn vjp(_: &(), _: &[SavedValue], _: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
        Err(TensorError::new(
            train_station::ErrorKind::Gradient,
            "open-save legacy vjp is not used",
        ))
    }
}

fn open_save(_: &(), demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if origin.kind() == SavedOriginKind::Input && demand.contains(1 - origin.ordinal()) {
        SaveKind::Tensor
    } else if origin.kind() == SavedOriginKind::Input && demand.contains(origin.ordinal()) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

fn open_vjp(_: &(), request: RequestedVjp<'_>) -> Result<Vec<InputGradient>, TensorError> {
    let seed = &request.cotangents()[0];
    let factor = request
        .saved(SavedOrigin::input(1))
        .ok_or_else(|| {
            TensorError::new(train_station::ErrorKind::Gradient, "open factor is missing")
        })?
        .tensor()?;

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient: seed.mul(&factor)?,
    }])
}

struct LegacyBranch;

impl Operation for LegacyBranch {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        scalar_output(inputs[0])
    }

    fn key(_: &()) -> Option<OperationKey> {
        None
    }
}

impl Differentiation for LegacyBranch {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);

    fn vjp(_: &(), _: &[SavedValue], cotangents: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
        let _requested = cotangents[0].detach();
        Err(TensorError::new(
            train_station::ErrorKind::Gradient,
            "unrequested gradient",
        ))
    }
}

struct FaultMode(u8);

impl Operation for FaultMode {
    type Attributes = u8;
    type Output = Tensor;

    fn attributes(&self) -> &u8 {
        &self.0
    }

    fn infer(_: &u8, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        scalar_output(inputs[0])
    }

    fn key(_: &u8) -> Option<OperationKey> {
        None
    }
}

impl Differentiation for FaultMode {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<u8>> = Some(RequestedDifferentiation {
        save: fault_save,
        vjp: fault_vjp,
    });

    fn vjp(_: &u8, _: &[SavedValue], _: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
        Err(TensorError::new(
            train_station::ErrorKind::Gradient,
            "fault legacy vjp is not used",
        ))
    }
}

fn fault_save(_: &u8, demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if origin.kind() == SavedOriginKind::Input && demand.contains(origin.ordinal()) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

fn fault_vjp(mode: &u8, request: RequestedVjp<'_>) -> Result<Vec<InputGradient>, TensorError> {
    let seed = request.cotangents()[0].detach();
    let gradients = match *mode {
        0 => Vec::new(),
        1 => vec![
            InputGradient {
                input_ordinal: 0,
                gradient: seed.clone(),
            },
            InputGradient {
                input_ordinal: 0,
                gradient: seed,
            },
        ],
        2 => vec![
            InputGradient {
                input_ordinal: 1,
                gradient: seed.clone(),
            },
            InputGradient {
                input_ordinal: 0,
                gradient: seed,
            },
        ],
        _ => vec![
            InputGradient {
                input_ordinal: 0,
                gradient: seed.clone(),
            },
            InputGradient {
                input_ordinal: 1,
                gradient: seed.clone(),
            },
            InputGradient {
                input_ordinal: 1,
                gradient: seed,
            },
        ],
    };

    Ok(gradients)
}

#[test]
fn legacy_callback_still_errors_on_an_unrequested_branch() {
    let identity = OperationIdentity {
        name: "legacy_branch",
        version: "1",
    };
    let runtime = unit_runtime::<LegacyBranch>(identity);
    runtime.enter(|| {
        let left = Tensor::scalar(2f32).unwrap().requires_grad(true).unwrap();
        let right = Tensor::scalar(3f32).unwrap();
        let output = left.apply_inputs(LegacyBranch, &[&right]).unwrap();

        assert_eq!(
            Tensor::gradients(
                &[&output],
                &[&left],
                train_station::GradientOptions::default()
            )
            .err()
            .unwrap()
            .kind(),
            train_station::ErrorKind::Gradient
        );
        assert_eq!(
            output.backward().unwrap_err().kind(),
            train_station::ErrorKind::Gradient
        );
        assert!(left.grad().is_none());
    });
}

#[test]
fn requested_saves_can_exceed_the_static_mask() {
    let identity = OperationIdentity {
        name: "open_save",
        version: "1",
    };
    let runtime = unit_runtime::<OpenSave>(identity);
    runtime.enter(|| {
        let left = Tensor::scalar(2f32).unwrap().requires_grad(true).unwrap();
        let right = Tensor::scalar(5f32).unwrap();
        let output = left.apply_inputs(OpenSave, &[&right]).unwrap();
        output.backward().unwrap();
        assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), [5.]);
    });
}

#[test]
fn malformed_requested_contributions_publish_nothing() {
    let identity = OperationIdentity {
        name: "fault_mode",
        version: "1",
    };
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<FaultMode>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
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
                    name: "fault_mode_cpu",
                    version: "1",
                },
                priority: DEFAULT_KERNEL_PRIORITY,
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            ModeKernel,
        )
        .unwrap();
    builder.register_differentiation::<FaultMode>().unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        for mode in [0u8, 1, 2, 3] {
            let left = Tensor::scalar(2f32).unwrap().requires_grad(true).unwrap();
            let right = Tensor::scalar(3f32).unwrap().requires_grad(true).unwrap();
            let output = left.apply_inputs(FaultMode(mode), &[&right]).unwrap();
            output.retain_grad().unwrap();

            assert_eq!(
                output.backward().unwrap_err().kind(),
                train_station::ErrorKind::Gradient
            );

            assert!(left.grad().is_none());
            assert!(right.grad().is_none());
            assert!(output.grad().is_none());

            assert_eq!(
                output.backward().unwrap_err().kind(),
                train_station::ErrorKind::Gradient
            );
        }
    });
}

fn unit_runtime<O: Differentiation>(identity: OperationIdentity) -> Runtime
where
    O::Attributes: Clone + Send + Sync,
{
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<O>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(2),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();

    register_sum(&mut builder, identity);
    builder.register_differentiation::<O>().unwrap();
    builder.build().unwrap()
}
