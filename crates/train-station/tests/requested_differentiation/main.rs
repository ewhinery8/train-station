//! Public requested-gradient providers, including arity above the 32-bit save mask.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use train_station::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue,
};
use train_station::kernel::{
    DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{CPU_DEVICE, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, F32_DTYPE, Runtime, RuntimeBuilder, Tensor, TensorError};

const WIDTH: usize = 33;
static WIDE_SAVES: AtomicUsize = AtomicUsize::new(0);
static WIDE_SEES_ORDINAL_32: AtomicBool = AtomicBool::new(false);

struct SumKernel;

// SAFETY: supports requires packed scalar F32 inputs and one exclusive scalar
// output. The output is fully initialized and does not alias an input.
unsafe impl Kernel for SumKernel {
    type Attributes = ();

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        scalar_signature(signature)
    }

    fn run(&self, _: &(), call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        write_sum(call)
    }
}

struct ModeKernel;

// SAFETY: same packed scalar contract as [`SumKernel`].
unsafe impl Kernel for ModeKernel {
    type Attributes = u8;

    fn supports(&self, _: &u8, signature: KernelSignature<'_>) -> bool {
        scalar_signature(signature)
    }

    fn run(&self, _: &u8, call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        write_sum(call)
    }
}

fn scalar_signature(signature: KernelSignature<'_>) -> bool {
    signature.outputs.len() == 1
        && !signature.inputs.is_empty()
        && signature
            .inputs
            .iter()
            .chain(signature.outputs)
            .all(|spec| {
                spec.dtype == F32_DTYPE.identity()
                    && spec.device == CPU_DEVICE
                    && spec.layout.is_contiguous()
                    && spec.layout.numel() == 1
            })
}

fn write_sum(mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
    let mut total = 0f32;
    for input in call.inputs() {
        // SAFETY: supports checked a packed scalar F32 input.
        total += unsafe { input.as_ptr().cast::<f32>().read() };
    }

    // SAFETY: supports checked an exclusive packed scalar F32 output.
    unsafe {
        call.outputs()[0].as_mut_ptr().cast::<f32>().write(total);
    }

    Ok(KernelOutcome::Ready)
}

fn scalar_output(input: TensorSpec<&Layout>) -> Result<InferredOutputs, TensorError> {
    Ok(InferredOutputs::one(TensorSpec::new(
        input.dtype,
        Layout::from_shape(&[], input.layout_ref().element_stride())?,
        input.device,
    )))
}

struct WideRequested;

impl Operation for WideRequested {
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

impl Differentiation for WideRequested {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(WIDTH), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::from_bits(WIDTH, u32::MAX);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: wide_save,
        vjp: wide_vjp,
    });

    fn vjp(_: &(), _: &[SavedValue], _: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
        Err(TensorError::new(
            train_station::ErrorKind::Gradient,
            "legacy wide vjp is not used",
        ))
    }
}

fn wide_save(_: &(), demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    WIDE_SAVES.fetch_add(1, Ordering::Relaxed);

    if origin.kind() == SavedOriginKind::Input && origin.ordinal() == 32 {
        WIDE_SEES_ORDINAL_32.store(demand.contains(32), Ordering::Relaxed);
        let mut seen = 0usize;

        for ordinal in demand.ordinals() {
            assert!(demand.contains(ordinal));
            seen += 1;
        }

        assert_eq!(seen, demand.len());
        assert!(!demand.is_empty());
    }

    if origin.kind() == SavedOriginKind::Input && demand.contains(origin.ordinal()) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

fn wide_vjp(_: &(), request: RequestedVjp<'_>) -> Result<Vec<InputGradient>, TensorError> {
    let seed = request.cotangents()[0].detach();
    Ok(request
        .demand()
        .ordinals()
        .map(|ordinal| InputGradient {
            input_ordinal: ordinal,
            gradient: seed.clone(),
        })
        .collect())
}

struct WideLegacy;

impl Operation for WideLegacy {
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

impl Differentiation for WideLegacy {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(WIDTH), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::from_bits(WIDTH, u32::MAX);

    fn vjp(_: &(), _: &[SavedValue], cotangents: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
        Ok(vec![cotangents[0].detach(); WIDTH])
    }
}

mod boundary;

fn register_sum(builder: &mut RuntimeBuilder, operation: OperationIdentity) {
    builder
        .register_kernel(
            KernelSpec {
                operation,
                identity: KernelIdentity {
                    name: "requested_sum_cpu",
                    version: "1",
                },
                priority: DEFAULT_KERNEL_PRIORITY,
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            SumKernel,
        )
        .unwrap();
}

fn apply_wide(operation: WideRequested, tracked_at: usize) -> (Vec<Tensor>, Tensor) {
    let mut owned = Vec::with_capacity(WIDTH);
    for index in 0..WIDTH {
        let tensor = Tensor::scalar(1f32).unwrap();
        owned.push(if index == tracked_at {
            tensor.requires_grad(true).unwrap()
        } else {
            tensor
        });
    }

    let refs: Vec<&Tensor> = owned[1..].iter().collect();
    let output = owned[0].apply_inputs(operation, &refs).unwrap();

    (owned, output)
}

#[test]
fn wide_requested_ordinal_opts_in_above_the_bitset() {
    let identity = OperationIdentity {
        name: "wide_requested",
        version: "1",
    };
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<WideRequested>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(WIDTH as u16),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();
    register_sum(&mut builder, identity);
    builder.register_differentiation::<WideRequested>().unwrap();
    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        WIDE_SAVES.store(0, Ordering::Relaxed);
        WIDE_SEES_ORDINAL_32.store(false, Ordering::Relaxed);

        let (owned, output) = apply_wide(WideRequested, 32);
        assert_eq!(WIDE_SAVES.load(Ordering::Relaxed), WIDTH + 1);
        assert!(WIDE_SEES_ORDINAL_32.load(Ordering::Relaxed));

        output.backward().unwrap();
        assert_eq!(owned[32].grad().unwrap().to_vec::<f32>().unwrap(), [1.]);
        assert!(owned[0].grad().is_none());
    });
}

#[test]
fn legacy_bitset_does_not_record_an_unnamed_ordinal() {
    let identity = OperationIdentity {
        name: "wide_legacy",
        version: "1",
    };
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<WideLegacy>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(WIDTH as u16),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();
    register_sum(&mut builder, identity);
    builder.register_differentiation::<WideLegacy>().unwrap();
    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let (owned, output) = apply_legacy(32);
        assert_eq!(
            output.backward().unwrap_err().kind(),
            train_station::ErrorKind::Gradient
        );
        assert!(owned[32].grad().is_none());

        let (owned, output) = apply_legacy(0);
        output.backward().unwrap();
        assert_eq!(owned[0].grad().unwrap().to_vec::<f32>().unwrap(), [1.]);
    });
}

fn apply_legacy(tracked_at: usize) -> (Vec<Tensor>, Tensor) {
    let mut owned = Vec::with_capacity(WIDTH);
    for index in 0..WIDTH {
        let tensor = Tensor::scalar(1f32).unwrap();
        owned.push(if index == tracked_at {
            tensor.requires_grad(true).unwrap()
        } else {
            tensor
        });
    }

    let refs: Vec<&Tensor> = owned[1..].iter().collect();
    let output = owned[0].apply_inputs(WideLegacy, &refs).unwrap();

    (owned, output)
}

mod higher;
mod mixed_outputs;
