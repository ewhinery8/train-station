//! External-style provider example: only the public train_station API is used.
use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::ops::{Add, Mul};
use train_station::plan::{
    DependencyDeclaration, Fusion, Lowering, LoweringIdentity, LoweringSpec, NativeAddMulProvider,
    Plan, Region,
};
use train_station::runtime::{CPU_DEVICE, Provider, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{F32_DTYPE, Runtime, RuntimeBuilder, Tensor, TensorError};

pub const ADD_MUL: OperationIdentity = OperationIdentity {
    name: "example_add_mul",
    version: "1",
};
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct ExampleProvider;
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct AddMul;
impl Operation for AddMul {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;
    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        if inputs.len() != 3
            || inputs.iter().any(|input| {
                input.dtype != F32_DTYPE.identity()
                    || input.device != CPU_DEVICE
                    || input.shape() != inputs[0].shape()
            })
        {
            return Err(error("example requires three equal F32 CPU shapes"));
        }

        Ok(InferredOutputs::one(TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(inputs[0].shape(), 4)?,
            CPU_DEVICE,
        )))
    }

    fn key(_: &()) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Provider for ExampleProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        builder.register_operation::<AddMul>(OperationSpec {
            identity: ADD_MUL,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: AddMul::FAILURE,
            input_arity: Arity::Exact(3),
            aliases: &[OutputAlias::Fresh],
        })?;
        builder.register_kernel(
            KernelSpec {
                operation: ADD_MUL,
                identity: KernelIdentity {
                    name: "example_add_mul_packed",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<Self>("1"),
            },
            AddMulKernel,
        )?;

        // SAFETY: AddMul has no operation/discovery/VJP helper calls.
        unsafe {
            builder.register_dependencies::<AddMul>(DependencyDeclaration::NONE)?;
        }

        builder.register_lowering(
            LoweringSpec {
                identity: LoweringIdentity {
                    name: "example_equal_add_mul",
                    version: "1",
                },
                provider: ProviderIdentity::of::<Self>("1"),
                priority: 10,
            },
            AddMulLowering,
        )
    }
}

/// Data-free declaration; all axes vary independently, with equality across operands.
pub fn definition(runtime: &Runtime, rank: usize, escape_sum: bool) -> Result<Fusion, TensorError> {
    let mut builder = Fusion::builder(runtime);
    let dimensions: Vec<_> = (0..rank)
        .map(|axis| train_station::plan::Dimension::Runtime(axis as u32))
        .collect();

    let mut inputs = Vec::new();
    for _ in 0..3 {
        inputs.push(builder.input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &dimensions)?);
    }

    let sum = builder.operation(Add, &inputs[..2])?[0];
    let product = builder.operation(Mul, &[sum, inputs[2]])?[0];

    if escape_sum {
        builder.finish(&[sum, product])
    } else {
        builder.finish(&[product])
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct AddMulLowering;
// SAFETY: matches the full two-node graph, canonical unit attributes, all edges
// and sole escaping output. The replacement performs one add then one multiply.
unsafe impl Lowering for AddMulLowering {
    fn lower(&self, region: Region<'_>, runtime: &Runtime) -> Result<Option<Plan>, TensorError> {
        let nodes = region.nodes();

        if nodes.len() != 2 || region.inputs().len() != 3 || region.outputs().len() != 1 {
            return Ok(None);
        }
        if runtime
            .catalog()
            .operation_for::<Add>()
            .is_none_or(|operation| nodes[0].operation_id() != operation.id())
            || runtime
                .catalog()
                .operation_for::<Mul>()
                .is_none_or(|operation| nodes[1].operation_id() != operation.id())
            || nodes.iter().any(|node| {
                node.attributes::<()>().is_none()
                    || node.key().is_none_or(|key| !key.as_bytes().is_empty())
            })
        {
            return Ok(None);
        }
        if nodes[0].inputs().iter().map(|slot| slot.index()).ne([0, 1])
            || nodes[1].inputs().iter().map(|slot| slot.index()).ne([3, 2])
            || region.outputs()[0].index() != 4
        {
            return Ok(None);
        }

        let inputs = region.inputs();
        if inputs.iter().any(|spec| {
            spec.dtype != F32_DTYPE.identity()
                || spec.device != CPU_DEVICE
                || !spec.layout.is_contiguous()
                || spec.layout.byte_offset() != 0
                || spec.shape() != inputs[0].shape()
        }) {
            return Ok(None);
        }

        // SAFETY: AddMul has unit attributes and the default inert discovery;
        // all shape and representation conditions are checked above and by infer.
        Ok(Some(unsafe {
            Plan::operation_for(runtime, AddMul, inputs)?
        }))
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct AddMulKernel;
// SAFETY: supports validates the entire packed F32 signature. Each output is
// exclusively initialized, every load is in bounds, and no input is modified.
unsafe impl Kernel for AddMulKernel {
    type Attributes = ();
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 3
            && signature.outputs.len() == 1
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.dtype == F32_DTYPE.identity()
                        && spec.device == CPU_DEVICE
                        && spec.layout.is_contiguous()
                        && spec.layout.byte_offset() == 0
                        && spec.shape() == signature.inputs[0].shape()
                })
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let n = call.inputs()[0].spec().layout.numel();
        let pointers: [_; 3] =
            std::array::from_fn(|index| call.inputs()[index].as_ptr().cast::<f32>());
        let output = call.outputs()[0].as_mut_ptr().cast::<f32>();

        // SAFETY: packed signature and exclusive output were admitted by supports.
        unsafe {
            add_mul(pointers, output, n);
        }

        Ok(KernelOutcome::Ready)
    }
}

#[inline]
pub(crate) fn sum(left: f32, right: f32) -> f32 {
    let result = left + right;
    if result.is_nan() {
        if left.is_nan() {
            f32::from_bits(left.to_bits() | 0x400000)
        } else if right.is_nan() {
            f32::from_bits(right.to_bits() | 0x400000)
        } else {
            f32::from_bits(0xffc00000)
        }
    } else {
        result
    }
}

/// # Safety
/// Each of the three `inputs` pointers must be valid for `n` initialized `f32` reads, and `output`
/// must be valid for `n` exclusive `f32` writes that do not overlap any input.
unsafe fn add_mul(inputs: [*const f32; 3], output: *mut f32, n: usize) {
    let mut index = 0;

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{
            _mm_add_ps, _mm_cmpunord_ps, _mm_loadu_ps, _mm_movemask_ps, _mm_mul_ps, _mm_storeu_ps,
        };
        while index + 4 <= n {
            // SAFETY: SSE2 is the x86-64 baseline; four valid initialized lanes,
            // and four exclusive output elements. No alignment assumption.
            unsafe {
                let left = _mm_loadu_ps(inputs[0].add(index));
                let right = _mm_loadu_ps(inputs[1].add(index));
                let added = _mm_add_ps(left, right);
                let mut temporary = [0.0f32; 4];
                if _mm_movemask_ps(_mm_cmpunord_ps(added, added)) != 0 {
                    for (lane, value) in temporary.iter_mut().enumerate() {
                        *value = sum(*inputs[0].add(index + lane), *inputs[1].add(index + lane));
                    }
                    _mm_storeu_ps(
                        output.add(index),
                        _mm_mul_ps(
                            _mm_loadu_ps(temporary.as_ptr()),
                            _mm_loadu_ps(inputs[2].add(index)),
                        ),
                    );
                } else {
                    _mm_storeu_ps(
                        output.add(index),
                        _mm_mul_ps(added, _mm_loadu_ps(inputs[2].add(index))),
                    );
                }
            }

            index += 4;
        }
    }

    while index < n {
        // SAFETY: tail touches only the remaining valid element.
        unsafe {
            output
                .add(index)
                .write(sum(*inputs[0].add(index), *inputs[1].add(index)) * *inputs[2].add(index));
        }

        index += 1;
    }
}

pub(crate) fn error(message: &'static str) -> TensorError {
    TensorError::new(train_station::ErrorKind::Shape, message)
}

/// Existing graph-probe wire extension for the explicit AddMul examples.
pub fn request(operation: &str, attributes: &[u8]) -> bool {
    operation == "graph_probe" && attributes.len() == 8 && attributes[..4] == [6, 0, 0, 0]
}

/// Shared-operand physical-layout probe built entirely through ordinary public APIs.
pub fn physical_definition(
    runtime: &Runtime,
    inputs: &[Tensor],
    producer: bool,
) -> Result<Fusion, TensorError> {
    if inputs.len() != 2 {
        return Err(TensorError::new(
            train_station::ErrorKind::Shape,
            "physical probe requires two inputs",
        ));
    }

    let mut builder = Fusion::builder(runtime);
    let slots: Vec<_> = inputs
        .iter()
        .map(|input| {
            builder.input(TensorSpec::new(
                input.dtype().identity(),
                input.layout().clone(),
                input.device().identity(),
            ))
        })
        .collect::<Result<_, _>>()?;

    let right = if producer {
        builder.operation(train_station::ops::Square, &[slots[1]])?[0]
    } else {
        slots[1]
    };
    let first = builder.operation(
        train_station::ops::Matmul::new(false, false),
        &[slots[0], right],
    )?[0];
    let second = builder.operation(
        train_station::ops::Matmul::new(false, false),
        &[slots[0], right],
    )?[0];
    let sum = builder.operation(Add, &[first, second])?[0];

    builder.finish(&[sum])
}

/// Returns producer/private-path flags for the native-equivalent physical probe.
#[inline]
pub fn physical_request(operation: &str, attributes: &[u8]) -> Option<(bool, bool)> {
    (operation == "graph_probe" && attributes.len() == 12 && attributes[..4] == [8, 0, 0, 0]).then(
        || {
            (
                u32::from_le_bytes(attributes[4..8].try_into().expect("checked length")) != 0,
                u32::from_le_bytes(attributes[8..12].try_into().expect("checked length")) != 0,
            )
        },
    )
}

/// Explicit `(x + y) * z` probe: opcode 9, operand mode and execution path words.
/// Mode 0 uses `z = x`; mode 1 a one-row view of `y`; mode 2 its first element.
/// Path 0 is eager Tensor calls, 1 is `Fusion::apply` and 2 is compiled application with the
/// default interpreted tiles. Path 4 is the same compiled application as path 2 on a runtime
/// that also registers the example generator; path 6 is compiled application with the in-crate
/// native emitter (mode 0 only). Paths 3 and 5 are unassigned so the other path words keep
/// their meaning. Paths 7 to 11 are the CUDA arms (mode 3 only: three distinct operands), see
/// `developer::cuda`.
#[inline]
pub fn compiled_request(operation: &str, attributes: &[u8]) -> Option<(u32, u32)> {
    (operation == "graph_probe" && attributes.len() == 12 && attributes[..4] == [9, 0, 0, 0]).then(
        || {
            (
                u32::from_le_bytes(attributes[4..8].try_into().expect("checked length")),
                u32::from_le_bytes(attributes[8..12].try_into().expect("checked length")),
            )
        },
    )
}

/// The third operand of the compiled probe, derived from the first two.
pub fn compiled_operand(mode: u32, left: &Tensor, right: &Tensor) -> Result<Tensor, TensorError> {
    let row = || right.narrow(0, 0, 1);
    match mode {
        0 => Ok(left.clone()),
        1 => row(),
        2 => row()?.narrow(1, 0, 1),
        _ => Err(TensorError::new(
            train_station::ErrorKind::Shape,
            "unknown compiled probe operand",
        )),
    }
}

/// `(x + y) * z` with every axis of `x` and `y` dynamic and `z` per `compiled_operand`.
pub fn compiled_definition(runtime: &Runtime, mode: u32) -> Result<Fusion, TensorError> {
    use train_station::plan::Dimension::{Fixed, Runtime as Label};

    let plane = [Label(0), Label(1)];

    let operand: &[train_station::plan::Dimension] = match mode {
        0 => &plane,
        1 => &[Fixed(1), Label(1)],
        _ => &[Fixed(1), Fixed(1)],
    };

    let mut builder = Fusion::builder(runtime);
    let mut slots = Vec::new();
    for dimensions in [&plane[..], &plane[..], operand] {
        slots.push(builder.input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), dimensions)?);
    }

    let sum = builder.operation(Add, &slots[..2])?[0];
    let product = builder.operation(Mul, &[sum, slots[2]])?[0];
    builder.finish(&[product])
}

/// Probe path whose compiled application also registers the example generator.
pub const PATH_GENERATOR: u32 = 4;
/// Probe path whose compiled application uses the in-crate native emitter
/// (mode 0 only: its definition has three equal-shape inputs).
pub const PATH_NATIVE: u32 = 6;

/// Registers the generator a compiled probe path names; other paths add nothing.
///
/// # Errors
/// Provider installation failures.
pub fn compiled_builder(builder: RuntimeBuilder, path: u32) -> Result<RuntimeBuilder, TensorError> {
    match path {
        PATH_NATIVE => builder.install(NativeAddMulProvider::try_new(2)?),
        PATH_GENERATOR => {
            builder.install(crate::developer::generator::GeneratorProvider::default())
        }
        path if crate::developer::cuda::chain_path(path) => {
            crate::developer::cuda::chain_builder(builder, path)
        }
        _ => Ok(builder),
    }
}

/// The compiled artifact of probe path 2, 4 or 6 on `runtime`.
///
/// # Errors
/// Compilation failures, or a mode other than 0 on the native-emitter path.
pub fn compile_path(
    runtime: &Runtime,
    (mode, path): (u32, u32),
) -> Result<std::sync::Arc<train_station::plan::Executable>, TensorError> {
    if path == PATH_NATIVE {
        if mode != 0 {
            return Err(TensorError::new(
                train_station::ErrorKind::Shape,
                "the native emitter's definition has three equal-shape inputs",
            ));
        }
        // Every size is served (minimum one element) so the tiny rows are emitted code.
        return runtime.compile(
            &NativeAddMulProvider::try_new(2)?.definition(runtime)?,
            train_station::plan::CompileOptions::new().limits(train_station::plan::CompileLimits {
                min_elements: 1,
                ..train_station::plan::CompileLimits::DEFAULT
            }),
        );
    }

    runtime.compile(
        &compiled_definition(runtime, mode)?,
        train_station::plan::CompileOptions::new(),
    )
}
