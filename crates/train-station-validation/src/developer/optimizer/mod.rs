//! Multi-parameter Adam and momentum-SGD as public compositions and one packed kernel.
use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::ops::{Add, Div, Mul, Sqrt, Sub};
use train_station::plan::{
    DependencyDeclaration, Dimension, Fusion, Lowering, LoweringIdentity, LoweringSpec, Plan,
    Region, Slot,
};
use train_station::runtime::{CPU_DEVICE, Provider, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{F32_DTYPE, Runtime, RuntimeBuilder, Tensor, TensorError};

use crate::developer::fusion::error;
pub(crate) mod frozen_adamw;
mod lanes;
pub use frozen_adamw::provider as frozen_provider;

/// Coefficients are runtime scalar slots, never captured Tensor contents.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum OptimizerKind {
    Momentum,
    Adam,
    AdamW,
}

impl OptimizerKind {
    #[inline]
    pub const fn state_inputs(self) -> usize {
        match self {
            Self::Momentum => 3,
            Self::Adam | Self::AdamW => 4,
        }
    }

    #[inline]
    pub const fn state_outputs(self) -> usize {
        self.state_inputs() - 1
    }

    #[inline]
    pub const fn coefficients(self) -> usize {
        match self {
            Self::Momentum => 2,
            Self::Adam | Self::AdamW => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Optimizer {
    pub kind: OptimizerKind,
    pub parameters: usize,
}

const ID: OperationIdentity = OperationIdentity {
    name: "example_optimizer",
    version: "1",
};
const ALIASES: &[OutputAlias] = &[OutputAlias::Fresh; 192];
impl Operation for Optimizer {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = Self;
    type Output = Vec<Tensor>;
    fn attributes(&self) -> &Self {
        self
    }

    fn infer(
        attributes: &Self,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let width = attributes.kind.state_inputs();

        if attributes.parameters == 0
            || attributes.parameters > 64
            || inputs.len() != width * attributes.parameters + attributes.kind.coefficients()
        {
            return Err(error("optimizer arity or parameter budget"));
        }
        let mut outputs = Vec::new();
        for group in inputs[..width * attributes.parameters].chunks_exact(width) {
            if group.iter().any(|input| {
                input.dtype != F32_DTYPE.identity()
                    || input.device != CPU_DEVICE
                    || input.shape() != group[0].shape()
            }) {
                return Err(error("optimizer state shape or representation"));
            }
            for _ in 0..attributes.kind.state_outputs() {
                outputs.push(TensorSpec::new(
                    F32_DTYPE.identity(),
                    Layout::from_shape(group[0].shape(), 4)?,
                    CPU_DEVICE,
                ));
            }
        }

        if inputs[width * attributes.parameters..].iter().any(|input| {
            input.rank() != 0 || input.dtype != F32_DTYPE.identity() || input.device != CPU_DEVICE
        }) {
            return Err(error("optimizer coefficients must be F32 CPU scalars"));
        }

        Ok(InferredOutputs::Many(outputs))
    }

    fn key(attributes: &Self) -> Option<OperationKey> {
        let mut key = vec![attributes.kind as u8];
        key.extend_from_slice(&(attributes.parameters as u64).to_le_bytes());
        Some(OperationKey::new(key))
    }
}

/// Registers one concrete arity; several instances may use separate runtimes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct OptimizerProvider(pub Optimizer);
impl Provider for OptimizerProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let count = self.0.parameters * self.0.kind.state_outputs();

        if self.0.parameters == 0 || self.0.parameters > 64 {
            return Err(error("optimizer parameter budget"));
        }

        let spec = OperationSpec {
            identity: ID,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: Optimizer::FAILURE,
            input_arity: Arity::Exact(
                (self.0.parameters * self.0.kind.state_inputs() + self.0.kind.coefficients())
                    as u16,
            ),
            aliases: &ALIASES[..count],
        };
        builder.register_operation::<Optimizer>(spec)?;

        builder.register_kernel(
            KernelSpec {
                operation: ID,
                identity: KernelIdentity {
                    name: "example_optimizer_packed",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<Self>("1"),
            },
            OptimizerKernel(self.0),
        )?;

        // SAFETY: the replacement kernel is self-contained and has no VJP.
        unsafe {
            builder.register_dependencies::<Optimizer>(DependencyDeclaration::NONE)?;
        }

        builder.register_lowering(
            LoweringSpec {
                identity: LoweringIdentity {
                    name: "example_optimizer_exact",
                    version: "1",
                },
                provider: ProviderIdentity::of::<Self>("1"),
                priority: 20,
            },
            OptimizerLowering(self.0),
        )
    }
}

/// Each parameter may have an independently changing rank-one length.
pub fn definition(runtime: &Runtime, optimizer: Optimizer) -> Result<Fusion, TensorError> {
    let mut builder = Fusion::builder(runtime);
    let mut parameters = Vec::new();
    for parameter in 0..optimizer.parameters {
        let mut group = Vec::new();
        for _ in 0..optimizer.kind.state_inputs() {
            group.push(builder.input_dimensions(
                (F32_DTYPE.identity(), CPU_DEVICE),
                &[Dimension::Runtime(parameter as u32)],
            )?);
        }
        parameters.push(group);
    }

    let mut coefficients = Vec::new();
    for _ in 0..optimizer.kind.coefficients() {
        coefficients.push(builder.input(TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::scalar(4)?,
            CPU_DEVICE,
        ))?);
    }

    let mut outputs = Vec::new();
    for group in parameters {
        outputs.extend(update(
            &mut builder,
            optimizer.kind,
            (&group, &coefficients),
        )?);
    }

    builder.finish(&outputs)
}

fn update(
    builder: &mut train_station::plan::FusionBuilder,
    kind: OptimizerKind,
    slots: (&[Slot], &[Slot]),
) -> Result<Vec<Slot>, TensorError> {
    let (state, coefficients) = slots;
    let mut binary = |operation: u8, left, right| -> Result<Slot, TensorError> {
        let result = match operation {
            0 => builder.operation(Mul, &[left, right]),
            1 => builder.operation(Add, &[left, right]),
            2 => builder.operation(Sub, &[left, right]),
            _ => builder.operation(Div, &[left, right]),
        }?;
        Ok(result[0])
    };

    if kind == OptimizerKind::Momentum {
        let momentum = binary(0, coefficients[0], state[2])?;
        let momentum = binary(1, momentum, state[1])?;
        let delta = binary(0, coefficients[1], momentum)?;
        let parameter = binary(2, state[0], delta)?;
        return Ok(vec![parameter, momentum]);
    }

    let first = binary(0, coefficients[0], state[2])?;
    let gradient = binary(0, coefficients[2], state[1])?;
    let first = binary(1, first, gradient)?;
    let second = binary(0, coefficients[1], state[3])?;
    let squared = binary(0, state[1], state[1])?;
    let squared = binary(0, coefficients[3], squared)?;
    let second = binary(1, second, squared)?;

    if kind == OptimizerKind::AdamW {
        let decayed = binary(0, state[0], coefficients[4])?;
        let root = builder.operation(Sqrt, &[second])?[0];
        let normalized = builder.operation(Div, &[root, coefficients[6]])?[0];
        let denominator = builder.operation(Add, &[normalized, coefficients[5]])?[0];
        let fraction = builder.operation(Div, &[first, denominator])?[0];
        let delta = builder.operation(Mul, &[fraction, coefficients[7]])?[0];
        let parameter = builder.operation(Sub, &[decayed, delta])?[0];
        return Ok(vec![parameter, first, second]);
    }

    let first_hat = binary(3, first, coefficients[6])?;
    let second_hat = binary(3, second, coefficients[7])?;
    let root = builder.operation(Sqrt, &[second_hat])?[0];
    let denominator = builder.operation(Add, &[root, coefficients[5]])?[0];
    let fraction = builder.operation(Div, &[first_hat, denominator])?[0];
    let delta = builder.operation(Mul, &[coefficients[4], fraction])?[0];
    let parameter = builder.operation(Sub, &[state[0], delta])?[0];
    Ok(vec![parameter, first, second])
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct OptimizerLowering(Optimizer);
// SAFETY: exact immutable source identity includes every op, coefficient position,
// rounding boundary and ordered state output; unsupported maps decline.
unsafe impl Lowering for OptimizerLowering {
    fn lower(&self, region: Region<'_>, runtime: &Runtime) -> Result<Option<Plan>, TensorError> {
        if region.identity() != definition(runtime, self.0)?.identity()
            || region
                .inputs()
                .iter()
                .any(|input| !input.layout.is_contiguous() || input.layout.byte_offset() != 0)
        {
            return Ok(None);
        }

        // SAFETY: the replacement operation has immutable resolved attributes
        // and inert default discovery; inference checks every actual binding.
        Ok(Some(unsafe {
            Plan::operation_for(runtime, self.0, region.inputs())?
        }))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct OptimizerKernel(Optimizer);
// SAFETY: full shape/arity/representation and contiguous zero-offset maps checked;
// packed loops read only initialized inputs and initialize all exclusive outputs.
// Arithmetic retains each source rounding boundary and its IEEE special-value results.
unsafe impl Kernel for OptimizerKernel {
    type Attributes = Optimizer;
    fn supports(&self, attributes: &Optimizer, signature: KernelSignature<'_>) -> bool {
        if attributes != &self.0 {
            return false;
        }
        let Ok(inferred) = Optimizer::infer(attributes, signature.inputs) else {
            return false;
        };
        let InferredOutputs::Many(outputs) = inferred else {
            return false;
        };

        outputs.len() == signature.outputs.len()
            && outputs
                .iter()
                .zip(signature.outputs)
                .all(|(expected, actual)| expected.as_borrowed() == *actual)
            && signature
                .inputs
                .iter()
                .all(|input| input.layout.is_contiguous() && input.layout.byte_offset() == 0)
    }

    fn run(
        &self,
        attributes: &Optimizer,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let width = attributes.kind.state_inputs();
        let coefficient_start = width * attributes.parameters;
        let mut coefficients = [0.0; 8];

        for (value, input) in coefficients
            .iter_mut()
            .zip(&call.inputs()[coefficient_start..])
        {
            // SAFETY: admitted rank-zero F32 input contains exactly one initialized scalar.
            *value = unsafe { *input.as_ptr().cast::<f32>() };
        }

        for parameter in 0..attributes.parameters {
            let group = &call.inputs()[parameter * width..(parameter + 1) * width];
            let n = group[0].spec().layout.numel();
            let mut inputs = [std::ptr::null(); 4];
            for (pointer, input) in inputs.iter_mut().zip(group) {
                *pointer = input.as_ptr().cast::<f32>();
            }

            let outputs_per_group = attributes.kind.state_outputs();
            let mut outputs = [std::ptr::null_mut(); 3];
            for (pointer, output) in outputs.iter_mut().zip(
                &mut call.outputs()
                    [parameter * outputs_per_group..(parameter + 1) * outputs_per_group],
            ) {
                *pointer = output.as_mut_ptr().cast::<f32>();
            }

            // SAFETY: supports proves every group map, n and exclusive output span.
            unsafe {
                lanes::run(attributes.kind, (inputs, outputs), (&coefficients, n));
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

/// Existing graph-probe wire extension: opcode7, Adam flag, optimized flag.
pub fn request(operation: &str, attributes: &[u8]) -> Option<(Optimizer, bool)> {
    if operation != "graph_probe" || attributes.len() != 12 {
        return None;
    }

    let words: [u32; 3] = std::array::from_fn(|index| {
        u32::from_le_bytes(
            attributes[index * 4..index * 4 + 4]
                .try_into()
                .expect("word"),
        )
    });

    if words[0] != 7 || words[1] > 1 || words[2] > 1 {
        return None;
    }

    Some((
        Optimizer {
            kind: if words[1] == 1 {
                OptimizerKind::Adam
            } else {
                OptimizerKind::Momentum
            },
            parameters: 32,
        },
        words[2] == 1,
    ))
}

/// All parameter/state outputs cross the same materialization boundary on both workers.
pub fn concatenate_outputs(outputs: Vec<Tensor>) -> Result<Tensor, TensorError> {
    Tensor::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)
}

/// Matched independent parameter, gradient and state leaves, prepared outside timing.
pub fn leaves(optimizer: Optimizer, n: usize) -> Vec<(Vec<usize>, Vec<f32>)> {
    let mut leaves = Vec::new();
    for _ in 0..optimizer.parameters {
        for _ in 0..optimizer.kind.state_inputs() {
            leaves.push((vec![n], vec![1.0; n]));
        }
    }

    let coefficients: &[f32] = match optimizer.kind {
        OptimizerKind::Adam => &[0.875, 0.9375, 0.125, 0.0625, 0.015625, 0.0001, 0.5, 0.25],
        OptimizerKind::AdamW => &[0.875, 0.9375, 0.125, 0.0625, 0.99, 0.0001, 0.5, 0.25],
        OptimizerKind::Momentum => &[0.875, 0.015625],
    };

    for value in coefficients {
        leaves.push((vec![], vec![*value]));
    }

    leaves
}

pub fn fixture(optimizer: Optimizer, n: usize, tracked: bool) -> crate::Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (ordinal, (shape, values)) in leaves(optimizer, n).into_iter().enumerate() {
        let id = format!("optimizer{ordinal}");
        bases.push(crate::StorageBase::typed(
            &id,
            "f32",
            (
                shape.clone(),
                values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ),
        ));

        tensors.push(crate::FixtureTensor::new(
            &id,
            crate::TensorLayout {
                byte_strides: vec![4; shape.len()],
                shape,
                byte_offset: 0,
            },
            crate::TensorIdentity {
                base_id: id.clone(),
                leaf_id: if tracked
                    && ordinal < optimizer.parameters * optimizer.kind.state_inputs()
                {
                    Some(id.clone())
                } else {
                    None
                },
                view_recipe: crate::ViewRecipe::Identity,
            },
        ));
    }

    crate::Fixture::new(bases, tensors)
}
