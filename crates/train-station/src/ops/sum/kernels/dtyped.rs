//! Catalogued explicit-dtype reductions, scans and row normalization.

use crate::dtype::{DtypeIdentity, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, reduction_tree,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

pub(crate) const SUM: u8 = 0;
pub(crate) const MEAN: u8 = 1;
pub(crate) const PRODUCT: u8 = 2;
pub(crate) const CUMSUM: u8 = 3;
pub(crate) const CUMPROD: u8 = 4;
pub(crate) const NORM: u8 = 5;
pub(crate) const SOFTMAX: u8 = 6;
pub(crate) const LOG_SOFTMAX: u8 = 7;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Request {
    pub(in crate::ops::sum) options: ReduceOptions,
    pub(in crate::ops::sum) dtype: DtypeIdentity,
    power: u32,
}

impl Request {
    pub(crate) fn new(options: &ReduceOptions, dtype: DtypeIdentity, power: f32) -> Self {
        let mut options = options.clone();
        options.dtype = None;
        Self {
            options,
            dtype,
            power: power.to_bits(),
        }
    }

    #[inline]
    pub(in crate::ops::sum) fn dim(&self) -> isize {
        self.options.dims()[0]
    }
    #[inline]
    pub(in crate::ops::sum) const fn power(&self) -> f32 {
        f32::from_bits(self.power)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct DtypeReduction<const KIND: u8>(Request);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
struct DtypeKernel<const KIND: u8>;

impl<const KIND: u8> Operation for DtypeReduction<KIND> {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = Request;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Request {
        &self.0
    }

    fn infer(
        request: &Request,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        infer::<KIND>(request, inputs)
    }

    fn key(request: &Request) -> Option<OperationKey> {
        let mut options = request.options.clone();
        options.dtype = Some(request.dtype);
        let mut bytes = options.encode();
        bytes.extend(request.power.to_le_bytes());
        Some(OperationKey::new(bytes))
    }
}

pub(crate) fn infer<const KIND: u8>(
    request: &Request,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let [input] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "dtype reduction requires one input",
        ));
    };

    let source = NumericKind::from_identity(input.dtype).ok_or_else(|| {
        TensorError::new(
            ErrorKind::Dtype,
            "dtype reduction requires a built-in input dtype",
        )
    })?;
    let target = NumericKind::from_identity(request.dtype)
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "unknown requested reduction dtype"))?;

    if input.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            "dtype reduction requires cpu",
        ));
    }

    if KIND == MEAN && !target.dtype().caps().is_differentiable() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "mean dtype must be floating or complex",
        ));
    }

    if matches!(KIND, SOFTMAX | LOG_SOFTMAX) && !real_float(target) {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "normalization dtype must be real floating",
        ));
    }

    let output = if KIND == NORM {
        norm_output(source, target).ok_or_else(|| {
            TensorError::new(
                ErrorKind::Dtype,
                "norm dtype must be real floating for real inputs, or non-narrowing complex for complex inputs",
            )
        })?
    } else {
        target
    };

    if matches!(KIND, CUMSUM | CUMPROD) && target == NumericKind::Bool {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "scan dtype cannot be bool",
        ));
    }

    let shape = if matches!(KIND, CUMSUM | CUMPROD | SOFTMAX | LOG_SOFTMAX) {
        crate::layout::wrap_dim(request.dim(), input.rank())?;
        input.shape().to_vec().into_boxed_slice()
    } else {
        let plan = Reduction::prepare(input.shape(), &request.options)?;
        if KIND == NORM {
            if request.power().is_nan() {
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    "norm order is not a real number",
                ));
            }
            if plan.reduced_extent() == 0 && crate::ops::norm::lacks_identity(request.power()) {
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    "norm of an empty reduction has no identity",
                ));
            }
        }
        plan.output_shape().into()
    };

    let layout = Layout::from_shape(&shape, output.dtype().element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        output.dtype().identity(),
        layout,
        CPU_DEVICE,
    )))
}

impl<const KIND: u8> Differentiation for DtypeReduction<KIND> {
    const SAVE: SaveRequirements = SaveRequirements::new(
        if matches!(KIND, PRODUCT | CUMPROD | NORM) {
            SaveSet::all(1)
        } else {
            SaveSet::none(1)
        },
        if matches!(KIND, CUMPROD | NORM | SOFTMAX | LOG_SOFTMAX) {
            SaveSet::all(1)
        } else {
            SaveSet::none(1)
        },
    );
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        request: &Request,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        crate::ops::sum::backward::dtype::vjp::<KIND>(request, saved, cotangents)
    }
}

// SAFETY: inference validates built-in source/target encodings and CPU layouts;
// conversion tiles read initialized logical elements, and joined rows fully initialize
// disjoint fresh output slots. Empty reductions write their identities without reading input.
unsafe impl<const KIND: u8> Kernel for DtypeKernel<KIND> {
    type Attributes = Request;

    fn supports(&self, request: &Request, signature: KernelSignature<'_>) -> bool {
        let ([input], [output]) = (signature.inputs, signature.outputs) else {
            return false;
        };
        let Some(source) = NumericKind::from_identity(input.dtype) else {
            return false;
        };
        let Some(target) = NumericKind::from_identity(output.dtype) else {
            return false;
        };
        let matches_dtype = if KIND == NORM {
            NumericKind::from_identity(request.dtype)
                .is_some_and(|requested| norm_output(source, requested) == Some(target))
        } else {
            output.dtype == request.dtype
        };

        input.device == CPU_DEVICE
            && output.device == CPU_DEVICE
            && input.layout.element_stride() == source.dtype().element_stride()
            && matches_dtype
            && output.layout.element_stride() == target.dtype().element_stride()
            && output.layout.is_contiguous()
            && (KIND != MEAN || target.dtype().caps().is_differentiable())
            && (!matches!(KIND, SOFTMAX | LOG_SOFTMAX) || real_float(target))
            && (!matches!(KIND, CUMSUM | CUMPROD) || target != NumericKind::Bool)
            && if matches!(KIND, CUMSUM | CUMPROD | SOFTMAX | LOG_SOFTMAX) {
                input.shape() == output.shape()
                    && crate::layout::wrap_dim(request.dim(), input.rank()).is_ok()
            } else {
                Reduction::prepare(input.shape(), &request.options).is_ok_and(|plan| {
                    plan.output_shape() == output.shape()
                        && (KIND != NORM
                            || (!request.power().is_nan()
                                && !(plan.reduced_extent() == 0
                                    && crate::ops::norm::lacks_identity(request.power()))))
                })
            }
    }

    fn configurations(&self, _: &Request, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        reduction_tree(query, IsaLane::Scalar)
    }

    fn run(
        &self,
        request: &Request,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        super::dtype_cpu::execute::<KIND>(request, &mut call)
    }
}

pub(crate) fn apply<const KIND: u8>(
    input: &Tensor,
    (options, dtype): (&ReduceOptions, DtypeIdentity),
    power: f32,
) -> Result<Tensor, TensorError> {
    let _guard = NumericKind::from_identity(dtype)
        .is_some_and(|kind| !kind.dtype().caps().is_differentiable())
        .then(crate::gradtrack::no_grad);
    input.apply(DtypeReduction::<KIND>(Request::new(options, dtype, power)))
}

pub(in crate::ops::sum) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_one::<SUM>(builder, "sum_dtype", "sum_dtype_cpu_scalar")?;
    install_one::<MEAN>(builder, "mean_dtype", "mean_dtype_cpu_scalar")?;
    install_one::<PRODUCT>(builder, "product_dtype", "product_dtype_cpu_scalar")?;
    install_one::<CUMSUM>(builder, "cumsum_dtype", "cumsum_dtype_cpu_scalar")?;
    install_one::<CUMPROD>(builder, "cumprod_dtype", "cumprod_dtype_cpu_scalar")?;
    install_one::<NORM>(builder, "norm_dtype", "norm_dtype_cpu_scalar")?;
    install_one::<SOFTMAX>(builder, "softmax_dtype", "softmax_dtype_cpu_scalar")?;
    install_one::<LOG_SOFTMAX>(builder, "log_softmax_dtype", "log_softmax_dtype_cpu_scalar")
}

fn install_one<const KIND: u8>(
    builder: &mut RuntimeBuilder,
    name: &'static str,
    kernel: &'static str,
) -> Result<(), TensorError> {
    let identity = OperationIdentity {
        name,
        version: "1.0.0",
    };

    builder.register_operation::<DtypeReduction<KIND>>(OperationSpec {
        identity,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: identity,
            identity: KernelIdentity {
                name: kernel,
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        DtypeKernel::<KIND>,
    )?;

    builder.register_differentiation::<DtypeReduction<KIND>>()
}

/// Adds explicit-dtype handling to an existing option-bearing operation, ahead of
/// its legacy candidates. The request mapper runs only at operation/tile boundaries.
pub(crate) fn install_options<A: Clone + Send + Sync + 'static, const KIND: u8>(
    builder: &mut RuntimeBuilder,
    names: (OperationIdentity, &'static str),
    request: fn(&A) -> Option<Request>,
) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation: names.0,
            identity: KernelIdentity {
                name: names.1,
                version: "1.0.0",
            },
            priority: i32::MAX - 1,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        OptionsKernel::<A, KIND> { request },
    )
}

struct OptionsKernel<A, const KIND: u8> {
    request: fn(&A) -> Option<Request>,
}

// SAFETY: the dtype kernel proves all layouts and encodings; mapping changes
// attributes only and the same kernel owns initialization and joined row execution.
unsafe impl<A: Clone + Send + Sync + 'static, const KIND: u8> Kernel for OptionsKernel<A, KIND> {
    type Attributes = A;
    fn supports(&self, attributes: &A, signature: KernelSignature<'_>) -> bool {
        (self.request)(attributes)
            .is_some_and(|request| DtypeKernel::<KIND>.supports(&request, signature))
    }
    fn configurations(&self, _: &A, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        reduction_tree(query, IsaLane::Scalar)
    }
    fn run(&self, attributes: &A, call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        DtypeKernel::<KIND>.run(
            &(self.request)(attributes).expect("admitted dtype options"),
            call,
        )
    }
}

pub(crate) fn reduction_request(options: &ReduceOptions) -> Option<Request> {
    options
        .dtype()
        .map(|dtype| Request::new(options, dtype, 0.0))
}

pub(crate) fn norm_request(options: &crate::ops::norm::NormOptions) -> Option<Request> {
    options
        .dtype()
        .map(|dtype| Request::new(&options.reduce(), dtype, options.p()))
}

#[inline]
const fn real_float(kind: NumericKind) -> bool {
    matches!(
        kind,
        NumericKind::F32 | NumericKind::F64 | NumericKind::F16 | NumericKind::Bf16
    )
}

fn norm_output(source: NumericKind, requested: NumericKind) -> Option<NumericKind> {
    match (source, requested) {
        (NumericKind::C64, NumericKind::C64) => Some(NumericKind::F32),
        (NumericKind::C64 | NumericKind::C128, NumericKind::C128) => Some(NumericKind::F64),
        (NumericKind::C64 | NumericKind::C128, _) => None,
        (_, target) if real_float(target) => Some(target),
        _ => None,
    }
}
