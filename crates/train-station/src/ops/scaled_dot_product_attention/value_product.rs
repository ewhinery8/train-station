//! Small F64 attention products retain the native two-term probability adjoint.

use crate::execution::Value;
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveRequirements, SaveSet, SavedOrigin, SavedValue,
};
use crate::kernel::{Kernel, KernelFeature, KernelIdentity, KernelSpec};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::ops::add::AddBody;
use crate::ops::matmul::{Matmul, MatmulF64CpuKernel};
use crate::ops::mul::MulBody;
use crate::ops::shared::adjoint::schedule::{RowWork, checkout_for, for_rows, publish_checked};
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::lanes::F64x1;
use crate::ops::shared::simd::{Isa, SpecialistReg, register_specialist};
use crate::ops::shared::span::ReadSpan;
use crate::{
    BuiltinCpuProvider, ErrorKind, F64_DTYPE, HigherOrderVjp, Layout, ProviderIdentity,
    RuntimeBuilder, Tensor, TensorError,
};

const IDENTITY: OperationIdentity = OperationIdentity {
    name: "attention_value_product",
    version: "1.0.0",
};
const DTYPES: &[crate::dtype::DtypeIdentity] = &[F64_DTYPE.identity()];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct ValueProduct;

pub(super) fn product(
    probabilities: &Tensor,
    value: &Tensor,
    enable_gqa: bool,
) -> Result<Tensor, TensorError> {
    if !enable_gqa
        && probabilities.dtype() == &F64_DTYPE
        && small_shape(probabilities.shape(), value.shape())
    {
        probabilities.apply_inputs(ValueProduct, &[value])
    } else {
        super::grouped::product(probabilities, value, enable_gqa)
    }
}

fn small_shape(left: &[usize], right: &[usize]) -> bool {
    matches!(left, [2 | 3, 2 | 3]) && matches!(right, [2 | 3, 2]) && left[1] == right[0]
}

impl Operation for ValueProduct {
    const FAILURE: crate::FailureBehavior = crate::FailureBehavior::ContentTotal;
    type Attributes = Matmul;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Matmul {
        const ATTRIBUTES: Matmul = Matmul::new(false, false);
        &ATTRIBUTES
    }

    fn infer(
        attributes: &Matmul,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if inputs.len() != 2 || !small_shape(inputs[0].shape(), inputs[1].shape()) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "attention value product requires two or three queries and keys, value width two",
            ));
        }
        Matmul::infer(attributes, inputs)
    }

    fn key(attributes: &Matmul) -> Option<OperationKey> {
        Matmul::key(attributes)
    }
}

impl Differentiation for ValueProduct {
    const SAVE: SaveRequirements = <Matmul as Differentiation>::SAVE;
    const EDGES: SaveSet = <Matmul as Differentiation>::EDGES;
    const REQUESTED: Option<RequestedDifferentiation<Matmul>> = Some(RequestedDifferentiation {
        save: <Matmul as Differentiation>::REQUESTED.unwrap().save,
        vjp: requested,
    });
    const HIGHER_ORDER: bool = true;

    fn vjp_graph(
        _: &Matmul,
        request: HigherOrderVjp<'_>,
    ) -> Result<Vec<InputGradient>, TensorError> {
        let seed = &request.cotangents()[0];
        request.map(|ordinal| {
            if ordinal == 0 {
                probability_graph(seed, &request.tensor(SavedOrigin::input(1))?)
            } else {
                // This rank-two domain has no vector projection or batch unbroadcast.
                request
                    .tensor(SavedOrigin::input(0))?
                    .transpose(-1, -2)?
                    .matmul(seed)
            }
        })
    }

    fn vjp(_: &Matmul, saved: &[SavedValue], seeds: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
        Ok(requested(
            &Matmul::new(false, false),
            RequestedVjp::new(RequestedInputs::from_ordinals(&[0, 1]), saved, seeds),
        )?
        .into_iter()
        .map(|partial| partial.gradient)
        .collect())
    }
}

fn requested(
    attributes: &Matmul,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let mut gradients = Vec::with_capacity(request.demand().len());

    if request.demand().contains(0) {
        gradients.push(InputGradient {
            input_ordinal: 0,
            gradient: probability_gradient(
                &request.cotangents()[0],
                &request
                    .saved(SavedOrigin::input(1))
                    .expect("value save")
                    .tensor()?,
            )?,
        });
    }

    if request.demand().contains(1) {
        let right = RequestedVjp::new(
            RequestedInputs::from_ordinals(&[1]),
            request.saves(),
            request.cotangents(),
        );
        gradients.extend((<Matmul as Differentiation>::REQUESTED.unwrap().vjp)(
            attributes, right,
        )?);
    }

    Ok(gradients)
}

fn probability_gradient(seed: &Tensor, value: &Tensor) -> Result<Tensor, TensorError> {
    let runtime = seed.value().runtime();
    let seed_lease = Value::realize(seed.value())?;
    let value_lease = Value::realize(value.value())?;
    let seed_read = ReadSpan::<f64>::new(seed_lease.as_ptr(), seed.layout());
    let value_read = ReadSpan::<f64>::new(value_lease.as_ptr(), value.layout());

    let shape = [seed.shape()[0], value.shape()[0]];
    let mut checked = checkout_for::<f64>(runtime, &shape, seed.value().dtype())?;
    let output = Output(checked.allocation.as_mut_ptr().cast::<f64>());

    // At most nine outputs: the existing admission owner needs no packing or temporary.
    for_rows(
        RowWork {
            runtime,
            jobs: shape[0],
            elements: shape[0] * shape[1],
            bytes: (24 * shape[0] * shape[1] + 16 * shape[0]) as u64,
            flops_per_element: 4,
            kernel_name: "attention_probability_adjoint_f64_cpu",
        },
        |row| {
            let first_seed = F64x1(seed_read.get(row * 2));
            let second_seed = F64x1(seed_read.get(row * 2 + 1));

            for column in 0..shape[1] {
                let first = MulBody.apply_f64(first_seed, F64x1(value_read.get(column * 2)));
                let second = MulBody.apply_f64(second_seed, F64x1(value_read.get(column * 2 + 1)));
                let sum = AddBody.apply_f64(AddBody.apply_f64(F64x1(0.0), first), second);
                output.write(row * shape[1] + column, sum.0);
            }
        },
    )?;

    Ok(publish_checked(runtime, checked))
}

#[derive(Debug)]
struct Output(*mut f64);

// SAFETY: the checked allocation survives the join; each worker owns disjoint rows.
unsafe impl Sync for Output {}

impl Output {
    fn write(&self, index: usize, value: f64) {
        // SAFETY: for_rows assigns this exclusive slot within the checked dense output.
        unsafe { self.0.add(index).write(value) };
    }
}

fn probability_graph(seed: &Tensor, value: &Tensor) -> Result<Tensor, TensorError> {
    let first = seed
        .narrow(1, 0, 1)?
        .mul(&value.narrow(1, 0, 1)?.transpose(0, 1)?)?;
    let second = seed
        .narrow(1, 1, 1)?
        .mul(&value.narrow(1, 1, 1)?.transpose(0, 1)?)?;
    super::kernels::dtyped::scalar(seed, &F64_DTYPE, 0.0)?
        .add(&first)?
        .add(&second)
}

pub(super) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<ValueProduct>(OperationSpec {
        identity: IDENTITY,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(DTYPES),
            devices: DeviceDomain::OneOf(crate::ops::shared::predicate::CPU_DEVICES),
            ranks: RankConstraint::Inclusive { min: 2, max: 2 },
        },
        effects: EffectSet::PURE,
        failure: ValueProduct::FAILURE,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        spec(
            "attention_value_product_f64_cpu_scalar",
            crate::kernel::DEFAULT_KERNEL_PRIORITY - 1,
        ),
        MatmulF64CpuKernel::<0>,
    )?;
    register(
        builder,
        Isa::Sse,
        (
            "attention_value_product_f64_cpu_sse",
            MatmulF64CpuKernel::<1>,
        ),
    )?;
    register(
        builder,
        Isa::Avx2,
        (
            "attention_value_product_f64_cpu_avx2",
            MatmulF64CpuKernel::<2>,
        ),
    )?;
    register(
        builder,
        Isa::Avx512,
        (
            "attention_value_product_f64_cpu_avx512",
            MatmulF64CpuKernel::<3>,
        ),
    )?;

    builder.register_differentiation::<ValueProduct>()
}

fn register<K: Kernel<Attributes = Matmul>>(
    builder: &mut RuntimeBuilder,
    isa: Isa,
    (name, kernel): (&'static str, K),
) -> Result<(), TensorError> {
    register_specialist(
        builder,
        SpecialistReg {
            spec: spec(name, isa.priority() + 1),
            kernel,
            feature: if isa == Isa::Avx2 {
                KernelFeature::new("fma")
            } else {
                isa.feature()
            },
        },
    )
}

fn spec(name: &'static str, priority: i32) -> KernelSpec {
    KernelSpec {
        operation: IDENTITY,
        identity: KernelIdentity {
            name,
            version: "1.0.0",
        },
        priority,
        provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
    }
}
