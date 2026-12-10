//! Moment VJPs. Saves keep input precision; std also keeps its published output.
//! Half arithmetic stays in F32 until the single gradient store.

use crate::dtype::{Bf16, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::{
    InputGradient, RequestedDifferentiation, RequestedVjp, SaveKind, SavedOrigin, SavedValue,
};
use crate::layout::Layout;
use crate::ops::shared::adjoint::pointwise::preferred_isa;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::reduction::Reduction;
use crate::ops::shared::reduction::family::first_cotangent;
use crate::ops::shared::row_walk::RowSource;
use crate::ops::shared::simd::Isa;
use crate::ops::var::VarOptions;
use crate::ops::var::kernels::typed_leaf::MomentRow;
use crate::ops::var::storage::{MomentFloat, MomentOutput, MomentStorage, read_layout};
use crate::tensor::Tensor;
pub(super) mod vjp_lanes;

pub(crate) const fn requested<const STD: bool>() -> RequestedDifferentiation<VarOptions> {
    RequestedDifferentiation {
        save: |_, demand, origin| {
            if demand.contains(0)
                && (origin == SavedOrigin::input(0) || (STD && origin == SavedOrigin::output(0)))
            {
                SaveKind::Tensor
            } else {
                SaveKind::None
            }
        },
        vjp: requested_vjp::<STD>,
    }
}

fn requested_vjp<const STD: bool>(
    options: &VarOptions,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }

    let input = request
        .saved(SavedOrigin::input(0))
        .expect("requested moment input")
        .tensor()?;

    let output = if STD {
        Some(
            request
                .saved(SavedOrigin::output(0))
                .expect("requested std output")
                .tensor()?,
        )
    } else {
        None
    };

    let seed = first_cotangent(request.cotangents(), "variance")?;
    let gradient = dispatch::<STD>(options, (&input, output.as_ref(), seed))?;

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient,
    }])
}

pub(super) fn moment_vjp<const STD: bool>(
    options: &VarOptions,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let seed = first_cotangent(cotangents, "variance")?;
    let input = saved
        .iter()
        .find(|value| value.origin() == SavedOrigin::input(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "variance input is missing"))?
        .tensor()?;

    let output = if STD {
        Some(
            saved
                .iter()
                .find(|value| value.origin() == SavedOrigin::output(0))
                .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "std output is missing"))?
                .tensor()?,
        )
    } else {
        None
    };

    dispatch::<STD>(options, (&input, output.as_ref(), seed)).map(|gradient| vec![gradient])
}

fn dispatch<const STD: bool>(
    options: &VarOptions,
    operands: (&Tensor, Option<&Tensor>, &Tensor),
) -> Result<Tensor, TensorError> {
    let dtype = operands.0.dtype().identity();

    if crate::ops::shared::complex::dtype(dtype).is_some() {
        return super::kernels::complex::gradient::<STD>(options, operands);
    }

    if dtype == F32_DTYPE.identity() {
        run::<f32>(options, operands)
    } else if dtype == F64_DTYPE.identity() {
        run::<f64>(options, operands)
    } else if dtype == F16_DTYPE.identity() {
        run::<F16>(options, operands)
    } else {
        run::<Bf16>(options, operands)
    }
}

fn run<E: MomentStorage>(
    options: &VarOptions,
    (input, output, seed): (&Tensor, Option<&Tensor>, &Tensor),
) -> Result<Tensor, TensorError> {
    let plan = Reduction::prepare(input.shape(), &options.reduce())?;
    let input_lease = Value::realize(input.value())?;
    let seed_lease = Value::realize(seed.value())?;
    let output_lease = output
        .map(|tensor| Value::realize(tensor.value()))
        .transpose()?;
    let runtime = input.value().runtime();
    let mut checked = checkout_for::<E>(runtime, input.shape(), input.value().dtype())?;

    if plan.output_count() > 0 && plan.reduced_extent() > 0 {
        let source = RowSource {
            ptr: input_lease.as_ptr(),
            layout: input.layout(),
            plan: &plan,
        };

        write_moment::<E>(MomentWrite {
            source,
            seed: (seed_lease.as_ptr(), seed.layout()),
            output: output_lease
                .as_ref()
                .zip(output)
                .map(|(lease, tensor)| (lease.as_ptr(), tensor.layout())),
            destination: MomentOutput(checked.allocation.as_mut_ptr()),
            correction: options.correction(),
            whole_tensor: options.dims().is_empty() || input.shape().is_empty(),
            isa: preferred_isa(runtime),
        });
    }

    drop(output_lease);
    drop(seed_lease);
    drop(input_lease);

    Ok(publish_checked(runtime, checked))
}

struct MomentWrite<'a> {
    source: RowSource<'a>,
    seed: (*const u8, &'a Layout),
    output: Option<(*const u8, &'a Layout)>,
    destination: MomentOutput,
    correction: usize,
    whole_tensor: bool,
    isa: Option<Isa>,
}

fn write_moment<E: MomentStorage>(job: MomentWrite<'_>) {
    let plan = job.source.plan;
    let extent = plan.reduced_extent();

    for row in 0..plan.output_count() {
        let scale = read_layout::<E>(job.seed.0, job.seed.1, row);
        let leaf = MomentRow::<E>::new(job.source, row, job.isa);
        let mean = leaf.mean();
        let std = job
            .output
            .map(|(pointer, layout)| read_layout::<E>(pointer, layout, row));
        let seed = std.map_or(scale, |std| std_seed(scale, std));

        // Whole-tensor nonpositive degrees of freedom use ATen's limit, not `2 / dof`.
        let center = self::vjp_lanes::center(extent, job.correction, job.whole_tensor, mean, seed);
        self::vjp_lanes::write_row(&leaf, job.destination, center, job.isa);
    }
}

fn std_seed<F: MomentFloat>(seed: F, std: F) -> F {
    if std == F::ZERO {
        return F::ZERO;
    }

    seed / (std * F::from_f64(2.0))
}
