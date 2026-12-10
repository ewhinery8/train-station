//! One pass over a seed and two operands, writing the requested partials.
//!
//! A single requested slot does not evaluate the other partial. Both slots share
//! the three loads; each partial keeps the formula of its separate body.

use crate::dtype::{BF16_DTYPE, F16_DTYPE, F64_DTYPE};
use crate::error::TensorError;
use crate::execution::Value;
use crate::layout::Layout;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, checkout_for, elementwise_force, publish_checked, take_adjoint_panic,
};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::span::SpanClass;
use crate::tensor::Tensor;

use super::{pointwise_schedule, preferred_isa};

mod walk;

/// Which partials to compute. At least one flag is set.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct PairDemand {
    pub left: bool,
    pub right: bool,
}

/// Gradients at the seed shape, before unbroadcast.
pub(crate) enum PairGradients {
    Left(Tensor),
    Right(Tensor),
    Both(Tensor, Tensor),
}

impl PairGradients {
    #[inline]
    pub(crate) fn both(self) -> (Tensor, Tensor) {
        match self {
            Self::Both(left, right) => (left, right),
            Self::Left(_) | Self::Right(_) => {
                unreachable!("both gradient slots were requested")
            }
        }
    }
}

/// Lane formulas for one fused pair. Each method is the storage dtype's body.
pub(crate) trait FusedPair: Copy + Send + Sync + 'static {
    fn pair_f32<L: Lanes, const LEFT: bool, const RIGHT: bool>(
        self,
        seed: L,
        left: L,
        right: L,
    ) -> (L, L);

    fn pair_f64<
        L: LaneOps<Elem = f64> + crate::ops::shared::lanes::WideLanes,
        const LEFT: bool,
        const RIGHT: bool,
    >(
        self,
        seed: L,
        left: L,
        right: L,
    ) -> (L, L);

    fn pair_half<H: crate::dtype::Half, L: Lanes, const LEFT: bool, const RIGHT: bool>(
        self,
        seed: L,
        left: L,
        right: L,
    ) -> (L, L);
}

/// Expand `left` and `right` to the seed, then write the requested partials.
///
/// # Errors
///
/// Shape, dtype, or device failures from expand, checkout, or the team admission.
pub(crate) fn fused_pair_dtyped<B: FusedPair>(
    body: B,
    demand: PairDemand,
    operands: (&Tensor, &Tensor, &Tensor),
) -> Result<PairGradients, TensorError> {
    let (seed, left, right) = operands;
    let left = left.expand(seed.shape())?;
    let right = right.expand(seed.shape())?;

    if demand.left && demand.right {
        let (left_grad, right_grad) = launch::<B, true, true>(body, (seed, &left, &right))?;
        return Ok(PairGradients::Both(
            required(left_grad),
            required(right_grad),
        ));
    }

    if demand.left {
        let (left_grad, _) = launch::<B, true, false>(body, (seed, &left, &right))?;
        return Ok(PairGradients::Left(required(left_grad)));
    }

    if demand.right {
        let (_, right_grad) = launch::<B, false, true>(body, (seed, &left, &right))?;
        return Ok(PairGradients::Right(required(right_grad)));
    }

    unreachable!("a fused pair has at least one requested slot")
}

#[inline]
fn required(gradient: Option<Tensor>) -> Tensor {
    match gradient {
        Some(gradient) => gradient,
        None => unreachable!("requested gradient slot was not written"),
    }
}

fn launch<B: FusedPair, const LEFT: bool, const RIGHT: bool>(
    body: B,
    operands: (&Tensor, &Tensor, &Tensor),
) -> Result<(Option<Tensor>, Option<Tensor>), TensorError> {
    let identity = operands.0.dtype().identity();
    if identity == F64_DTYPE.identity() {
        launch_engine::<B, walk::F64Engine, LEFT, RIGHT>(body, operands)
    } else if identity == F16_DTYPE.identity() {
        launch_engine::<B, walk::HalfEngine<crate::dtype::F16>, LEFT, RIGHT>(body, operands)
    } else if identity == BF16_DTYPE.identity() {
        launch_engine::<B, walk::HalfEngine<crate::dtype::Bf16>, LEFT, RIGHT>(body, operands)
    } else {
        launch_engine::<B, walk::F32Engine, LEFT, RIGHT>(body, operands)
    }
}

fn launch_engine<B, E, const LEFT: bool, const RIGHT: bool>(
    body: B,
    operands: (&Tensor, &Tensor, &Tensor),
) -> Result<(Option<Tensor>, Option<Tensor>), TensorError>
where
    B: FusedPair,
    E: walk::Engine,
{
    let (seed, left, right) = operands;
    let runtime = seed.value().runtime();
    let seed_lease = Value::realize(seed.value())?;
    let left_lease = Value::realize(left.value())?;
    let right_lease = Value::realize(right.value())?;

    let mut left_out = if LEFT {
        Some(checkout_for::<E::Elem>(
            runtime,
            seed.shape(),
            seed.value().dtype(),
        )?)
    } else {
        None
    };
    let mut right_out = if RIGHT {
        Some(checkout_for::<E::Elem>(
            runtime,
            seed.shape(),
            seed.value().dtype(),
        )?)
    } else {
        None
    };

    let out_left = allocation_ptr(left_out.as_mut());
    let out_right = allocation_ptr(right_out.as_mut());

    {
        let out_layout = output_layout(left_out.as_ref(), right_out.as_ref());
        let numel = out_layout.numel();

        let packed = [seed.layout(), left.layout(), right.layout()]
            .into_iter()
            .all(|layout| layout.is_contiguous() && layout.numel() == numel);

        let class = if packed {
            SpanClass::PackedContiguous
        } else {
            SpanClass::GeneralStrided
        };

        let isa = class.is_vector().then(|| preferred_isa(runtime)).flatten();
        let schedules = schedule_layouts(
            [seed.layout(), left.layout(), right.layout()],
            out_layout,
            LEFT && RIGHT,
        );
        let schedule = pointwise_schedule(runtime, schedules.as_slice(), class, isa)?;

        let ports = walk::Ports {
            seed: seed_lease.as_ptr(),
            left: left_lease.as_ptr(),
            right: right_lease.as_ptr(),
            out_left,
            out_right,
            seed_layout: seed.layout(),
            left_layout: left.layout(),
            right_layout: right.layout(),
            out_layout,
            isa,
            packed,
            panic_after_admit: take_adjoint_panic(),
        };

        crate::ops::shared::adjoint::schedule::bind_and_run(
            ScheduleBind {
                runtime,
                preferred: schedule.preferred(),
                candidates: schedule.stored(),
                forced: elementwise_force(runtime),
                kernel_name: "adjoint_fused_pair_cpu",
                kernel_version: "1.0.0",
            },
            |grant, configuration| E::run::<B, LEFT, RIGHT>(body, grant, configuration, &ports),
        )?;
    }

    drop(right_lease);
    drop(left_lease);
    drop(seed_lease);

    Ok((
        left_out.map(|checked| publish_checked(runtime, checked)),
        right_out.map(|checked| publish_checked(runtime, checked)),
    ))
}

fn allocation_ptr(
    checked: Option<&mut crate::ops::shared::adjoint::schedule::CheckedDense>,
) -> *mut u8 {
    match checked {
        Some(checked) => checked.allocation.as_mut_ptr(),
        None => std::ptr::null_mut(),
    }
}

fn output_layout<'a>(
    left: Option<&'a crate::ops::shared::adjoint::schedule::CheckedDense>,
    right: Option<&'a crate::ops::shared::adjoint::schedule::CheckedDense>,
) -> &'a Layout {
    if let Some(checked) = left {
        return &checked.layout;
    }
    &right.expect("a fused pair writes at least one slot").layout
}

fn schedule_layouts<'a>(
    inputs: [&'a Layout; 3],
    output: &'a Layout,
    both: bool,
) -> ScheduleLayouts<'a> {
    let [seed, left, right] = inputs;
    ScheduleLayouts {
        items: [seed, left, right, output, output],
        length: if both { 5 } else { 4 },
    }
}

struct ScheduleLayouts<'a> {
    items: [&'a Layout; 5],
    length: usize,
}

impl<'a> ScheduleLayouts<'a> {
    fn as_slice(&self) -> &[&'a Layout] {
        &self.items[..self.length]
    }
}
