//! One pass for the requested `pow` partials.
//!
//! F32 both-slot stays on the dedicated tangent kernel. This module is the F64,
//! half, and complex both-slot body. A false demand flag does not evaluate that partial.

#![allow(clippy::too_many_arguments)]

use super::backward::complex_adjoint::{base_tangent, exponent_tangent};
use super::kernels::dtyped::{BaseTangent, ExponentTangent};
use crate::dtype::{C64, C128, C128_DTYPE, Complex, Half};
use crate::error::TensorError;
use crate::execution::Value;
use crate::kernel::partition_contiguous;
use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::adjoint::pointwise::{
    FusedPair, PairDemand, PairGradients, fused_pair_dtyped, pointwise_schedule,
};
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, checkout_for, elementwise_force, publish_checked, take_adjoint_panic,
};
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::index_lines::{Channels, Segments};
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::small::Small;
use crate::ops::shared::span::SpanClass;
use crate::runtime::TeamGrant;
use crate::tensor::Tensor;

/// F64 or half partials at the seed shape. `demand` selects the slots.
pub(super) fn real_slots(
    seed: &Tensor,
    base: &Tensor,
    exponent: &Tensor,
    demand: PairDemand,
) -> Result<PairGradients, TensorError> {
    fused_pair_dtyped(RealSlots, demand, (seed, base, exponent))
}

/// Both complex partials at the seed shape, from one read of each operand.
pub(super) fn complex_slots(
    seed: &Tensor,
    base: &Tensor,
    exponent: &Tensor,
) -> Result<(Tensor, Tensor), TensorError> {
    let base = base.expand(seed.shape())?;
    let exponent = exponent.expand(seed.shape())?;

    if seed.dtype().identity() == C128_DTYPE.identity() {
        launch_complex::<C128>(seed, &base, &exponent)
    } else {
        launch_complex::<C64>(seed, &base, &exponent)
    }
}

#[derive(Clone, Copy)]
struct RealSlots;

impl FusedPair for RealSlots {
    #[inline(always)]
    fn pair_f32<L: Lanes, const LEFT: bool, const RIGHT: bool>(
        self,
        seed: L,
        base: L,
        exponent: L,
    ) -> (L, L) {
        let base_gradient = if LEFT {
            super::body::pow_base_tangent(seed, base, exponent)
        } else {
            L::splat(0.0)
        };

        let exponent_gradient = if RIGHT {
            let result = super::body::pow_lanes(base, exponent);
            super::body::pow_exponent_tangent(seed, (base, exponent, result))
        } else {
            L::splat(0.0)
        };

        (base_gradient, exponent_gradient)
    }

    #[inline(always)]
    fn pair_f64<
        L: crate::ops::shared::lane_ops::LaneOps<Elem = f64> + crate::ops::shared::lanes::WideLanes,
        const LEFT: bool,
        const RIGHT: bool,
    >(
        self,
        seed: L,
        base: L,
        exponent: L,
    ) -> (L, L) {
        let base_gradient = if LEFT {
            BaseTangent.base_f64((seed, base, exponent))
        } else {
            <L as crate::ops::shared::lane_ops::LaneOps>::splat(0.0)
        };

        let exponent_gradient = if RIGHT {
            ExponentTangent.exponent_f64((seed, base, exponent))
        } else {
            <L as crate::ops::shared::lane_ops::LaneOps>::splat(0.0)
        };

        (base_gradient, exponent_gradient)
    }

    #[inline(always)]
    fn pair_half<H: Half, L: Lanes, const LEFT: bool, const RIGHT: bool>(
        self,
        seed: L,
        base: L,
        exponent: L,
    ) -> (L, L) {
        let base_gradient = if LEFT {
            BaseTangent.base_half::<H, L>((seed, base, exponent))
        } else {
            L::splat(0.0)
        };

        let exponent_gradient = if RIGHT {
            ExponentTangent.exponent_half::<H, L>((seed, base, exponent))
        } else {
            L::splat(0.0)
        };

        (base_gradient, exponent_gradient)
    }
}

fn launch_complex<C: Complex>(
    seed: &Tensor,
    base: &Tensor,
    exponent: &Tensor,
) -> Result<(Tensor, Tensor), TensorError> {
    let runtime = seed.value().runtime();
    let seed_lease = Value::realize(seed.value())?;
    let base_lease = Value::realize(base.value())?;
    let exponent_lease = Value::realize(exponent.value())?;
    let mut base_out = checkout_for::<C>(runtime, seed.shape(), seed.value().dtype())?;
    let mut exponent_out = checkout_for::<C>(runtime, seed.shape(), seed.value().dtype())?;
    let out_base = base_out.allocation.as_mut_ptr();
    let out_exponent = exponent_out.allocation.as_mut_ptr();

    let packed = [seed.layout(), base.layout(), exponent.layout()]
        .into_iter()
        .all(|layout| layout.is_contiguous() && layout.numel() == base_out.layout.numel());

    {
        let class = if packed {
            SpanClass::PackedContiguous
        } else {
            SpanClass::GeneralStrided
        };

        let layouts = [
            seed.layout(),
            base.layout(),
            exponent.layout(),
            &base_out.layout,
            &exponent_out.layout,
        ];

        let schedule = pointwise_schedule(runtime, &layouts, class, None)?;
        let ports = ComplexPorts {
            seed: seed_lease.as_ptr(),
            base: base_lease.as_ptr(),
            exponent: exponent_lease.as_ptr(),
            out_base,
            out_exponent,
            out_base_offset: base_out.layout.byte_offset() as isize,
            out_exponent_offset: exponent_out.layout.byte_offset() as isize,
            seed_layout: seed.layout(),
            base_layout: base.layout(),
            exponent_layout: exponent.layout(),
            out_layout: &base_out.layout,
            packed,
            panic_after_admit: take_adjoint_panic(),
        };

        crate::ops::shared::adjoint::schedule::bind_and_run(
            ScheduleBind {
                runtime,
                preferred: schedule.preferred(),
                candidates: schedule.stored(),
                forced: elementwise_force(runtime),
                kernel_name: "pow_complex_fused_vjp_cpu",
                kernel_version: "1.0.0",
            },
            |grant, configuration| {
                run_complex::<C>(&ports, grant, configuration.workers().max(1) as usize)
            },
        )?;
    }

    drop(exponent_lease);
    drop(base_lease);
    drop(seed_lease);

    Ok((
        publish_checked(runtime, base_out),
        publish_checked(runtime, exponent_out),
    ))
}

struct ComplexPorts<'a> {
    seed: *const u8,
    base: *const u8,
    exponent: *const u8,
    out_base: *mut u8,
    out_exponent: *mut u8,
    out_base_offset: isize,
    out_exponent_offset: isize,
    seed_layout: &'a Layout,
    base_layout: &'a Layout,
    exponent_layout: &'a Layout,
    out_layout: &'a Layout,
    packed: bool,
    panic_after_admit: bool,
}

// SAFETY: inputs stay immutable until the join. Each rank writes a disjoint output range.
unsafe impl Send for ComplexPorts<'_> {}
// SAFETY: same sharing rules as `Send`.
unsafe impl Sync for ComplexPorts<'_> {}

fn run_complex<C: Complex>(
    ports: &ComplexPorts<'_>,
    grant: &TeamGrant<'_>,
    workers: usize,
) -> Result<(), TensorError> {
    let numel = ports.out_layout.numel();
    let rank = ports.out_layout.rank();
    let mut seed_strides: Small<isize, INLINE_RANK> = Small::filled(rank, 0);
    let mut base_strides: Small<isize, INLINE_RANK> = Small::filled(rank, 0);
    let mut exponent_strides: Small<isize, INLINE_RANK> = Small::filled(rank, 0);

    fill_input_strides(
        ports.seed_layout,
        ports.out_layout.shape(),
        seed_strides.as_mut_slice(),
    );
    fill_input_strides(
        ports.base_layout,
        ports.out_layout.shape(),
        base_strides.as_mut_slice(),
    );
    fill_input_strides(
        ports.exponent_layout,
        ports.out_layout.shape(),
        exponent_strides.as_mut_slice(),
    );

    let shape = ports.out_layout.shape();
    let bases = [
        ports.seed_layout.byte_offset() as isize,
        ports.base_layout.byte_offset() as isize,
        ports.exponent_layout.byte_offset() as isize,
    ];

    grant.run(|rank| {
        #[cfg(test)]
        crate::runtime::note_numeric_affinity();

        if ports.panic_after_admit && rank == 0 {
            panic!("adjoint worker");
        }
        if rank >= workers || numel == 0 {
            return;
        }

        let channels = Channels {
            shape,
            strides: [
                seed_strides.as_slice(),
                base_strides.as_slice(),
                exponent_strides.as_slice(),
            ],
            bases,
        };

        let (start, end) = partition_contiguous(numel, rank, workers);
        write_range::<C>(ports, &channels, start, end);
    })
}

fn write_range<C: Complex>(
    ports: &ComplexPorts<'_>,
    channels: &Channels<'_, 3>,
    start: usize,
    end: usize,
) {
    if start >= end {
        return;
    }

    let width = size_of::<C>() as isize;
    if ports.packed {
        for index in start..end {
            let offset = (index * size_of::<C>()) as isize;
            store_pair::<C>(
                ports,
                index as isize * width,
                load_complex(ports.seed, channels.bases[0] + offset),
                load_complex(ports.base, channels.bases[1] + offset),
                load_complex(ports.exponent, channels.bases[2] + offset),
            );
        }
        return;
    }

    let mut cursor = Segments::at(*channels, start);
    let steps = cursor.steps();
    let mut index = start;
    while index < end {
        let run = cursor.next(end - index);
        for lane in 0..run.len {
            store_pair::<C>(
                ports,
                (index + lane) as isize * width,
                load_complex(ports.seed, run.offsets[0] + lane as isize * steps[0]),
                load_complex(ports.base, run.offsets[1] + lane as isize * steps[1]),
                load_complex(ports.exponent, run.offsets[2] + lane as isize * steps[2]),
            );
        }
        index += run.len;
    }
}

fn store_pair<C: Complex>(ports: &ComplexPorts<'_>, element: isize, seed: C, base: C, exponent: C) {
    // SAFETY: each rank owns a disjoint dense output range. Inputs are live complex values.
    unsafe {
        ports
            .out_base
            .wrapping_offset(ports.out_base_offset + element)
            .cast::<C>()
            .write_unaligned(base_tangent(seed, base, exponent));
        ports
            .out_exponent
            .wrapping_offset(ports.out_exponent_offset + element)
            .cast::<C>()
            .write_unaligned(exponent_tangent(seed, base, exponent));
    }
}

fn load_complex<C: Complex>(pointer: *const u8, offset: isize) -> C {
    // SAFETY: `offset` addresses one initialized native complex value in `pointer`'s allocation.
    unsafe { pointer.wrapping_offset(offset).cast::<C>().read_unaligned() }
}
