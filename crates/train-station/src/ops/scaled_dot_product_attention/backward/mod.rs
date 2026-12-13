//! The attention adjoint's driver: saved operands, gradient checkouts and the jobs of the
//! fused passes. Only the row statistics are saved; scores are recomputed leaf by leaf.
//!
//! Every gradient element is one chain in a fixed order, whatever team runs. A query
//! gradient row continues over the batch matrices that read its query matrix, in ascending
//! batch order, and within each over the keys in ascending order. A key or value gradient
//! row continues over the batch matrices that read its matrix, in ascending batch order,
//! and within each over the query rows in ascending order. One job therefore walks every
//! batch matrix of a class: a team of at most as many workers as there are classes gives
//! each worker whole classes and runs rows and columns in one walk; a wider team forms the
//! rows first, one job per group, and then splits the columns by key range.

pub(super) mod adjoint;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod adjoint_avx2;
pub(super) mod adjoint_passes;
pub(super) mod adjoint_scratch;
mod exact;
mod mask;
mod operands;
mod passes;
pub(super) mod work;

use std::sync::atomic::{AtomicUsize, Ordering};

use self::adjoint_scratch::{Scratch, Spans};
use self::work::{Demand, PhaseWork, Teams, tiled};
use super::classes::Classes;
use super::forward::Call;
use super::kernels::cpu::{Caches, claim, plan};
use super::shape::Geometry;
use super::{Attention, MaskKind};
use crate::gradtrack::{
    InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedOriginKind,
    SavedValue,
};
use crate::ops::{
    shared::adjoint::schedule::{
        CheckedDense, ScheduleBind, bind_and_run, checkout_f32, prefer_schedule, publish_checked,
        take_adjoint_panic, zero_f32,
    },
    shared::row_walk::SyncOut,
    shared::simd::Isa,
};
use crate::tensor::Layout;
use crate::{ErrorKind, Runtime, Tensor, TensorError};
use operands::Operands;
use passes::{Frame, Pass, Team};

pub(super) const SCHEDULES: [&str; 4] = [
    "attention-vjp-serial",
    "attention-vjp-team2",
    "attention-vjp-team4",
    "attention-vjp-teamn",
];

pub(super) fn save(_: &Attention, demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if demand.is_empty() {
        SaveKind::None
    } else if origin == SavedOrigin::input(2) && demand.ordinals().all(|ordinal| ordinal == 2) {
        SaveKind::Layout
    } else if origin.kind() == SavedOriginKind::Input || origin == SavedOrigin::output(1) {
        SaveKind::Tensor
    } else {
        SaveKind::None
    }
}

pub(super) fn legacy(
    attributes: Attention,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let ordinals = [0, 1, 2, 3];
    let count = 3 + usize::from(attributes.mask == MaskKind::Float);
    let mut gradients: Vec<_> = requested(
        &attributes,
        RequestedVjp::new(
            RequestedInputs::from_ordinals(&ordinals[..count]),
            saved,
            cotangents,
        ),
    )?
    .into_iter()
    .map(|gradient| gradient.gradient)
    .collect();

    if attributes.mask == MaskKind::Bool {
        let mask = saved
            .iter()
            .find(|saved| saved.origin() == SavedOrigin::input(3))
            .ok_or_else(|| {
                TensorError::new(
                    ErrorKind::Gradient,
                    "attention Boolean mask save is missing",
                )
            })?
            .tensor()?;
        let runtime = mask.value().runtime();

        let mut zero = crate::ops::shared::adjoint::schedule::checkout_dense(
            runtime,
            mask.shape(),
            mask.value().dtype(),
        )?;
        crate::ops::shared::adjoint::schedule::zero_dense(
            zero.allocation.as_mut_ptr().cast::<crate::Bool>(),
            mask.numel(),
        );

        gradients.push(publish_checked(runtime, zero));
    }

    Ok(gradients)
}

fn forced(runtime: &Runtime) -> Option<crate::kernel::ForcedSchedule<'_>> {
    match runtime.dispatch_mode() {
        crate::kernel::DispatchMode::Force {
            configuration: Some(name),
            workers: Some(workers),
            configuration_version,
            ..
        } if name.starts_with("attention-vjp-") => Some(crate::kernel::ForcedSchedule {
            name,
            workers: *workers,
            version: configuration_version.as_deref(),
        }),
        _ => None,
    }
}

/// What one adjoint call binds its schedules from.
#[derive(Clone, Copy)]
struct Shape<'call> {
    runtime: &'call Runtime,
    geometry: Geometry<'call>,
    attributes: Attention,
    isa: Option<Isa>,
}

impl Shape<'_> {
    /// Binds a team for `pass` and runs it.
    fn run(&self, pass: &Pass<'_>, gathers: bool) -> Result<(), TensorError> {
        let Shape {
            runtime,
            geometry,
            attributes,
            isa,
        } = *self;
        let caches = Caches::detected(&runtime.cpu_hardware());
        let (key, value) = (pass.frame.key.layout, self.value_elements(pass));
        let stored = (key.numel() as u64).saturating_add(value).saturating_mul(4);
        let facts = (caches.blocking(), caches.distant(stored));
        let call = plan((geometry, attributes, isa), facts);
        let stride = Scratch::elements(&call, gathers);
        let units = pass.units.count();

        let work = |workers: u32| {
            let split = units < workers as usize;
            PhaseWork::adjoint((geometry, attributes, isa), pass.demand, split)
        };
        let candidates = work::configurations(
            runtime,
            Teams {
                names: SCHEDULES,
                work: &work,
                scratch: stride,
                blocking: call.blocking,
            },
        );
        let panics = take_adjoint_panic();

        bind_and_run(
            ScheduleBind {
                runtime,
                preferred: prefer_schedule(candidates.as_slice()),
                candidates: candidates.as_slice(),
                forced: forced(runtime),
                kernel_name: "attention_vjp_cpu_packed",
                kernel_version: "1.0.0",
            },
            |grant, configuration| {
                let workers = configuration.workers() as usize;
                let count = stride.checked_mul(workers).ok_or_else(|| {
                    TensorError::new(
                        ErrorKind::Shape,
                        "attention adjoint team workspace overflow",
                    )
                })?;
                let mut scratch = checkout_f32(runtime, &[count], self.dtype())?;
                let call = Call {
                    blocking: tiled(configuration),
                    ..call
                };
                let team = Team {
                    grant,
                    call: &call,
                    workers,
                    scratch: Spans::new(scratch.allocation.as_mut_ptr().cast(), stride),
                    panics,
                };

                if units >= workers {
                    pass.fused(&team)
                } else {
                    pass.phased(&team)
                }
            },
        )
    }

    /// Elements of the value operand, whether or not its tensor was saved.
    fn value_elements(&self, pass: &Pass<'_>) -> u64 {
        pass.frame
            .value
            .map_or(0, |value| value.layout.numel() as u64)
    }

    fn dtype(&self) -> crate::dtype::CatalogDtypeId {
        self.runtime
            .catalog()
            .lookup_dtype(crate::F32_DTYPE.identity())
            .expect("F32 attention dtype is registered")
    }

    /// Binds a team for the float-mask gradient and writes `gradient` from the formed
    /// deltas.
    fn mask(&self, frame: &Frame<'_>, gradient: (&Layout, SyncOut)) -> Result<(), TensorError> {
        let (layout, output) = gradient;
        let jobs = layout.numel();
        if jobs == 0 {
            return Ok(());
        }
        let call = plan(
            (self.geometry, self.attributes, None),
            (Caches::default().blocking(), false),
        );
        let work = |_: u32| PhaseWork::mask((self.geometry, self.attributes), jobs);
        let candidates = work::configurations(
            self.runtime,
            Teams {
                names: SCHEDULES,
                work: &work,
                scratch: 0,
                blocking: call.blocking,
            },
        );
        let panics = take_adjoint_panic();

        bind_and_run(
            ScheduleBind {
                runtime: self.runtime,
                preferred: prefer_schedule(candidates.as_slice()),
                candidates: candidates.as_slice(),
                forced: forced(self.runtime),
                kernel_name: "attention_vjp_cpu_packed",
                kernel_version: "1.0.0",
            },
            |grant, configuration| {
                let claim = claim(jobs, configuration.workers() as usize, jobs);
                let next = AtomicUsize::new(0);

                grant.run(|rank| {
                    assert!(!panics || rank != 0, "injected adjoint worker panic");
                    loop {
                        let first = next.fetch_add(claim, Ordering::Relaxed);
                        if first >= jobs {
                            break;
                        }
                        for index in first..jobs.min(first + claim) {
                            output.store(0, index, frame.mask_gradient(&call, (layout, index)));
                        }
                    }
                })
            },
        )
    }
}

pub(super) fn requested(
    attributes: &Attention,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let wanted = |ordinal: usize| request.demand().contains(ordinal);
    let demand = Demand {
        query: wanted(0),
        key: wanted(1),
        value: wanted(2),
        mask: wanted(3),
    };
    let operands = Operands::realize(attributes, request, demand.weighs())?;
    let seed = operands.seed;
    let runtime = seed.value().runtime();
    let geometry = operands.geometry();
    let dtype = seed.value().dtype();

    let mut deltas = demand
        .weighs()
        .then(|| checkout_f32(runtime, &[geometry.batches, geometry.queries], dtype))
        .transpose()?;
    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let layout = operands.gradient_layout(ordinal);
        gradients.push((ordinal, checkout_f32(runtime, layout.shape(), dtype)?));
    }

    if geometry.batches == 0 {
        // No batch matrix reads any operand: every gradient is the empty chain.
        for (_, gradient) in &mut gradients {
            zero_f32(
                gradient.allocation.as_mut_ptr().cast(),
                gradient.layout.numel(),
            );
        }
    } else {
        let shape = Shape {
            runtime,
            geometry,
            attributes: *attributes,
            isa: work::runtime_isa(runtime),
        };
        fill(&shape, (&operands, demand), (&mut deltas, &mut gradients))?;
    }

    Ok(gradients
        .into_iter()
        .map(|(input_ordinal, gradient)| InputGradient {
            input_ordinal,
            gradient: publish_checked(runtime, gradient),
        })
        .collect())
}

/// The checked-out deltas and gradients of one call.
type Outputs<'call> = (
    &'call mut Option<CheckedDense>,
    &'call mut Vec<(usize, CheckedDense)>,
);

/// Runs the fused passes, then the float-mask gradient when it is demanded.
fn fill(
    shape: &Shape<'_>,
    saved: (&Operands<'_>, Demand),
    outputs: Outputs<'_>,
) -> Result<(), TensorError> {
    let (operands, demand) = saved;
    let (deltas, gradients) = outputs;
    let prefix = shape.geometry.prefix;
    let batch = |layout: &Layout| Classes::of(prefix, &layout.shape()[..layout.rank() - 2]);

    let classes = [0, 1, 2].map(|ordinal| batch(operands.gradient_layout(ordinal)));
    let wanted = [demand.query, demand.key, demand.value];
    let joined = |ordinals: &[usize]| {
        ordinals
            .iter()
            .filter(|&&ordinal| wanted[ordinal])
            .fold(Classes::single(prefix), |joined, &ordinal| {
                joined.join(&classes[ordinal])
            })
    };
    let (units, rows, columns) = (joined(&[0, 1, 2]), joined(&[0]), joined(&[1, 2]));

    let mut targets = [None; 3];
    for (ordinal, gradient) in gradients.iter_mut() {
        if *ordinal < 3 {
            targets[*ordinal] = Some((
                gradient.allocation.as_mut_ptr().cast::<f32>(),
                &classes[*ordinal],
            ));
        }
    }

    let frame = Frame {
        prefix,
        query: operands.source(0),
        key: operands.source(1),
        value: operands.value(),
        seed: operands.seed(),
        mask: operands.mask(shape.attributes.mask),
        statistics: operands.statistics(),
        deltas: deltas.as_mut().map_or(std::ptr::null_mut(), |deltas| {
            deltas.allocation.as_mut_ptr().cast()
        }),
        targets,
    };
    let key = frame.key.layout;
    let gathers = demand.query && key.byte_strides()[key.rank() - 1] != 4;

    shape.run(
        &Pass {
            frame,
            demand,
            units: &units,
            split: (&rows, &columns),
        },
        gathers,
    )?;

    let Some((_, gradient)) = gradients.iter_mut().find(|(ordinal, _)| *ordinal == 3) else {
        return Ok(());
    };
    let output = SyncOut::new(gradient.allocation.as_mut_ptr());

    shape.mask(&frame, (&gradient.layout, output))
}
