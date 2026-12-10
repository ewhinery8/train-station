//! Tie-split scatter. The winner scan stays scalar; SIMD blends the mask.
//!
//! A lane is one output row when those rows are contiguous at every reduced step,
//! or one step of a packed row. The ISA body runs only when the runtime mask
//! includes that ISA and the row count covers its width, so one row stays scalar.
//! Half stores the original share or blank bits.

use crate::layout::Layout;
use crate::ops::min::real::{Source, better};
use crate::ops::min::tiles::Real;
use crate::ops::shared::canonical::logical_offset;
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::row_walk::logical_index;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::simd::Isa;
use crate::runtime::Runtime;

pub(super) struct Scatter<'a, E: Real> {
    pub(super) source: &'a Source<'a, E>,
    pub(super) cotangent: *const u8,
    pub(super) cotangent_layout: &'a Layout,
    pub(super) destination: *mut E,
    pub(super) minimum: bool,
    pub(super) runtime: &'a Runtime,
}

#[derive(Clone, Copy)]
struct Share<E> {
    selected: E,
    share: E,
    blank: E,
}

struct GroupGeom {
    output: usize,
    output_step: isize,
    input: Option<(usize, isize)>,
}

pub(super) fn scatter<E: Real + LaneElement>(job: &Scatter<'_, E>) {
    let rows = job.source.plan.output_count();
    let extent = job.source.plan.reduced_extent();

    if rows == 0 || extent == 0 {
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(isa) = choose::<E>(job) {
        // SAFETY: `choose` returns only an ISA present in the runtime mask.
        unsafe {
            match isa {
                Isa::Sse => drive_sse(job),
                Isa::Avx2 => drive_avx2(job),
                Isa::Avx512 => drive_avx512(job),
            }
        }
        return;
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = job.runtime;
    drive::<E, E::Scalar>(job);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn choose<E: Real + LaneElement>(job: &Scatter<'_, E>) -> Option<Isa> {
    let features = job.runtime.cpu_features();
    let rows = job.source.plan.output_count();

    // AVX2, then AVX-512, then SSE: the same preference as `Isa::priority`.
    [Isa::Avx2, Isa::Avx512, Isa::Sse].into_iter().find(|isa| {
        let width = match isa {
            Isa::Sse => E::Sse::WIDTH,
            Isa::Avx2 => E::Avx2::WIDTH,
            Isa::Avx512 => E::Avx512::WIDTH,
        };
        width > 1 && rows >= width && features.contains_isa(*isa)
    })
}

macro_rules! drive_isa {
    ($name:ident, $feature:literal, $lanes:ident) => {
        /// # Safety
        /// The named target feature is available and `job` leases cover every element.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name<E: Real + LaneElement>(job: &Scatter<'_, E>) {
            drive::<E, E::$lanes>(job);
        }
    };
}

drive_isa!(drive_sse, "sse2", Sse);
drive_isa!(drive_avx2, "avx2", Avx2);
drive_isa!(drive_avx512, "avx512f", Avx512);

#[inline(always)]
fn drive<E: Real + LaneElement, L: LaneOps<Elem = E>>(job: &Scatter<'_, E>) {
    let rows = job.source.plan.output_count();
    let extent = job.source.plan.reduced_extent();
    let mut row = 0;
    while row < rows {
        if L::WIDTH > 1
            && rows - row >= L::WIDTH
            && let Some(geom) = group_geometry(job, row, L::WIDTH)
        {
            let mut states = [share_zero(); 16];
            for (lane, state) in states.iter_mut().enumerate().take(L::WIDTH) {
                *state = prepare_row(job, row + lane);
            }
            scatter_group::<E, L>(job, (row, &geom), &states);
            row += L::WIDTH;
            continue;
        }

        let state = prepare_row(job, row);
        if L::WIDTH > 1 && job.source.packed && extent >= L::WIDTH {
            scatter_packed::<E, L>(job, row, state);
        } else {
            scatter_scalar(job, row, state);
        }
        row += 1;
    }
}

fn share_zero<E: Real>() -> Share<E> {
    let zero = E::from_number(0.0);
    Share {
        selected: zero,
        share: zero,
        blank: zero,
    }
}

fn prepare_row<E: Real>(job: &Scatter<'_, E>, row: usize) -> Share<E> {
    let mut selected = job.source.load(row, 0);
    let mut best = selected.number();
    let mut ties = usize::from(!best.is_nan());

    for step in 1..job.source.plan.reduced_extent() {
        let next = job.source.load(row, step);
        let number = next.number();
        if better(job.minimum, best, number) {
            selected = next;
            best = number;
            ties = usize::from(!best.is_nan());
        } else if number == best {
            ties += 1;
        }
    }

    let offset = logical_offset(job.cotangent_layout, row);
    // SAFETY: cotangent validation established this real element in the reduced shape.
    let scale = unsafe { job.cotangent.add(offset).cast::<E>().read_unaligned() };
    let share = scale.divided(ties);

    // Divide once, then mask. A NaN winner has no ties, so every slot gets share*0.
    Share {
        selected,
        share,
        blank: E::from_number(share.number() * 0.0),
    }
}

fn scatter_scalar<E: Real>(job: &Scatter<'_, E>, row: usize, state: Share<E>) {
    for step in 0..job.source.plan.reduced_extent() {
        write_one(job, (row, step), state);
    }
}

fn write_one<E: Real>(job: &Scatter<'_, E>, at: (usize, usize), state: Share<E>) {
    let (row, step) = at;
    let matches = job.source.load(row, step).number() == state.selected.number();
    let value = if matches { state.share } else { state.blank };
    let linear = logical_index(
        job.source.layout.shape(),
        job.source.plan.reduced(),
        job.source.plan.kept(),
        row,
        step,
    );

    // SAFETY: reduced and kept axes partition the shape, so the slot is inside the lease.
    unsafe { job.destination.add(linear).write(value) };
}

fn group_geometry<E: Real>(job: &Scatter<'_, E>, row: usize, width: usize) -> Option<GroupGeom> {
    let (output, output_step) = output_geometry(job, row, width)?;
    Some(GroupGeom {
        output,
        output_step,
        input: input_geometry(job, row, width),
    })
}

fn output_geometry<E: Real>(
    job: &Scatter<'_, E>,
    row: usize,
    width: usize,
) -> Option<(usize, isize)> {
    let plan = job.source.plan;
    let shape = job.source.layout.shape();
    let reduced = plan.reduced();
    let kept = plan.kept();
    let extent = plan.reduced_extent();
    let origin = logical_index(shape, reduced, kept, row, 0);
    let step = if extent == 1 {
        0
    } else {
        logical_index(shape, reduced, kept, row, 1) as isize - origin as isize
    };

    for index in 0..extent {
        for lane in 0..width {
            let got = logical_index(shape, reduced, kept, row + lane, index);
            if got as isize
                != placed(
                    Affine {
                        origin: origin as isize,
                        step,
                        gap: 1,
                    },
                    index,
                    lane,
                )
            {
                return None;
            }
        }
    }

    Some((origin, step))
}

fn input_geometry<E: Real>(
    job: &Scatter<'_, E>,
    row: usize,
    width: usize,
) -> Option<(usize, isize)> {
    let plan = job.source.plan;
    let layout = job.source.layout;
    let extent = plan.reduced_extent();
    let origin = plan.element_offset(layout, (row, 0));
    let gap = size_of::<E>() as isize;
    let step = if extent == 1 {
        0
    } else {
        plan.element_offset(layout, (row, 1)) as isize - origin as isize
    };

    for index in 0..extent {
        for lane in 0..width {
            let got = plan.element_offset(layout, (row + lane, index));
            if got as isize
                != placed(
                    Affine {
                        origin: origin as isize,
                        step,
                        gap,
                    },
                    index,
                    lane,
                )
            {
                return None;
            }
        }
    }

    Some((origin, step))
}

struct Affine {
    origin: isize,
    step: isize,
    gap: isize,
}

fn placed(affine: Affine, index: usize, lane: usize) -> isize {
    affine
        .origin
        .wrapping_add(affine.step.wrapping_mul(index as isize))
        .wrapping_add((lane as isize).wrapping_mul(affine.gap))
}

#[inline(always)]
fn scatter_group<E: Real + LaneElement, L: LaneOps<Elem = E>>(
    job: &Scatter<'_, E>,
    group: (usize, &GroupGeom),
    states: &[Share<E>; 16],
) {
    let (row, geom) = group;
    let mut selected = [E::from_number(0.0); 16];
    let mut shares = selected;
    let mut blanks = selected;

    for lane in 0..L::WIDTH {
        selected[lane] = states[lane].selected;
        shares[lane] = states[lane].share;
        blanks[lane] = states[lane].blank;
    }

    // SAFETY: each array's first WIDTH lanes were just written.
    let (winners, share_v, blank_v) = unsafe {
        (
            L::load(selected.as_ptr()),
            L::load(shares.as_ptr()),
            L::load(blanks.as_ptr()),
        )
    };

    for step in 0..job.source.plan.reduced_extent() {
        let values = load_lanes::<E, L>(job, (row, step), geom.input);
        let at = (geom.output as isize).wrapping_add(geom.output_step.wrapping_mul(step as isize));

        // SAFETY: the geometry proof places WIDTH contiguous output elements at `at`.
        let dest = unsafe { job.destination.offset(at) };
        store_step(
            dest,
            Blend {
                mask: values.cmpeq(winners),
                share: share_v,
                blank: blank_v,
                shares: &shares,
                blanks: &blanks,
            },
        );
    }
}

#[inline(always)]
fn load_lanes<E: Real + LaneElement, L: LaneOps<Elem = E>>(
    job: &Scatter<'_, E>,
    at: (usize, usize),
    input: Option<(usize, isize)>,
) -> L {
    let (row, step) = at;

    if let Some((origin, delta)) = input {
        let byte = (origin as isize).wrapping_add(delta.wrapping_mul(step as isize));
        // SAFETY: input geometry proved WIDTH initialized elements at this byte offset.
        return unsafe {
            L::load(
                job.source
                    .pointer
                    .cast::<u8>()
                    .byte_offset(byte)
                    .cast::<E>(),
            )
        };
    }

    let mut gathered = [E::from_number(0.0); 16];
    for (lane, slot) in gathered.iter_mut().enumerate().take(L::WIDTH) {
        *slot = job.source.load(row + lane, step);
    }

    // SAFETY: the first WIDTH lanes of the local array are initialized.
    unsafe { L::load(gathered.as_ptr()) }
}

#[inline(always)]
fn scatter_packed<E: Real + LaneElement, L: LaneOps<Elem = E>>(
    job: &Scatter<'_, E>,
    row: usize,
    state: Share<E>,
) {
    let Some((input_at, output_at)) = packed_span(job, row) else {
        scatter_scalar(job, row, state);
        return;
    };

    let extent = job.source.plan.reduced_extent();
    let winner = L::splat(state.selected);
    let share_v = L::splat(state.share);
    let blank_v = L::splat(state.blank);
    let shares = [state.share; 16];
    let blanks = [state.blank; 16];

    // SAFETY: packed_span proved `extent` contiguous input elements at input_at.
    let input = unsafe { job.source.pointer.cast::<u8>().add(input_at).cast::<E>() };
    // SAFETY: the same span proved contiguous output slots at output_at.
    let dest = unsafe { job.destination.add(output_at) };

    let mut step = 0;
    while extent - step >= L::WIDTH {
        // SAFETY: the remaining suffix still holds a full vector of live input and output elements.
        let (values, out) = unsafe { (L::load(input.add(step)), dest.add(step)) };
        store_step(
            out,
            Blend {
                mask: values.cmpeq(winner),
                share: share_v,
                blank: blank_v,
                shares: &shares,
                blanks: &blanks,
            },
        );
        step += L::WIDTH;
    }

    for step in step..extent {
        write_one(job, (row, step), state);
    }
}

fn packed_span<E: Real>(job: &Scatter<'_, E>, row: usize) -> Option<(usize, usize)> {
    let extent = job.source.plan.reduced_extent();
    let bytes = size_of::<E>();
    let start = job.source.plan.element_offset(job.source.layout, (row, 0));
    let end = job
        .source
        .plan
        .element_offset(job.source.layout, (row, extent - 1));

    if end != start + (extent - 1) * bytes {
        return None;
    }

    let shape = job.source.layout.shape();
    let reduced = job.source.plan.reduced();
    let kept = job.source.plan.kept();
    let origin = logical_index(shape, reduced, kept, row, 0);

    for step in 1..extent {
        if logical_index(shape, reduced, kept, row, step) != origin + step {
            return None;
        }
    }

    Some((start, origin))
}

struct Blend<'a, E, L: LaneOps<Elem = E>> {
    mask: L::Mask,
    share: L,
    blank: L,
    shares: &'a [E; 16],
    blanks: &'a [E; 16],
}

#[inline(always)]
fn store_step<E: Real + LaneElement, L: LaneOps<Elem = E>>(dest: *mut E, blend: Blend<'_, E, L>) {
    if size_of::<E>() >= 4 {
        // SAFETY: dest addresses WIDTH exclusive output elements.
        unsafe { L::select(blend.mask, blend.share, blend.blank).store(dest) };
        return;
    }

    let mut flags = [E::from_number(0.0); 16];
    let ones = L::select(
        blend.mask,
        L::splat(E::from_number(1.0)),
        L::splat(E::from_number(0.0)),
    );

    // SAFETY: flags covers every lane. Later writes use the original element bits.
    unsafe { ones.store(flags.as_mut_ptr()) };

    let lanes = flags
        .iter()
        .zip(blend.shares.iter())
        .zip(blend.blanks.iter())
        .take(L::WIDTH);
    for (lane, ((flag, share), blank)) in lanes.enumerate() {
        let value = if flag.number() != 0.0 { *share } else { *blank };
        // SAFETY: lane is inside the WIDTH exclusive slots at dest.
        unsafe { dest.add(lane).write(value) };
    }
}
