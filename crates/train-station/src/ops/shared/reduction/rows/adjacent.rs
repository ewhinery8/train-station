//! Sums over a run of consecutive axes that is not the suffix, through the leading kernel:
//! every outer index is one slab of `extent` steps of `inner` adjacent outputs, and each
//! output's tree is the one the per-output walk forms.
//!
//! A team takes whole slabs when there are at least as many slabs as workers, or when
//! splitting a slab would not at least double the workers in use. Otherwise it splits each
//! slab in turn: a narrow one of two blocks of steps or more into runs of whole blocks, whose
//! sums the owner combines; any other into windows of outputs when they are wide enough to
//! repay being summed lane by lane.

use super::packed::{Form, Packed, WORKER_BYTES, rows};
use crate::error::TensorError;
use crate::kernel::KernelCall;
use crate::memory::{Allocation, AllocationRequest};
use crate::ops::shared::sum::isa::Reduced;
use crate::ops::shared::sum::leading::{Dest, LeadingScratch, Runs, Slab, Strips, padded};

/// How a team divides the slabs.
pub(super) enum Split {
    /// Ranks take whole slabs.
    Whole(usize),
    /// Each slab in turn: ranks take runs of `chunk` blocks of its steps.
    Runs { team: usize, chunk: usize },
    /// Each slab in turn: ranks take windows of its outputs.
    Windows(usize),
}

impl Split {
    /// The division of `form` among at most `team` workers.
    pub(super) fn plan<E: Reduced>(form: &Form, team: usize) -> Self {
        if form.outer >= team {
            return Self::Whole(team);
        }

        // Workers one slab can feed. A launch a slab is repaid only when it at least doubles
        // the workers in use; otherwise every slab is one rank's.
        let within = team.min(form.slab_bytes::<E>() / WORKER_BYTES);
        if within < 2 * form.outer {
            return Self::Whole(form.outer);
        }
        // A run is whole blocks, and every rank takes at least one: a tail of a few steps
        // is no worker's share.
        let whole = form.extent / E::BLOCK;
        let narrow = form.inner <= Strips::new::<E>().far;
        if narrow && whole >= within {
            return Self::runs(whole, within);
        }

        // A window's steps are not adjacent in the input, so each lane of each block is set
        // up once a window and not once a slab: about one lane count of outputs' work, and
        // the launch up to half as much again. The outputs the team takes off one worker
        // must outnumber both (measured on 1025 steps of 200 F32 outputs: two windows 6.2
        // microseconds, three 5.1, one worker 6.3).
        if form.inner - form.inner.div_ceil(within) >= 2 * E::LANES {
            Self::Windows(within)
        } else if narrow && whole >= 2 {
            Self::runs(whole, whole)
        } else {
            Self::Whole(form.outer)
        }
    }

    /// Runs of `whole` blocks for `team <= whole` ranks: about two runs a rank or more, so
    /// that ranks differ by half a run of steps at most.
    const fn runs(whole: usize, team: usize) -> Self {
        let most = whole / (2 * team);
        let chunk = if most == 0 { 1 } else { 1 << most.ilog2() };

        Self::Runs { team, chunk }
    }

    /// Workers this division launches.
    pub(super) const fn team(&self) -> usize {
        match *self {
            Self::Whole(team) | Self::Windows(team) | Self::Runs { team, .. } => team,
        }
    }
}

/// Scratch of a team: rank `r` owns `each` elements from element `r * each`, and whatever
/// follows the last rank belongs to the owner.
#[derive(Clone, Copy)]
struct Ranks<E> {
    base: *mut E,
    each: usize,
}

// SAFETY: the regions are disjoint parts of a checkout the owner holds until the join.
unsafe impl<E: Reduced> Send for Ranks<E> {}
// SAFETY: each rank writes only its own region.
unsafe impl<E: Reduced> Sync for Ranks<E> {}

impl<E: Reduced> Ranks<E> {
    /// Checks out `sizes.1` elements for each of `sizes.0` ranks and `sizes.2` more for the
    /// owner. `None` when scratch is needed and the call carries no pool.
    fn checkout(
        call: &KernelCall<'_>,
        sizes: (usize, usize, usize),
    ) -> Result<Option<(Option<Allocation>, Self)>, TensorError> {
        let (team, each, shared) = sizes;
        // Ranks start on separate cache lines.
        let each = each.next_multiple_of(64 / size_of::<E>());
        let elements = team * each + shared;
        if elements == 0 {
            let base = std::ptr::NonNull::dangling().as_ptr();
            return Ok(Some((None, Self { base, each })));
        }

        let (Some(pool), Some(device)) = (call.pool(), call.device()) else {
            return Ok(None);
        };
        let mut lease = pool.checkout(&AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes: (elements * size_of::<E>()).next_multiple_of(64),
            alignment: 64,
            device,
        })?;
        let base = lease.as_mut_ptr().cast::<E>();

        Ok(Some((Some(lease), Self { base, each })))
    }

    /// Start of rank `rank`'s region; the owner's region when `rank` is the team size.
    #[inline]
    fn rank(self, rank: usize) -> *mut E {
        self.base.wrapping_add(rank * self.each)
    }
}

/// Sums every slab of `packed` with at most `team` workers. `false` when the leading kernel
/// needs scratch and the call carries no pool: nothing was written.
pub(super) fn slabs<E: Reduced>(
    call: &KernelCall<'_>,
    packed: &Packed<E>,
    team: usize,
) -> Result<bool, TensorError> {
    let split = Split::plan::<E>(&packed.form(), team);

    if packed.inner == 1
        && let Split::Whole(team) = split
    {
        rows(call, packed, team)?;
        return Ok(true);
    }

    let done = match split {
        Split::Whole(team) => whole(call, packed, team)?,
        Split::Runs { team, chunk } => runs(call, packed, (team, chunk))?,
        Split::Windows(team) => windows(call, packed, team)?,
    };
    #[cfg(test)]
    if done && packed.inner > 1 {
        super::tests::note_adjacent();
    }

    Ok(done)
}

/// Sums one slab, or a window of one, and publishes means when the reduction asks.
///
/// # Safety
/// `part.0` is steps of `packed`'s input, `part.1` the exclusive outputs of its columns, and
/// `scratch` was carved for it.
unsafe fn publish<E: Reduced>(
    packed: &Packed<E>,
    part: (Slab<E>, Dest<E>),
    scratch: &mut LeadingScratch<E>,
) {
    let (slab, dest) = part;
    // SAFETY: forwarded contract; the table's instruction set runs on this host.
    unsafe {
        (packed.kernels.leading)(&slab, dest, scratch);
        if packed.mean {
            (packed.kernels.scale)(dest.to, slab.cols, packed.extent);
        }
    }
}

/// Each rank takes one range of whole slabs.
fn whole<E: Reduced>(
    call: &KernelCall<'_>,
    packed: &Packed<E>,
    team: usize,
) -> Result<bool, TensorError> {
    let each = LeadingScratch::<E>::elements(packed.extent, packed.inner);
    let Some((_lease, ranks)) = Ranks::<E>::checkout(call, (team, each, 0))? else {
        return Ok(false);
    };
    #[cfg(test)]
    super::tests::note_taken(super::tests::Taken::Slabs, team);

    call.run_ranked(team, move |rank| {
        let last = (rank + 1) * packed.outer / team;
        // SAFETY: this rank's region was sized for these slabs.
        let mut scratch =
            unsafe { LeadingScratch::carve(ranks.rank(rank), packed.extent, packed.inner) };

        for index in rank * packed.outer / team..last {
            let dest = Dest {
                // SAFETY: the slab's outputs are inside the output lease.
                to: unsafe { packed.out.add(index * packed.inner) },
                // The rank's later outputs may be overwritten before they are summed.
                room: (last - index) * packed.inner,
                settle: true,
            };
            // SAFETY: slab `index` and its outputs belong to this rank.
            unsafe { publish(packed, (packed.slab(index), dest), &mut scratch) };
        }
    })?;

    Ok(true)
}

/// Each slab in turn: every rank takes one window of its outputs.
fn windows<E: Reduced>(
    call: &KernelCall<'_>,
    packed: &Packed<E>,
    team: usize,
) -> Result<bool, TensorError> {
    let each = LeadingScratch::<E>::elements(packed.extent, packed.inner.div_ceil(team));
    let Some((_lease, ranks)) = Ranks::<E>::checkout(call, (team, each, 0))? else {
        return Ok(false);
    };
    #[cfg(test)]
    super::tests::note_taken(super::tests::Taken::Windows, team);

    for index in 0..packed.outer {
        call.run_ranked(team, move |rank| {
            let first = rank * packed.inner / team;
            let cols = (rank + 1) * packed.inner / team - first;
            let slab = packed.slab(index);
            let part = Slab {
                // SAFETY: output `first` is inside every step of the slab.
                source: unsafe { slab.source.add(first) },
                cols,
                ..slab
            };
            let dest = Dest {
                // SAFETY: the window's outputs are inside the output lease.
                to: unsafe { packed.out.add(index * packed.inner + first) },
                room: cols,
                settle: true,
            };
            // SAFETY: this rank's region was sized for a window at least this wide; the
            // window and its outputs belong to this rank.
            unsafe {
                let mut scratch = LeadingScratch::carve(ranks.rank(rank), packed.extent, cols);
                publish(packed, (part, dest), &mut scratch);
            }
        })?;
    }

    Ok(true)
}

/// Each slab in turn: every rank sums a range of runs of `split.1` blocks of steps into the
/// owner's rows, unsettled, and the owner combines them. Rank boundaries are the whole runs
/// nearest equal shares of the steps; the steps past the last whole run are one more run.
fn runs<E: Reduced>(
    call: &KernelCall<'_>,
    packed: &Packed<E>,
    split: (usize, usize),
) -> Result<bool, TensorError> {
    let (team, chunk) = split;
    let steps = chunk * E::BLOCK;
    let count = packed.extent.div_ceil(steps);
    // A rank's share is one run or more, so the rounded boundaries ascend and end before
    // `count`.
    let bound = move |rank: usize| {
        if rank == team {
            count
        } else {
            (2 * rank * packed.extent + team * steps) / (2 * team * steps)
        }
    };
    let step = padded(packed.inner);
    let each = LeadingScratch::<E>::elements(packed.extent, packed.inner);
    let Some((_lease, ranks)) = Ranks::<E>::checkout(call, (team, each, count * step))? else {
        return Ok(false);
    };
    #[cfg(test)]
    super::tests::note_taken(super::tests::Taken::Runs, team);

    for index in 0..packed.outer {
        call.run_ranked(team, move |rank| {
            let slab = packed.slab(index);
            // SAFETY: this rank's region was sized for the slab, whose runs are no wider.
            let mut scratch =
                unsafe { LeadingScratch::carve(ranks.rank(rank), packed.extent, packed.inner) };

            for run in bound(rank)..bound(rank + 1) {
                let part = Slab {
                    // SAFETY: run `run` starts inside the slab.
                    source: unsafe { slab.source.add(run * steps * packed.inner) },
                    extent: steps.min(packed.extent - run * steps),
                    ..slab
                };
                let dest = Dest {
                    to: ranks.rank(team).wrapping_add(run * step),
                    room: step,
                    settle: false,
                };
                // SAFETY: the run belongs to this rank, and so does its row of the owner's
                // region; the table's instruction set runs on this host.
                unsafe { (packed.kernels.leading)(&part, dest, &mut scratch) };
            }
        })?;

        let sums = Runs {
            rows: ranks.rank(team).cast_const(),
            step,
            count,
            cols: packed.inner,
        };
        let dest = Dest {
            // SAFETY: the slab's outputs are inside the output lease.
            to: unsafe { packed.out.add(index * packed.inner) },
            room: packed.inner,
            settle: true,
        };
        // SAFETY: the team has joined, so every run row is written and rank zero's scratch
        // is free; the table's instruction set runs on this host.
        unsafe {
            let mut scratch = LeadingScratch::carve(ranks.rank(0), packed.extent, packed.inner);
            (packed.kernels.combine)(&sums, dest, &mut scratch);
            if packed.mean {
                (packed.kernels.scale)(dest.to, packed.inner, packed.extent);
            }
        }
    }

    Ok(true)
}
