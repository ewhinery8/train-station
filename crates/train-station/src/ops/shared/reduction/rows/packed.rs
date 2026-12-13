//! Sums and means of a packed F32 or F64 input through the lane kernels. The reduced axes are
//! one run of consecutive axes. When no kept extent follows them every output is a
//! contiguous row ([`sum_rows`](crate::ops::shared::sum::rows)); otherwise the outputs sit
//! next to each other at every reduced step
//! ([`sum_leading`](crate::ops::shared::sum::leading)).

use super::adjacent;
use crate::error::TensorError;
use crate::kernel::{ConfigurationMode, ConfigurationQuery, ConfigurationSet, KernelCall};
use crate::layout::Layout;
use crate::ops::shared::canonical::LeafKind;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::sum::isa::{Reduced, SumKernels};
use crate::ops::shared::sum::leading::Slab;
use crate::ops::shared::sum::rows::RowSpan;

/// Input bytes each worker of a team must have: one second-level cache of the smallest size
/// beside AVX2 (256 KiB). One core sums that much from cache in a few microseconds, which is
/// what waking and joining a worker costs, so a smaller share cannot repay its launch.
pub(super) const WORKER_BYTES: usize = 256 << 10;

/// The extents of a packed reduction: `outer` groups of `extent` reduced steps of `inner`
/// adjacent outputs.
#[derive(Clone, Copy)]
pub(super) struct Form {
    pub outer: usize,
    pub extent: usize,
    pub inner: usize,
}

impl Form {
    /// The form `plan` gives a packed `E` input of `layout` whose reduced axes are one run
    /// of consecutive axes.
    fn of<E>(layout: &Layout, plan: &Reduction) -> Option<Self> {
        let reduced = plan.reduced();
        let size = size_of::<E>();
        let (&first, &last) = (reduced.first()?, reduced.last()?);

        if plan.reduced_extent() == 0
            || plan.output_count() == 0
            || !layout.is_contiguous()
            || layout.element_stride() != size
            || !layout.byte_offset().is_multiple_of(size)
            || reduced.windows(2).any(|pair| pair[1] != pair[0] + 1)
        {
            return None;
        }

        let shape = layout.shape();
        Some(Self {
            outer: shape[..first].iter().product(),
            extent: plan.reduced_extent(),
            inner: shape[last + 1..].iter().product(),
        })
    }

    /// Input bytes of one outer index.
    #[inline]
    pub(super) const fn slab_bytes<E>(&self) -> usize {
        self.extent * self.inner * size_of::<E>()
    }

    /// Workers of a schedule of `workers` that the input can feed.
    #[inline]
    const fn fed<E>(&self, workers: usize) -> usize {
        let fed = self.outer * self.slab_bytes::<E>() / WORKER_BYTES;
        if fed == 0 {
            1
        } else if fed < workers {
            fed
        } else {
            workers
        }
    }

    /// Workers a schedule of `workers` launches on this form.
    fn launched<E: Reduced>(&self, workers: usize) -> usize {
        let team = self.fed::<E>(workers);
        if self.inner == 1 && self.outer >= team {
            team
        } else {
            adjacent::Split::plan::<E>(self, team).team()
        }
    }
}

/// A packed reduction of one [`Form`], group after group in the input and output after
/// output in the destination.
#[derive(Clone, Copy)]
pub(super) struct Packed<E> {
    pub source: *const E,
    pub out: *mut E,
    pub outer: usize,
    pub extent: usize,
    pub inner: usize,
    pub mean: bool,
    pub kernels: SumKernels<E>,
}

// SAFETY: the pointers address the call's input and output leases, which outlive every join.
unsafe impl<E: Reduced> Send for Packed<E> {}
// SAFETY: ranks read the input and write disjoint outputs.
unsafe impl<E: Reduced> Sync for Packed<E> {}

impl<E: Reduced> Packed<E> {
    /// The reduction `plan` makes of the call's input, when both sides are packed `E`.
    fn bind(call: &mut KernelCall<'_>, plan: &Reduction, job: (LeafKind, bool)) -> Option<Self> {
        let input = call.inputs()[0];
        let layout = input.spec().layout;
        let size = size_of::<E>();
        let form = Form::of::<E>(layout, plan)?;

        let slot = &mut call.outputs()[0];
        let target = slot.spec().layout;
        if !target.is_contiguous()
            || target.element_stride() != size
            || !target.byte_offset().is_multiple_of(size)
        {
            return None;
        }

        Some(Self {
            // SAFETY: the offset is the first element of the packed input lease.
            source: unsafe { input.as_ptr().add(layout.byte_offset()).cast::<E>() },
            // SAFETY: the offset is the first element of the packed output lease.
            out: unsafe { slot.as_mut_ptr().add(target.byte_offset()).cast::<E>() },
            outer: form.outer,
            extent: form.extent,
            inner: form.inner,
            mean: job.1,
            kernels: E::kernels(job.0),
        })
    }

    /// The extents of this reduction.
    #[inline]
    pub(super) const fn form(&self) -> Form {
        Form {
            outer: self.outer,
            extent: self.extent,
            inner: self.inner,
        }
    }

    /// The slab of outer index `index`.
    #[inline]
    pub(super) fn slab(&self, index: usize) -> Slab<E> {
        Slab {
            // SAFETY: `index < outer`, so its first element is inside the packed input.
            source: unsafe { self.source.add(index * self.extent * self.inner) },
            extent: self.extent,
            stride: self.inner,
            cols: self.inner,
        }
    }
}

/// Workers of the call's schedule.
fn workers(call: &KernelCall<'_>) -> usize {
    call.configuration()
        .map_or(1, |configuration| configuration.workers() as usize)
}

/// Workers of the call's schedule that `bytes` of input can feed.
pub(super) fn team(call: &KernelCall<'_>, bytes: usize) -> usize {
    workers(call).min(bytes / WORKER_BYTES).max(1)
}

/// `set` for a reduction of `query`'s input: when the input is packed `E` and the reduced
/// axes are one run of consecutive axes, a team schedule stays for forcing only unless the
/// lane kernels launch more workers under it than under the team of half its size. A team
/// bound and not launched still costs its grant. Other inputs take the caller's walk, which
/// repays a team on less, and keep every schedule; so do tuning proposals, which are
/// measured.
pub(crate) fn fed_schedules<E: Reduced>(
    options: &ReduceOptions,
    query: ConfigurationQuery<'_>,
    set: ConfigurationSet,
) -> ConfigurationSet {
    // Dispatch enumerates the seed on every call: a set with no team costs nothing here.
    if set.len() < 2 || query.proposal().mode != ConfigurationMode::Seed {
        return set;
    }
    let Some(input) = query.signature().inputs.first() else {
        return set;
    };
    let form = Reduction::prepare(input.layout.shape(), options)
        .ok()
        .and_then(|plan| Form::of::<E>(input.layout, &plan));
    let Some(form) = form else {
        return set;
    };

    let mut kept = ConfigurationSet::EMPTY.with_omitted(set.omitted());
    for &configuration in set.as_slice() {
        let workers = configuration.workers() as usize;
        let repaid = workers == 1 || form.launched::<E>(workers) > form.launched::<E>(workers / 2);
        let _ = kept.push(if repaid {
            configuration
        } else {
            configuration.for_force()
        });
    }

    kept
}

/// Reduces with the lane kernels when the input and output are packed `E` and the reduced
/// axes are one run of consecutive axes. `job` is the instruction set and whether outputs
/// are means. `false` when the call is not such a case, or needs scratch and carries no
/// pool: nothing was written and the caller's own walk runs.
pub(crate) fn reduce_packed<E: Reduced>(
    call: &mut KernelCall<'_>,
    plan: &Reduction,
    job: (LeafKind, bool),
) -> Result<bool, TensorError> {
    #[cfg(test)]
    if super::tests::scalar_walk() {
        return Ok(false);
    }

    let Some(packed) = Packed::<E>::bind(call, plan, job) else {
        return Ok(false);
    };
    let team = packed.form().fed::<E>(workers(call));

    if packed.inner == 1 && packed.outer >= team {
        rows(call, &packed, team)?;
        return Ok(true);
    }

    adjacent::slabs(call, &packed, team)
}

/// Contiguous rows: each rank takes one range of rows through the row kernel.
pub(super) fn rows<E: Reduced>(
    call: &KernelCall<'_>,
    packed: &Packed<E>,
    team: usize,
) -> Result<(), TensorError> {
    #[cfg(test)]
    super::tests::note_taken(super::tests::Taken::Rows, team);

    call.run_ranked(team, move |rank| {
        let first = rank * packed.outer / team;
        let span = RowSpan {
            // SAFETY: row `first` starts inside the packed input.
            source: unsafe { packed.source.add(first * packed.extent) },
            step: packed.extent,
            count: packed.extent,
            rows: (rank + 1) * packed.outer / team - first,
        };
        // SAFETY: the span is this rank's rows of the packed input and `out` their outputs;
        // the table's instruction set runs on this host.
        unsafe { (packed.kernels.rows)(&span, packed.out.add(first), packed.mean) };
    })
}
