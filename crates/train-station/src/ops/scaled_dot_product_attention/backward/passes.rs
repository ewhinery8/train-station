//! The jobs of the fused adjoint passes: which batch matrices, groups and key ranges one
//! claim covers, and the spans of the saved operands and gradients each reads and writes.
//!
//! A job that meets a NaN marks its class of batch matrices, and the class is computed
//! again a pair at a time (`exact`) once none of its jobs is running: at once when one job
//! walks the whole class, and in a last round of claims when its rows and columns ran as
//! separate jobs.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::TensorError;
use crate::ops::scaled_dot_product_attention::backward::adjoint_scratch::{Scratch, Spans};
use crate::ops::scaled_dot_product_attention::backward::work::Demand;
use crate::ops::scaled_dot_product_attention::backward::{
    adjoint, adjoint::Batch, adjoint::Span, adjoint::Target, adjoint::Weighed,
};
use crate::ops::scaled_dot_product_attention::classes::Classes;
use crate::ops::scaled_dot_product_attention::forward::{Call, GROUP};
use crate::ops::scaled_dot_product_attention::kernels::cpu::claim;
use crate::ops::scaled_dot_product_attention::shape::{Mask, Source};
use crate::runtime::TeamGrant;

/// The spans every job of one call indexes by batch matrix.
#[derive(Clone, Copy)]
pub(super) struct Frame<'call> {
    pub(super) prefix: &'call [usize],
    pub(super) query: Source<'call>,
    pub(super) key: Source<'call>,
    /// Present when a gradient reads the score adjoints.
    pub(super) value: Option<Source<'call>>,
    pub(super) seed: Source<'call>,
    pub(super) mask: Option<Mask<'call>>,
    pub(super) statistics: *const f32,
    pub(super) deltas: *mut f32,
    /// The gradient rows of the query, key and value operands, each with the classes of
    /// batch matrices that read one of its matrices.
    pub(super) targets: [Option<(*mut f32, &'call Classes)>; 3],
}

// SAFETY: the operands are immutable for the call, and every job writes only the deltas
// and gradient rows it owns.
unsafe impl Send for Frame<'_> {}
// SAFETY: as above; the frame itself is never written.
unsafe impl Sync for Frame<'_> {}

impl Frame<'_> {
    /// Batch matrix `index` of the call.
    pub(super) fn batch(&self, call: &Call, index: usize) -> Batch {
        let extents = [
            call.queries * call.depth,
            call.keys * call.depth,
            call.keys * call.values,
        ];
        let target = |ordinal: usize| {
            self.targets[ordinal].map(|(rows, classes)| {
                let (first, last) = classes.ends(index);
                Target {
                    // SAFETY: the class is one matrix of the operand's dense gradient.
                    rows: unsafe { rows.add(classes.class(index) * extents[ordinal]) },
                    resumed: !first,
                    last,
                }
            })
        };

        Batch {
            query: self.query.matrix(self.prefix, index),
            key: self.key.matrix(self.prefix, index),
            mask: self.mask.map(|mask| mask.rows(self.prefix, index)),
            seed: self.seed.matrix(self.prefix, index),
            // SAFETY: the statistics hold `queries` rows for every batch matrix.
            statistics: unsafe { self.statistics.add(index * call.queries * 2) },
            weighed: self.value.map(|value| Weighed {
                value: value.matrix(self.prefix, index),
                // SAFETY: the deltas hold `queries` elements for every batch matrix.
                deltas: unsafe { self.deltas.add(index * call.queries) },
            }),
            query_gradient: target(0),
            key_gradient: target(1),
            value_gradient: target(2),
        }
    }
}

/// One bound team with a scratch span for every rank.
pub(super) struct Team<'bind> {
    pub(super) grant: &'bind TeamGrant<'bind>,
    pub(super) call: &'bind Call,
    pub(super) workers: usize,
    pub(super) scratch: Spans,
    pub(super) panics: bool,
}

impl Team<'_> {
    /// Runs `body` once for every job. Each rank claims `jobs.1` jobs at a time from one
    /// counter and passes its own scratch, so a rank that starts late or never only
    /// leaves its jobs to the others.
    fn claims(
        &self,
        jobs: (usize, usize),
        body: impl Fn(usize, &mut Scratch) + Sync,
    ) -> Result<(), TensorError> {
        let (jobs, claim) = jobs;
        let next = AtomicUsize::new(0);
        let (call, spans, panics) = (self.call, self.scratch, self.panics);

        self.grant.run(|rank| {
            assert!(!panics || rank != 0, "injected adjoint worker panic");

            // SAFETY: the checkout holds one span for every rank, sized for this call.
            let mut scratch = unsafe { spans.rank(rank, call) };
            loop {
                let first = next.fetch_add(claim, Ordering::Relaxed);
                if first >= jobs {
                    break;
                }
                for job in first..jobs.min(first + claim) {
                    body(job, &mut scratch);
                }
            }
        })
    }
}

/// The fused passes of one call.
pub(super) struct Pass<'call> {
    pub(super) frame: Frame<'call>,
    pub(super) demand: Demand,
    /// Classes one job walks when rows and columns run in one walk.
    pub(super) units: &'call Classes,
    /// Classes one job walks when it forms rows, and when it fills columns.
    pub(super) split: (&'call Classes, &'call Classes),
}

impl Pass<'_> {
    /// Rows and columns in one walk: one job per class of batch matrices.
    pub(super) fn fused(&self, team: &Team<'_>) -> Result<(), TensorError> {
        let (call, frame, units) = (team.call, &self.frame, self.units);
        let span = |group: usize| Span {
            group,
            keys: (0, call.keys),
            rows: self.demand.weighs(),
            columns: self.demand.columns(),
        };

        team.claims((units.count(), 1), |unit, scratch| {
            let mut unordered = false;
            for ordinal in 0..units.members() {
                let batch = frame.batch(call, units.member(unit, ordinal));
                for group in 0..call.groups() {
                    // SAFETY: the runtime's features admit the call's ISA, the saved
                    // operands cover its extents, this job owns every delta and gradient
                    // row of its class, and it walks them in ascending order.
                    unordered |= unsafe { adjoint::group(call, &batch, (span(group), scratch)) };
                }
            }

            if unordered {
                // SAFETY: as above; the class's fused walk is over.
                unsafe { frame.exact(call, (units, unit)) };
            }
        })
    }

    /// The rows first, one job per class and group; then the columns by key range.
    pub(super) fn phased(&self, team: &Team<'_>) -> Result<(), TensorError> {
        let (call, frame, units) = (team.call, &self.frame, self.units);
        let groups = call.groups();
        let rows = self.split.0;
        // One bit for each class of `units` that met a NaN; classes past the word share
        // its bits, which only computes a class again that had no need.
        let marked = AtomicU64::new(0);
        let mark = |batch: usize, unordered: bool| {
            if unordered {
                marked.fetch_or(1 << (units.class(batch) % 64), Ordering::Relaxed);
            }
        };

        if self.demand.weighs() {
            let jobs = rows.count() * groups;
            team.claims((jobs, claim(jobs, team.workers, groups)), |job, scratch| {
                let span = Span {
                    group: job % groups,
                    keys: (0, call.keys),
                    rows: true,
                    columns: false,
                };
                for ordinal in 0..rows.members() {
                    let index = rows.member(job / groups, ordinal);
                    let batch = frame.batch(call, index);
                    // SAFETY: as for the fused walk; this job owns the group's deltas and
                    // the query gradient rows of its class.
                    mark(index, unsafe {
                        adjoint::group(call, &batch, (span, scratch))
                    });
                }
            })?;
        }
        if self.demand.columns() {
            self.columns(team, &mark)?;
        }

        let marked = marked.into_inner();
        if marked == 0 {
            return Ok(());
        }
        team.claims((units.count(), 1), |unit, _| {
            if marked & (1 << (unit % 64)) != 0 {
                // SAFETY: as for the fused walk; every job of both rounds is over, and this
                // job owns every delta and gradient row of its class.
                unsafe { frame.exact(call, (units, unit)) };
            }
        })
    }

    /// The columns by key range: one job per class and range.
    fn columns(
        &self,
        team: &Team<'_>,
        mark: &(impl Fn(usize, bool) + Sync),
    ) -> Result<(), TensorError> {
        let (call, frame) = (team.call, &self.frame);
        let groups = call.groups();
        let columns = self.split.1;

        let chunks = team
            .workers
            .div_ceil(columns.count())
            .min(call.keys.div_ceil(GROUP))
            .max(1);
        team.claims((columns.count() * chunks, 1), |job, scratch| {
            let keys = (
                boundary(call, chunks, job % chunks),
                boundary(call, chunks, job % chunks + 1),
            );
            // Under the causal horizon no earlier group reaches these keys; the last
            // group still clears the keys none does.
            let first = if call.causal {
                (keys.0 / GROUP).min(groups - 1)
            } else {
                0
            };

            for ordinal in 0..columns.members() {
                let index = columns.member(job / chunks, ordinal);
                let batch = frame.batch(call, index);
                for group in first..groups {
                    let span = Span {
                        group,
                        keys,
                        rows: false,
                        columns: true,
                    };
                    // SAFETY: as for the fused walk; the rows' deltas are written, and
                    // this job owns the gradient rows of its keys in its class.
                    mark(index, unsafe {
                        adjoint::group(call, &batch, (span, scratch))
                    });
                }
            }
        })
    }
}

/// The first key of column chunk `index` of `chunks`: whole groups of keys, with the query
/// rows that reach them split evenly.
fn boundary(call: &Call, chunks: usize, index: usize) -> usize {
    if index >= chunks {
        return call.keys;
    }

    let blocks = call.keys.div_ceil(GROUP);
    let weight = |block: usize| {
        if call.causal {
            call.queries.saturating_sub(block * GROUP) as u128
        } else {
            1
        }
    };
    let total: u128 = (0..blocks).map(weight).sum();
    let target = total * index as u128 / chunks as u128;

    let mut passed = 0u128;
    for block in 0..blocks {
        if passed >= target {
            return block * GROUP;
        }
        passed += weight(block);
    }

    call.keys
}
