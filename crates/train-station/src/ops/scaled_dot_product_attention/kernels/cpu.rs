//! The fused attention kernels: one job is one group of query rows of one batch matrix.
//!
//! Jobs are independent, so a team claims them from one counter and no schedule changes a
//! bit. A schedule's tile fields carry the blocking of the products, `mr` the rows of a
//! group, and `nr` the key vectors the few-row score kernel asks for ahead of use: zero
//! when the call's keys and values stay inside one worker's second-level cache.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::kernel::team_budget::{wide_flops_pay, widest_paying};
use crate::kernel::{
    ConfigurationIdentity, ConfigurationMode, ConfigurationParts, ConfigurationQuery,
    ConfigurationSet, IsaLane, Kernel, KernelCall, KernelConfiguration, KernelIdentity,
    KernelOutcome, KernelSignature, KernelSpec, PackingChoice, PartitionMode, ResourceRequirements,
    TailStrategy, Traversal, WorkFacts, detected_l1, detected_l2, team_limit,
};
use crate::memory::AllocationRequest;
use crate::ops::matmul::chain::ChainBlocking;
use crate::ops::scaled_dot_product_attention::backward::work::{
    PhaseWork, TEAM_FLOPS, tile_fields, tiled,
};
use crate::ops::scaled_dot_product_attention::shape::{Geometry, Mask, Source};
use crate::ops::scaled_dot_product_attention::stack::Published;
use crate::ops::scaled_dot_product_attention::{Attention, IDENTITY};
use crate::ops::scaled_dot_product_attention::{
    forward, forward::Batch, forward::Call, forward::GROUP, forward::Scratch,
};
use crate::ops::shared::simd::Isa;
use crate::runtime::{BuiltinCpuProvider, HardwareSnapshot, ProviderIdentity};
use crate::{ErrorKind, RuntimeBuilder, TensorError};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::ops::scaled_dot_product_attention) struct AttentionKernel(
    pub(in crate::ops::scaled_dot_product_attention) Option<Isa>,
);

/// Key vectors the few-row score kernel asks for ahead of use when the keys are distant.
const AHEAD: u16 = 8;

/// Cache capacities the products are blocked for, when the hardware reports them.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(in crate::ops::scaled_dot_product_attention) struct Caches {
    first: Option<u64>,
    second: Option<u64>,
}

impl Caches {
    const FIRST_DEFAULT: u64 = 32 * 1024;
    const SECOND_DEFAULT: u64 = 256 * 1024;
    /// Rows of an output block that reuse the right rows of each sweep.
    const BLOCK_ROWS: u64 = 252;
    /// Columns of one register tile.
    const TILE: u64 = 16;

    pub(in crate::ops::scaled_dot_product_attention) fn of(query: ConfigurationQuery<'_>) -> Self {
        Self {
            first: detected_l1(query),
            second: detected_l2(query),
        }
    }

    pub(in crate::ops::scaled_dot_product_attention) fn detected(
        hardware: &HardwareSnapshot,
    ) -> Self {
        let level = |level: u8| {
            hardware
                .cache_groups()
                .iter()
                .find(|group| group.level() == level)
                .and_then(|group| group.size_bytes())
        };

        Self {
            first: level(1),
            second: level(2),
        }
    }

    /// The blocking of every product of a call, as the live whole-product matmul derives
    /// it: an output block stays in half of the second-level cache while its sweeps reload
    /// it, and a sweep's right rows of one tile stay in the first-level cache.
    pub(in crate::ops::scaled_dot_product_attention) fn blocking(self) -> ChainBlocking {
        let first = self.first.unwrap_or(Self::FIRST_DEFAULT);
        let block = self.second.unwrap_or(Self::SECOND_DEFAULT) / 2 / 4;
        let columns = (block / Self::BLOCK_ROWS / Self::TILE).max(1) * Self::TILE;
        let terms = if 2 * 64 * Self::TILE * 4 <= first * 2 / 3 {
            64
        } else {
            32
        };

        ChainBlocking {
            terms,
            rows: 4092,
            columns: columns as usize,
        }
    }

    /// Whether `stored` bytes of keys and values exceed one worker's second-level cache,
    /// so a batch matrix's keys are no longer near when its turn comes.
    pub(in crate::ops::scaled_dot_product_attention) fn distant(self, stored: u64) -> bool {
        stored > self.second.unwrap_or(Self::SECOND_DEFAULT)
    }
}

/// The operands and outputs of one call, as raw spans the jobs index by batch matrix.
#[derive(Clone, Copy)]
struct Frame<'call> {
    prefix: &'call [usize],
    query: Source<'call>,
    key: Source<'call>,
    value: Source<'call>,
    mask: Option<Mask<'call>>,
    outputs: *mut f32,
    statistics: *mut f32,
    /// One span of scratch for every rank.
    scratch: *mut f32,
}

// SAFETY: the operands are immutable for the call, every job writes only its own rows of
// the outputs, and every rank only its own scratch span.
unsafe impl Send for Frame<'_> {}
// SAFETY: as above; the frame itself is never written.
unsafe impl Sync for Frame<'_> {}

impl Frame<'_> {
    /// Batch matrix `index` of the call.
    fn batch(&self, call: &Call, index: usize) -> Batch {
        // SAFETY: the outputs hold `queries` rows for every batch matrix.
        let published = unsafe {
            Published {
                outputs: self.outputs.add(index * call.queries * call.values),
                statistics: self.statistics.add(index * call.queries * 2),
            }
        };

        Batch {
            query: self.query.matrix(self.prefix, index),
            key: self.key.matrix(self.prefix, index),
            value: self.value.matrix(self.prefix, index),
            mask: self.mask.map(|mask| mask.rows(self.prefix, index)),
            published,
        }
    }
}

/// What a call fixes for every job, from its geometry and its schedule's facts.
pub(in crate::ops::scaled_dot_product_attention) fn plan(
    shape: (Geometry<'_>, Attention, Option<Isa>),
    facts: (ChainBlocking, bool),
) -> Call {
    let (geometry, attributes, isa) = shape;

    Call {
        queries: geometry.queries,
        keys: geometry.keys,
        depth: geometry.depth,
        values: geometry.values,
        causal: attributes.options.causal(),
        scale: attributes.options.factor(geometry.depth),
        isa,
        blocking: facts.0,
        distant: facts.1,
    }
}

/// Jobs one claim takes: a few claims for every worker, and never more than one batch
/// matrix's groups.
pub(in crate::ops::scaled_dot_product_attention) fn claim(
    jobs: usize,
    workers: usize,
    groups: usize,
) -> usize {
    if workers <= 1 {
        jobs.max(1)
    } else {
        (jobs / (workers * 8)).clamp(1, groups.max(1))
    }
}

impl AttentionKernel {
    /// One schedule of this kernel: `team` is its workers and the work they share, `facts`
    /// the logical bytes, one worker's scratch bytes, the blocking and whether the keys
    /// and values are fetched ahead.
    pub(in crate::ops::scaled_dot_product_attention) fn candidate(
        self,
        team: (u32, PhaseWork),
        facts: (u64, u64, ChainBlocking, bool),
    ) -> KernelConfiguration {
        let (workers, work) = team;
        let (logical, scratch, blocking, distant) = facts;
        let isa = self.0.map_or(IsaLane::Scalar, Isa::lane);
        let scratch = scratch.saturating_mul(u64::from(workers));

        let candidate = KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(
                match workers {
                    1 => "attention-serial-packed",
                    2 => "attention-team2-packed",
                    4 => "attention-team4-packed",
                    _ => "attention-teamn-packed",
                },
                "1.0.0",
            ),
            resources: ResourceRequirements::new(workers).with_scratch(scratch, false),
            isa,
            tail: TailStrategy::SmallerEdgeTile,
            packing: PackingChoice::PrivatePanel,
            traversal: Traversal::MatmulMnk,
            replay: true,
            tiles: tile_fields(blocking),
            mr: GROUP as u16,
            nr: if distant { AHEAD } else { 0 },
            partition: if workers == 1 {
                PartitionMode::Static
            } else {
                PartitionMode::Dynamic
            },
            work: WorkFacts::analytical(
                (
                    work.contraction_flops(),
                    logical,
                    work.useful_bytes().saturating_add(scratch),
                    0,
                ),
                (4, work.useful_lanes(), isa.lanes(4) as u16),
                false,
            ),
        })
        .expect("fixed attention configuration is valid");

        if workers > 1 && work.contraction_flops() < TEAM_FLOPS {
            candidate.for_force()
        } else {
            candidate
        }
    }
}

// SAFETY: inference checks operands and output geometry; every job owns the output rows of
// its group and every rank a private scratch span. Every output is initialized before Ready.
unsafe impl Kernel for AttentionKernel {
    type Attributes = Attention;
    fn supports(&self, attributes: &Attention, signature: KernelSignature<'_>) -> bool {
        self.0.is_none_or(|isa| {
            isa.host_available() && crate::ops::shared::simd::CpuFeatures::detect().fma()
        }) && crate::ops::scaled_dot_product_attention::shape::matches(*attributes, signature)
    }

    fn configurations(
        &self,
        attributes: &Attention,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let signature = query.signature();
        let geometry = Geometry::bound(
            signature.outputs[0].layout,
            signature.inputs[1].layout,
            signature.inputs[0].layout,
        );
        let (key, value) = (signature.inputs[1].layout, signature.inputs[2].layout);
        let work = PhaseWork::forward(geometry, *attributes, self.0);
        let caches = Caches::of(query);
        let stored = (key.numel() as u64)
            .saturating_add(value.numel() as u64)
            .saturating_mul(4);
        let call = plan(
            (geometry, *attributes, self.0),
            (caches.blocking(), caches.distant(stored)),
        );

        let gathers = value.byte_strides()[value.rank() - 1] != 4;
        let Some(scratch) = Scratch::elements(&call, gathers).checked_mul(4) else {
            return ConfigurationSet::EMPTY;
        };
        let page = match query.mode() {
            ConfigurationMode::Seed => None,
            ConfigurationMode::Propose { page: 0 } => Some(()),
            ConfigurationMode::Propose { .. } => return ConfigurationSet::EMPTY,
        };

        let ceiling = team_limit(query);
        let limit = ceiling
            .min(work.jobs().min(u32::MAX as usize) as u32)
            .max(1);
        // The widest team above four with a job and its share of the flops for each worker.
        let wide = widest_paying(ceiling, |workers| {
            workers <= limit && wide_flops_pay(work.contraction_flops(), workers)
        });
        let teams = [1u32, 2, 4].into_iter().chain(wide);
        let logical = work.logical_bytes();
        let mut candidates = ConfigurationSet::EMPTY;

        for workers in teams.clone() {
            if workers <= limit {
                let facts = (logical, scratch as u64, call.blocking, call.distant);
                candidates.push(self.candidate((workers, work), facts));
            }
        }

        // The tuning shortlist adds each team with half the sweep: the same chains, with
        // the right rows of a sweep in half as many lines of a first-level set.
        if page.is_some() {
            let halved = ChainBlocking {
                terms: (call.blocking.terms / 2).max(1),
                ..call.blocking
            };
            for workers in teams {
                if workers <= limit {
                    let facts = (logical, scratch as u64, halved, call.distant);
                    candidates.push(self.candidate((workers, work), facts));
                }
            }
        }

        candidates
    }

    fn run(
        &self,
        attributes: &Attention,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let geometry = Geometry::bound(
            call.outputs()[0].spec().layout,
            call.inputs()[1].spec().layout,
            call.inputs()[0].spec().layout,
        );
        let groups = geometry.queries.div_ceil(GROUP);
        let jobs = geometry.batches * groups;
        if jobs == 0 {
            return Ok(KernelOutcome::Ready);
        }

        let (workers, facts) = call.configuration().map_or_else(
            || (1, (Caches::default().blocking(), false)),
            |configuration| {
                (
                    configuration.workers() as usize,
                    (tiled(configuration), configuration.nr() != 0),
                )
            },
        );
        let plan = plan((geometry, *attributes, self.0), facts);

        let value = call.inputs()[2].spec().layout;
        let gathers = value.byte_strides()[value.rank() - 1] != 4;
        let stride = Scratch::elements(&plan, gathers);
        let bytes = stride
            .checked_mul(workers)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                TensorError::new(ErrorKind::Shape, "attention team workspace size overflow")
            })?;
        let pool = call.pool().ok_or_else(|| {
            TensorError::new(
                ErrorKind::Execution,
                "attention requires its bound CPU pool",
            )
        })?;
        let device = call.device().ok_or_else(|| {
            TensorError::new(
                ErrorKind::Execution,
                "attention requires its bound CPU device",
            )
        })?;

        let mut allocation = pool.checkout(&AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes,
            alignment: 64,
            device,
        })?;

        let source = |ordinal: usize| Source {
            pointer: call.inputs()[ordinal].as_ptr(),
            layout: call.inputs()[ordinal].spec().layout,
        };
        let frame = Frame {
            prefix: geometry.prefix,
            query: source(0),
            key: source(1),
            value: source(2),
            mask: call.inputs().get(3).map(|_| Mask {
                source: source(3),
                kind: attributes.mask,
            }),
            outputs: call.outputs()[0].as_mut_ptr().cast(),
            statistics: call.outputs()[1].as_mut_ptr().cast(),
            scratch: allocation.as_mut_ptr().cast(),
        };
        let next = AtomicUsize::new(0);
        let claim = claim(jobs, workers, groups);

        call.run_ranked(workers, |rank| {
            let frame = &frame;
            // SAFETY: each rank carves its own span of the checkout, sized for this plan.
            let mut scratch = unsafe { Scratch::carve(frame.scratch.add(rank * stride), &plan) };

            loop {
                let first = next.fetch_add(claim, Ordering::Relaxed);
                if first >= jobs {
                    break;
                }

                let mut job = first;
                let end = jobs.min(first + claim);
                while job < end {
                    let index = job / groups;
                    let batch = frame.batch(&plan, index);
                    let last = end.min((index + 1) * groups);

                    for group in job - index * groups..last - index * groups {
                        // SAFETY: the kernel is eligible on this host, inference proved
                        // the operands, the claim gives this rank the group's output
                        // rows, and the scratch is the rank's own.
                        unsafe { forward::group(&plan, &batch, (group, &mut scratch)) };
                    }
                    job = last;
                }
            }
        })?;

        Ok(KernelOutcome::Ready)
    }
}

pub(in crate::ops::scaled_dot_product_attention) fn install(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    for (name, isa) in [
        ("attention_cpu_scalar", None),
        ("attention_cpu_avx2", Some(Isa::Avx2)),
        ("attention_cpu_avx512", Some(Isa::Avx512)),
    ] {
        let spec = KernelSpec {
            operation: IDENTITY,
            identity: KernelIdentity {
                name,
                version: "1.0.0",
            },
            priority: isa.map_or(crate::kernel::DEFAULT_KERNEL_PRIORITY, Isa::priority),
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        };

        if let Some(isa) = isa {
            builder.register_kernel_with_features(
                spec,
                AttentionKernel(Some(isa)),
                &[isa.feature(), crate::kernel::KernelFeature::new("fma")],
            )?;
        } else {
            builder.register_kernel(spec, AttentionKernel(None))?;
        }
    }

    Ok(())
}
