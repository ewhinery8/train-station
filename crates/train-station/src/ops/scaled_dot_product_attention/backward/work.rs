//! Geometry-derived work of the fused attention passes, and the adjoint's schedules.
//!
//! FLOPs count the products' chain terms (two per FMA) over the query-key pairs a pass
//! reaches: every pair, or the pairs below each group's causal horizon. Bytes are an
//! analytical source-access model, not hardware counters: operand reads, the packs, the
//! leaf tiles each pass writes or reads, and the published rows. Exponential internals,
//! register tiles and cache residency are not modeled.

use crate::Runtime;
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationSet, IsaLane, KernelConfiguration,
    PackingChoice, PartitionMode, ResourceRequirements, TailStrategy, Traversal, WorkFacts,
    team_budget::{wide_flops_pay, widest_paying},
};
use crate::ops::{
    matmul::chain::ChainBlocking,
    scaled_dot_product_attention::forward::GROUP,
    scaled_dot_product_attention::shape::Geometry,
    scaled_dot_product_attention::{Attention, MaskKind},
    shared::canonical::BLOCK,
    shared::simd::Isa,
};

/// Flops a forward pass needs before a team pays.
///
/// Its workers claim independent jobs from one counter and share nothing else. Helpers
/// poll for a while after a launch, so a launch onto them costs about a microsecond, and
/// the caller runs every rank no helper has started. Measured on a Core Ultra 9 275HX,
/// calls back to back, against the serial pass: a team of two is 9% slower at 64 Ki
/// flops, 4% faster at 128 Ki and 20% faster at 256 Ki.
pub(in crate::ops::scaled_dot_product_attention) const TEAM_FLOPS: u64 = 256 * 1024;

/// Flops an adjoint pass needs before a team pays. Measured as for [`TEAM_FLOPS`]: a team
/// of two is 6% slower at 160 Ki flops, 6% faster at 320 Ki and 15% faster at 640 Ki.
pub(in crate::ops::scaled_dot_product_attention) const ADJOINT_TEAM_FLOPS: u64 = 512 * 1024;

/// The gradients one adjoint call produces.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(in crate::ops::scaled_dot_product_attention) struct Demand {
    pub(in crate::ops::scaled_dot_product_attention) query: bool,
    pub(in crate::ops::scaled_dot_product_attention) key: bool,
    pub(in crate::ops::scaled_dot_product_attention) value: bool,
    pub(in crate::ops::scaled_dot_product_attention) mask: bool,
}

impl Demand {
    /// Whether any gradient reads the score adjoints, and so the rows' deltas.
    #[inline]
    pub(in crate::ops::scaled_dot_product_attention) const fn weighs(self) -> bool {
        self.query || self.key || self.mask
    }

    /// Whether a gradient continues chains over the group's rows for each key.
    #[inline]
    pub(in crate::ops::scaled_dot_product_attention) const fn columns(self) -> bool {
        self.key || self.value
    }
}

/// What a pass covers: the call's extents and the query-key pairs its groups reach.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Reach {
    /// Query rows times the keys each reads, over the batch.
    pairs: u128,
    /// Keys each group reads, summed over the batch's groups.
    leaf_rows: u128,
    rows: u128,
}

impl Reach {
    fn of(geometry: Geometry<'_>, causal: bool) -> Self {
        let (queries, keys) = (geometry.queries, geometry.keys);
        let groups = queries.div_ceil(GROUP);
        // Groups whose causal horizon ends inside the keys read sixteen more keys each.
        let rising = if causal { groups.min(keys / GROUP) } else { 0 } as u128;
        let level = (groups as u128 - rising) * keys as u128;
        let leaf_rows = (GROUP as u128 / 2) * rising * (rising + 1) + level;

        let tail = queries % GROUP;
        let last = if causal {
            keys.min(groups * GROUP)
        } else {
            keys
        };
        let short = if tail == 0 { 0 } else { (GROUP - tail) * last };
        let batches = geometry.batches as u128;

        Self {
            pairs: batches * (GROUP as u128 * leaf_rows - short as u128),
            leaf_rows: batches * leaf_rows,
            rows: batches * queries as u128,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::ops::scaled_dot_product_attention) struct PhaseWork {
    jobs: usize,
    contraction_flops: u64,
    operand_bytes: u64,
    tile_bytes: u64,
    output_bytes: u64,
    isa: IsaLane,
    useful_lanes: u16,
}

fn count(value: u128) -> u64 {
    value.min(u128::from(u64::MAX)) as u64
}

const fn mask_bytes(mask: MaskKind) -> u128 {
    match mask {
        MaskKind::None => 0,
        MaskKind::Bool => 1,
        MaskKind::Float => 4,
    }
}

/// Lanes of the score vectors that count as holding a chain: every lane the vectors carry.
///
/// A group of at most `CROSSED_ROWS` rows runs its chains along the keys and a wider group
/// along its rows, padded to whole vectors. The padded lanes are not reported as unused:
/// the selection charges unused lanes and counts a vector schedule's flops as it counts
/// the scalar kernel's, so a padded group would rank behind the scalar kernel it outruns.
fn useful_lanes(isa: IsaLane) -> u16 {
    isa.lanes(4) as u16
}

impl PhaseWork {
    /// The forward: one score product and one value product per pair, the tile passes
    /// between them, and the published rows.
    pub(in crate::ops::scaled_dot_product_attention) fn forward(
        geometry: Geometry<'_>,
        attributes: Attention,
        isa: Option<Isa>,
    ) -> Self {
        let reach = Reach::of(geometry, attributes.options.causal());
        let (depth, values) = (geometry.depth as u128, geometry.values as u128);
        let isa = isa.map_or(IsaLane::Scalar, Isa::lane);
        let leaves = geometry.keys.div_ceil(BLOCK) as u128;

        // The scaled query pack, then each group's keys and values read in place.
        let operands = reach.rows * depth * 8
            + reach.leaf_rows * (depth + values) * 4
            + reach.pairs * mask_bytes(attributes.mask);
        // A tile is written by the score product, rewritten by the softmax and read by the
        // value product; an explicit mask and the causal rule each add a read and a write.
        let masks =
            u128::from(attributes.mask != MaskKind::None) + u128::from(attributes.options.causal());
        let tiles = reach.pairs * (16 + 8 * masks);
        // Value sums of a leaf, the level stack when there are several, and the rows.
        let stacked = if leaves > 1 { leaves * 12 } else { 4 };
        let outputs = reach.rows * (values * (stacked + 4) + 8);

        Self {
            jobs: geometry.batches * geometry.queries.div_ceil(GROUP),
            contraction_flops: count(2 * reach.pairs * (depth + values)),
            operand_bytes: count(operands),
            tile_bytes: count(tiles),
            output_bytes: count(outputs),
            isa,
            useful_lanes: useful_lanes(isa),
        }
    }

    /// The fused adjoint for `demand`. A split run forms each leaf's tiles once for the
    /// rows and once more for the columns; a fused run shares them.
    pub(in crate::ops::scaled_dot_product_attention) fn adjoint(
        shape: (Geometry<'_>, Attention, Option<Isa>),
        demand: Demand,
        split: bool,
    ) -> Self {
        let (geometry, attributes, isa) = shape;
        let reach = Reach::of(geometry, attributes.options.causal());
        let (depth, values) = (geometry.depth as u128, geometry.values as u128);
        let isa = isa.map_or(IsaLane::Scalar, Isa::lane);

        // One tile pair: the scores, and the output-gradient products when anything
        // reads the score adjoints.
        let pair = depth + if demand.weighs() { values } else { 0 };
        let mut formed = 1u128;
        if demand.weighs() && geometry.keys > BLOCK {
            // Rows of several leaves form their tiles once more to sum the deltas.
            formed += 1;
        }
        if split && demand.weighs() && demand.columns() {
            formed += 1;
        }

        let gradients = [
            (demand.query, depth),
            (demand.key, depth),
            (demand.value, values),
        ];
        let width: u128 = gradients
            .iter()
            .map(|&(wanted, width)| if wanted { width } else { 0 })
            .sum();
        let terms = formed * pair + width;

        let operands = reach.rows * (depth + values) * 8 * formed
            + reach.leaf_rows * pair * 4 * formed
            + reach.pairs * mask_bytes(attributes.mask) * formed
            + reach.rows * 12;
        // Each tile is written by its product, rewritten by its pass and read by the
        // gradient products.
        let tiles = reach.pairs * 16 * formed * if demand.weighs() { 2 } else { 1 };
        let outputs = reach.rows * if demand.query { depth * 12 } else { 0 }
            + reach.leaf_rows
                * 8
                * (if demand.key { depth } else { 0 } + if demand.value { values } else { 0 });

        Self {
            jobs: geometry.batches * geometry.queries.div_ceil(GROUP),
            contraction_flops: count(2 * reach.pairs * terms),
            operand_bytes: count(operands),
            tile_bytes: count(tiles),
            output_bytes: count(outputs),
            isa,
            useful_lanes: useful_lanes(isa),
        }
    }

    /// The float-mask gradient: one scalar score chain and one output-gradient chain per
    /// pair, one job per mask element.
    pub(in crate::ops::scaled_dot_product_attention) fn mask(
        shape: (Geometry<'_>, Attention),
        elements: usize,
    ) -> Self {
        let (geometry, attributes) = shape;
        let reach = Reach::of(geometry, attributes.options.causal());
        let (depth, values) = (geometry.depth as u128, geometry.values as u128);

        Self {
            jobs: elements,
            contraction_flops: count(2 * reach.pairs * (depth + values)),
            operand_bytes: count(reach.pairs * ((depth + values) * 8 + 16)),
            tile_bytes: 0,
            output_bytes: count(elements as u128 * 4),
            isa: IsaLane::Scalar,
            useful_lanes: 1,
        }
    }

    #[inline]
    pub(in crate::ops::scaled_dot_product_attention) const fn jobs(self) -> usize {
        self.jobs
    }

    #[inline]
    pub(in crate::ops::scaled_dot_product_attention) const fn contraction_flops(self) -> u64 {
        self.contraction_flops
    }

    #[inline]
    pub(in crate::ops::scaled_dot_product_attention) const fn useful_lanes(self) -> u16 {
        self.useful_lanes
    }

    /// Bytes the pass reads and writes outside its registers.
    #[inline]
    pub(in crate::ops::scaled_dot_product_attention) const fn useful_bytes(self) -> u64 {
        self.operand_bytes
            .saturating_add(self.tile_bytes)
            .saturating_add(self.output_bytes)
    }

    /// Bytes of the operands read and the rows published.
    #[inline]
    pub(in crate::ops::scaled_dot_product_attention) const fn logical_bytes(self) -> u64 {
        self.operand_bytes.saturating_add(self.output_bytes)
    }
}

pub(in crate::ops::scaled_dot_product_attention) fn runtime_isa(runtime: &Runtime) -> Option<Isa> {
    isa_for(runtime.cpu_features())
}

/// Inputs are the owning runtime's hardware-intersected effective features.
pub(in crate::ops::scaled_dot_product_attention) fn isa_for(
    features: crate::runtime::CpuFeatures,
) -> Option<Isa> {
    if features.avx2() && features.fma() {
        Some(Isa::Avx2)
    } else if features.avx512f() && features.fma() {
        Some(Isa::Avx512)
    } else {
        None
    }
}

/// What a private adjoint schedule is built from: the names of its serial, two-worker,
/// four-worker and wider schedules, the work of a team of each size, one worker's scratch
/// elements and the products' blocking.
#[derive(Clone, Copy)]
pub(in crate::ops::scaled_dot_product_attention) struct Teams<'work> {
    pub(in crate::ops::scaled_dot_product_attention) names: [&'static str; 4],
    pub(in crate::ops::scaled_dot_product_attention) work: &'work dyn Fn(u32) -> PhaseWork,
    pub(in crate::ops::scaled_dot_product_attention) scratch: usize,
    pub(in crate::ops::scaled_dot_product_attention) blocking: ChainBlocking,
}

/// The serial schedule and every team the client and the jobs admit: two, four, and the
/// widest team above four with a job and its share of the flops for each worker. A team
/// whose work is below [`ADJOINT_TEAM_FLOPS`] can only be forced.
pub(in crate::ops::scaled_dot_product_attention) fn configurations(
    runtime: &Runtime,
    teams: Teams<'_>,
) -> ConfigurationSet {
    let serial = (teams.work)(1);
    if serial.jobs == 0 {
        return ConfigurationSet::EMPTY;
    }

    let client = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client());
    let limit = client.min(serial.jobs).clamp(1, u32::MAX as usize) as u32;
    let wide = widest_paying(client.min(u32::MAX as usize) as u32, |workers| {
        workers <= limit && wide_flops_pay((teams.work)(workers).contraction_flops, workers)
    });
    let mut candidates = ConfigurationSet::EMPTY;

    for (index, workers) in [1u32, 2, 4].into_iter().chain(wide).enumerate() {
        if workers > limit {
            continue;
        }

        let work = (teams.work)(workers);
        let scratch = (teams.scratch as u64)
            .saturating_mul(4)
            .saturating_mul(u64::from(workers));

        let candidate = KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(teams.names[index], "1.0.0"),
            resources: ResourceRequirements::new(workers).with_scratch(scratch, false),
            isa: work.isa,
            tail: TailStrategy::SmallerEdgeTile,
            packing: PackingChoice::PrivatePanel,
            traversal: Traversal::MatmulMnk,
            replay: true,
            tiles: tile_fields(teams.blocking),
            mr: GROUP as u16,
            nr: 0,
            partition: if workers == 1 {
                PartitionMode::Static
            } else {
                PartitionMode::Dynamic
            },
            work: WorkFacts::analytical(
                (
                    work.contraction_flops,
                    work.logical_bytes(),
                    work.useful_bytes().saturating_add(scratch),
                    0,
                ),
                (4, work.useful_lanes, work.isa.lanes(4) as u16),
                false,
            ),
        })
        .expect("attention adjoint configuration is valid");

        candidates.push(
            if workers > 1 && work.contraction_flops < ADJOINT_TEAM_FLOPS {
                candidate.for_force()
            } else {
                candidate
            },
        );
    }

    candidates
}

/// The blocking as a schedule's `(rows, columns, terms)` tile fields.
pub(in crate::ops::scaled_dot_product_attention) fn tile_fields(
    blocking: ChainBlocking,
) -> (u16, u16, u16) {
    let field = |extent: usize| extent.clamp(1, usize::from(u16::MAX)) as u16;
    (
        field(blocking.rows),
        field(blocking.columns),
        field(blocking.terms),
    )
}

/// The blocking a schedule's tile fields carry.
pub(in crate::ops::scaled_dot_product_attention) fn tiled(
    configuration: KernelConfiguration,
) -> ChainBlocking {
    ChainBlocking {
        rows: usize::from(configuration.tile_m().max(1)),
        columns: usize::from(configuration.tile_n().max(1)),
        terms: usize::from(configuration.tile_k().max(1)),
    }
}
