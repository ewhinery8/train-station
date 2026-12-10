//! Resident variants of one compiled definition and their byte accounting.
use std::sync::Arc;

use crate::kernel::{
    CostInput, FallbackReason, KernelConfiguration, KernelIdentity, WorkFacts, estimate_cost,
};
use crate::plan::cache::{Footprint, SourceCharge, fusion_footprint, plan_bytes, rounded};
use crate::plan::compile::report::{
    CompileReport, DeclineReason, Declined, VariantKind, VariantReport,
};
use crate::plan::compile::shape::ShapeProgram;
use crate::plan::region::bind_nodes;
use crate::plan::{Executable, Extension, Fusion, Plan, clamped_worker_limit};
use crate::{CatalogDtypeId, DeviceInstance, Runtime, TensorError};

/// How an invocation is matched to a variant.
#[derive(Clone, Copy, Debug)]
pub(in crate::plan) enum Guard {
    /// Input layouts equal the executable's frozen input specifications.
    Exact,
    /// At least `floor` output elements; `packed_only` also requires packed operands.
    Shape { floor: usize, packed_only: bool },
}

/// One resident executable and the guard that admits it.
#[derive(Debug)]
pub(in crate::plan) struct Variant {
    pub(in crate::plan) executable: Arc<Executable>,
    pub(in crate::plan) guard: Guard,
    /// Catalog ids of each output, resolved once so application never searches the catalog.
    pub(in crate::plan) outputs: Box<[(CatalogDtypeId, DeviceInstance)]>,
}

impl Variant {
    pub(in crate::plan) fn new(
        executable: Arc<Executable>,
        guard: Guard,
        runtime: &Runtime,
    ) -> Self {
        let outputs = executable
            .plan
            .outputs
            .iter()
            .map(|spec| {
                (
                    runtime
                        .catalog()
                        .lookup_dtype(spec.dtype)
                        .expect("validated dtype"),
                    *runtime
                        .catalog()
                        .lookup_device(spec.device)
                        .expect("validated device"),
                )
            })
            .collect();
        Self {
            executable,
            guard,
            outputs,
        }
    }
}

/// Immutable compiled artifact: the shared definition, ordered variants, the shape
/// program and the bounded report. Exact variants precede shape classes, which descend.
#[derive(Debug)]
pub(crate) struct VariantSet {
    pub(in crate::plan) definition: Arc<Fusion>,
    pub(in crate::plan) variants: Box<[Variant]>,
    pub(in crate::plan) shape: Option<ShapeProgram>,
    pub(in crate::plan) report: CompileReport,
    pub(in crate::plan) limits: crate::plan::CompileLimits,
    pub(in crate::plan) preparation_epoch: u64,
    /// Source, fallback and every variant use one non-CPU device exclusively.
    pub(in crate::plan) cpu_independent: bool,
}

/// Bounded decline records.
pub(in crate::plan) struct Declines {
    pub(in crate::plan) list: Vec<Declined>,
    limit: usize,
    pub(in crate::plan) omitted: usize,
}

impl Declines {
    pub(in crate::plan) fn new(limit: usize) -> Self {
        Self {
            list: Vec::new(),
            limit,
            omitted: 0,
        }
    }

    pub(in crate::plan) fn push(
        &mut self,
        (kind, workers): (VariantKind, u32),
        reason: DeclineReason,
    ) {
        if self.list.len() < self.limit {
            self.list.push(Declined::new(kind, workers, reason));
        } else {
            self.omitted += 1;
        }
    }
}

pub(in crate::plan) struct Built {
    pub(in crate::plan) variants: Vec<Variant>,
    pub(in crate::plan) reports: Vec<VariantReport>,
    pub(in crate::plan) shape: Option<ShapeProgram>,
    pub(in crate::plan) declines: Declines,
}

/// Retained bytes of one variant: its plan, native code, the output catalog ids it
/// resolves once, and a source it alone owns. Excludes its slot in the variant and
/// report slices; [`slot_bytes`] charges those.
pub(in crate::plan) fn variant_bytes(
    executable: &Arc<Executable>,
    definition: &Arc<Fusion>,
) -> Footprint {
    let shared = executable
        .plan
        .source
        .as_ref()
        .is_none_or(|source| Arc::ptr_eq(source, definition));

    let code = match &executable.plan.extension {
        Extension::Native(native) => native.entry.code_bytes(),
        Extension::Device(device) => device.entry.code_bytes(),
        _ => 0,
    };

    let plan = plan_bytes(
        executable,
        if shared {
            SourceCharge::Shared
        } else {
            SourceCharge::Owned
        },
    );

    let outputs =
        rounded(executable.plan.outputs.len() * size_of::<(CatalogDtypeId, DeviceInstance)>());

    plan.sum(Footprint::proven(rounded(code) + outputs))
}

/// Bytes of the variant and report slices when `count` variants are resident.
pub(in crate::plan) fn slot_bytes(count: usize) -> usize {
    rounded(count * size_of::<Variant>()) + rounded(count * size_of::<VariantReport>())
}

/// The single accounting figure for `CompileLimits.bytes` and `PlanCache` retention:
/// root, shared definition (once), every variant (source counted as a pointer),
/// native code, the shape program and the bounded report.
///
/// Cache admission uses [`compiled_bytes`]; an unproven footprint (unsized operation
/// ownership) counts only inline objects, so the byte limit and report are lower bounds.
/// Compilation bounds the returned root by this figure on every path: the builder
/// reserves the mandatory root and each retained object, and [`finish`] checks the total.
pub(in crate::plan) fn compiled_footprint(root: &Executable) -> Option<Footprint> {
    let Extension::Variants(set) = &root.plan.extension else {
        return None;
    };

    let mut total = plan_bytes(root, SourceCharge::Shared).sum(fusion_footprint(&set.definition));
    total = total.sum(Footprint::proven(
        rounded(size_of::<VariantSet>())
            + set
                .shape
                .as_ref()
                .map_or(0, |program| rounded(program.bytes()))
            + slot_bytes(set.variants.len())
            + rounded(size_of_val(set.report.declined.as_ref())),
    ));

    for variant in &set.variants {
        total = total.sum(variant_bytes(&variant.executable, &set.definition));
    }

    Some(total)
}

/// Retained bytes of a compiled artifact, or `None` when any owner is unsized.
pub(in crate::plan) fn compiled_bytes(root: &Executable) -> Option<usize> {
    compiled_footprint(root)?.bound()
}

pub(in crate::plan) fn empty_set(definition: &Arc<Fusion>) -> VariantSet {
    VariantSet {
        definition: Arc::clone(definition),
        variants: Box::new([]),
        limits: crate::plan::CompileLimits::DEFAULT,
        shape: None,
        preparation_epoch: 0,
        cpu_independent: false,
        report: CompileReport {
            variants: Box::new([]),
            declined: Box::new([]),
            omitted: 0,
            bytes: 0,
        },
    }
}

/// The compiled root: a data-free plan over the definition's representative metadata.
pub(in crate::plan) fn root(
    runtime: &Runtime,
    definition: &Arc<Fusion>,
    mut set: VariantSet,
) -> Result<Arc<Executable>, TensorError> {
    let specs = definition
        .inputs
        .iter()
        .map(|input| input.spec.clone())
        .collect();

    let binding = bind_nodes(definition, specs)?;
    let region = binding.region(definition);

    set.preparation_epoch = runtime
        .cpu_executor()
        .client_preparation_epoch(runtime.cpu_client());

    let device = region.inputs()[0].device;
    set.cpu_independent = device != crate::CPU_DEVICE
        && region.specs().iter().all(|spec| spec.device == device)
        && !set.variants.is_empty()
        && set
            .variants
            .iter()
            .all(|variant| matches!(variant.executable.plan.extension, Extension::Device(_)));

    let terminal = region
        .nodes()
        .last()
        .ok_or_else(|| TensorError::catalog("a compiled definition needs an operation"))?;

    let hardware = runtime.cpu_hardware();
    let plan = Plan {
        source: Some(Arc::clone(definition)),
        tiled: None,
        scratch: Box::new([]),
        physical: None,
        operation: terminal.operation_id(),
        attributes: terminal.operation.snapshot(),
        inputs: region.inputs().into(),
        outputs: region
            .outputs()
            .iter()
            .map(|slot| region.specs()[slot.index()].clone())
            .collect(),
        numerics: region.numerics(),
        failure: region.failure(),
        aliases: region.aliases().into(),
        kernel: KernelIdentity {
            name: "compiled_root",
            version: "1.0.0",
        },
        kernel_index: 0,
        configuration: KernelConfiguration::OPAQUE,
        hardware_epoch: hardware.epoch(),
        worker_limit: clamped_worker_limit(runtime),
        cost: estimate_cost(CostInput::from_work(1, WorkFacts::NONE, false)),
        fallback: FallbackReason::Selected,
        extension: Extension::Variants(Box::new(set)),
    };

    plan.into_executable(runtime)
}

/// Assembles the final artifact and enforces `limits.bytes` on the whole of it: the root,
/// shared definition, variants, code, shape program and report. Decline records are
/// diagnostic, so the newest are omitted (and counted) before the artifact is refused;
/// a mandatory part above the limit is a catalog error and the built variants drop.
/// The report carries the retained-byte figure, a lower bound when an operation owns
/// unsized memory.
pub(in crate::plan) fn finish(
    runtime: &Runtime,
    definition: &Arc<Fusion>,
    (built, limits): (Built, crate::plan::CompileLimits),
) -> Result<Arc<Executable>, TensorError> {
    let Built {
        variants,
        reports,
        shape,
        declines,
    } = built;

    let set = VariantSet {
        definition: Arc::clone(definition),
        variants: variants.into_boxed_slice(),
        limits,
        preparation_epoch: 0,
        cpu_independent: false,
        shape,
        report: CompileReport {
            variants: reports.into_boxed_slice(),
            declined: declines.list.into_boxed_slice(),
            omitted: declines.omitted,
            bytes: 0,
        },
    };

    let sized = root(runtime, definition, set)?;
    let mut bytes = compiled_footprint(&sized)
        .map(|footprint| footprint.bytes)
        .ok_or_else(|| TensorError::catalog("compiled definition has unsized attributes"))?;

    let Ok(Executable { mut plan, catalog }) = Arc::try_unwrap(sized) else {
        unreachable!("the sizing root is unshared");
    };

    let Extension::Variants(set) = &mut plan.extension else {
        unreachable!("a compiled root holds its variants");
    };

    if bytes > limits.bytes {
        bytes = fit_declines(&mut set.report, bytes, limits.bytes)?;
    }

    set.report.bytes = bytes;
    Ok(Arc::new(Executable { plan, catalog }))
}

/// Omits the newest decline records until the artifact fits `limit`; returns its figure.
fn fit_declines(
    report: &mut CompileReport,
    bytes: usize,
    limit: usize,
) -> Result<usize, TensorError> {
    let size = size_of::<Declined>();
    let kept = report.declined.len();
    let fixed = bytes.saturating_sub(rounded(kept * size));

    if fixed > limit {
        return Err(TensorError::catalog(
            "compiled artifact exceeds the byte limit",
        ));
    }

    let room = limit - fixed;
    let fit = (0..=kept)
        .rev()
        .find(|&count| rounded(count * size) <= room)
        .unwrap_or(0);

    let mut list = std::mem::take(&mut report.declined).into_vec();
    list.truncate(fit);
    report.omitted += kept - fit;
    report.declined = list.into_boxed_slice();

    Ok(fixed + rounded(fit * size))
}
