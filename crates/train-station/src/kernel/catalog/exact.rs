//! Opt-in reconstruction of a complete registered schedule, without timing or substitution.

use std::any::Any;

use crate::error::TensorError;
use crate::kernel::catalog::SelectedSchedule;
use crate::kernel::catalog::traffic::opaque_traffic;
use crate::kernel::{
    ConfigurationParameters, ConfigurationQuery, CostInput, DispatchMode, FallbackReason, IsaLane,
    KernelConfiguration, KernelDescriptor, MAX_CANDIDATES, MAX_PROPOSALS, estimate_cost,
};
use crate::operation::OutputAlias;
use crate::runtime::Catalog;

pub(super) fn select<'a>(
    (catalog, kernel, index): (&Catalog, &'a KernelDescriptor, u32),
    (aliases, attributes, query): (&[OutputAlias], &dyn Any, ConfigurationQuery<'_>),
    parameters: ConfigurationParameters,
) -> Result<SelectedSchedule<'a>, TensorError> {
    if let DispatchMode::Force {
        configuration,
        configuration_version,
        workers,
        ..
    } = catalog.dispatch_mode()
        && (configuration
            .as_deref()
            .is_some_and(|name| name != parameters.identity().name())
            || configuration_version
                .as_deref()
                .is_some_and(|version| version != parameters.identity().version())
            || workers.is_some_and(|workers| workers != parameters.workers()))
    {
        return Err(TensorError::catalog(
            "exact configuration identity mismatch",
        ));
    }

    let features = catalog.cpu_features();
    let isa_enabled = match parameters.isa() {
        IsaLane::Scalar => true,
        IsaLane::Sse => features.sse2(),
        IsaLane::Avx2 => features.avx2(),
        IsaLane::Avx512 => features.avx512f(),
    };

    if !isa_enabled {
        return Err(TensorError::catalog(
            "exact configuration ISA is ineligible",
        ));
    }

    if parameters.workers() > query.worker_limit() {
        return Err(TensorError::catalog(
            "exact configuration exceeds the worker limit",
        ));
    }

    let seed = kernel.configurations(attributes, query);
    let mut found = seed.matching(parameters);

    if seed.is_empty() && parameters == KernelConfiguration::OPAQUE.parameters() {
        found =
            Some(KernelConfiguration::OPAQUE.with_work(opaque_traffic(query.signature(), aliases)));
    }

    // Replay covers the bounded tuning space, including teams admitted by a
    // narrower tuning byte floor. No search or allocation is added to automatic calls.
    if found.is_none() {
        for page in 0..(MAX_PROPOSALS / MAX_CANDIDATES) as u8 {
            let proposed =
                kernel.configurations(attributes, query.proposing(page).with_team_bytes_kib(0));
            found = proposed.matching(parameters);
            if found.is_some() || proposed.omitted() == 0 {
                break;
            }
        }
    }

    let configuration = found.ok_or_else(|| {
        TensorError::catalog("exact configuration is ineligible for the current signature")
    })?;

    Ok(SelectedSchedule {
        kernel,
        kernel_index: index,
        configuration,
        cost: estimate_cost(CostInput::from_work(
            configuration.workers(),
            configuration.work(),
            configuration.traversal().elementwise_bandwidth(),
        )),
        fallback: FallbackReason::Force,
    })
}
