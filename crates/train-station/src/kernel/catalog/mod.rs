//! Catalog registration, deterministic candidate ordering, and selection.
use std::any::Any;

use super::{
    ConfigurationQuery, CostEstimate, CostInput, DEFAULT_KERNEL_PRIORITY, DispatchMode,
    ELEMENTWISE_GRAIN, FallbackReason, ForcedSchedule, IsaLane, KernelConfiguration,
    KernelDescriptor, KernelDomain, KernelFeature, KernelIdentity, KernelSignature, Traversal,
    estimate_cost,
};
use crate::error::TensorError;
use crate::kernel::catalog::traffic::opaque_traffic;
use crate::operation::{CatalogOpId, Numerics, Operation, OperationDescriptor, OutputAlias};
use crate::runtime::{Catalog, RuntimeBuilder};

pub(crate) use eligible::eligible_kernels;
pub(crate) use freeze::freeze_kernels;

impl RuntimeBuilder {
    /// Adds a requirement to an unambiguous registered kernel identity.
    ///
    /// Ambiguous names fail without changing any descriptor. Use
    /// [`Self::register_kernel_with_features`] for scoped registration.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if `identity` is not registered or matches
    /// more than one kernel.
    pub fn label_kernel_feature(
        &mut self,
        identity: KernelIdentity,
        feature: KernelFeature,
    ) -> Result<(), TensorError> {
        let mut matches = self
            .kernels
            .iter_mut()
            .filter(|kernel| kernel.identity() == identity);
        let kernel = matches
            .next()
            .ok_or_else(|| TensorError::catalog("kernel identity is not registered"))?;

        if matches.next().is_some() {
            return Err(TensorError::catalog(
                "kernel identity is ambiguous; register requirements with the kernel",
            ));
        }
        kernel.require_feature(feature);

        Ok(())
    }

    /// Sets how the runtime chooses among registered kernels.
    pub fn dispatch_mode(mut self, mode: DispatchMode) -> Self {
        self.dispatch_mode = mode;
        self
    }

    /// Sets the numerical permissions captured with every invocation.
    pub fn numerics(mut self, numerics: Numerics) -> Self {
        self.numerics = numerics;
        self
    }

    /// Drops kernels labeled with `feature` from automatic and forced selection.
    pub fn disable_kernel_feature(mut self, feature: KernelFeature) -> Self {
        if !self.disabled_features.contains(&feature) {
            self.disabled_features.push(feature);
        }
        self
    }
}

impl Catalog {
    /// Frozen registered kernels in catalog order.
    #[inline]
    pub fn kernels(&self) -> &[KernelDescriptor] {
        &self.kernels
    }

    /// Kernel this catalog's [`DispatchMode`] selects for `operation` and `signature`, or
    /// `None` if none is eligible.
    ///
    /// Automatic mode picks the lowest configuration cost, with priority as the tie-break.
    pub fn lookup_kernel<O: Operation>(
        &self,
        operation: &O,
        signature: KernelSignature<'_>,
    ) -> Option<&KernelDescriptor> {
        let descriptor = self.operation_for::<O>()?;
        select_kernel(
            self,
            (descriptor.id(), operation.attributes()),
            ConfigurationQuery::new(signature, None, 1),
        )
        .ok()
        .map(|selected| selected.kernel)
    }
}

#[derive(Clone, Copy)]
struct Ranked {
    kernel_index: u32,
    configuration: KernelConfiguration,
    cost: CostEstimate,
    priority: i32,
    fallback: FallbackReason,
}

/// Chosen kernel and the complete schedule to request/bind.
#[derive(Clone, Copy)]
pub(crate) struct SelectedSchedule<'a> {
    pub kernel: &'a KernelDescriptor,
    pub kernel_index: u32,
    pub configuration: KernelConfiguration,
    pub cost: CostEstimate,
    pub fallback: FallbackReason,
}

pub(crate) fn select_kernel<'a>(
    catalog: &'a Catalog,
    invocation: (CatalogOpId, &dyn Any),
    query: ConfigurationQuery<'_>,
) -> Result<SelectedSchedule<'a>, TensorError> {
    let descriptor = catalog
        .operation(invocation.0)
        .expect("validated operation id");
    let aliases = descriptor.aliases();
    let signature = query.signature();
    let error =
        |error| catalog.operation_device_error(descriptor.identity(), (signature.inputs, error));
    let offered = eligible::offered(catalog, descriptor, signature);
    let eligible = |kernel: &KernelDescriptor| {
        eligible::is_eligible(catalog, kernel, (invocation.1, signature))
    };

    match catalog.dispatch_mode() {
        DispatchMode::Automatic => {
            let ranked =
                rank_candidates(catalog, (aliases, offered, invocation.1, query), eligible)
                    .map_err(error)?;
            finish_selection(catalog, &ranked).map_err(error)
        }
        DispatchMode::Force {
            name,
            version,
            provider,
            configuration,
            configuration_version,
            workers,
            parameters,
        } => {
            // A forced identity is searched in the whole list: naming a kernel is explicit.
            let matches = |kernel: &KernelDescriptor| {
                kernel.identity().name == name.as_str()
                    && kernel.identity().version == version.as_str()
                    && provider.is_none_or(|provider| kernel.provider() == provider)
            };

            let mut matching = descriptor
                .all_candidates()
                .iter()
                .map(|&index| (index, &catalog.kernels()[index as usize]))
                .filter(|(_, kernel)| matches(kernel));
            let forced = matching.next();

            if matching.next().is_some() {
                return Err(error(TensorError::catalog(
                    "forced kernel is ambiguous; qualify the provider",
                )));
            }

            match forced {
                Some((index, kernel)) => {
                    if !eligible(kernel) {
                        let kind = if kernel.devices_permitted(signature) {
                            crate::ErrorKind::Catalog
                        } else {
                            crate::ErrorKind::Device
                        };
                        return Err(error(TensorError::new(kind, "forced kernel is ineligible")));
                    }

                    if let Some(parameters) = parameters {
                        if provider.is_none() {
                            return Err(error(TensorError::catalog(
                                "exact replay requires a qualified provider",
                            )));
                        }
                        return exact::select(
                            (catalog, kernel, index),
                            (aliases, invocation.1, query),
                            *parameters,
                        )
                        .map_err(error);
                    }

                    let forced = configuration
                        .as_deref()
                        .zip(*workers)
                        .map(|(name, workers)| ForcedSchedule {
                            name,
                            workers,
                            version: configuration_version.as_deref(),
                        });
                    let ranked = rank_one(kernel, (aliases, index, invocation.1, query), forced);

                    if ranked.best.is_none() {
                        return Err(error(TensorError::catalog(if forced.is_some() {
                            "forced configuration is ineligible"
                        } else {
                            "forced kernel is ineligible"
                        })));
                    }

                    let mut selected = finish_selection(catalog, &ranked).map_err(error)?;
                    if forced.is_some() {
                        selected.fallback = FallbackReason::Force;
                    }

                    Ok(selected)
                }
                None => {
                    let registered = catalog.kernels().iter().any(matches);
                    if registered {
                        let ranked = rank_candidates(
                            catalog,
                            (aliases, offered, invocation.1, query),
                            eligible,
                        )
                        .map_err(error)?;
                        finish_selection(catalog, &ranked).map_err(error)
                    } else {
                        Err(error(TensorError::catalog(
                            "forced kernel is not registered",
                        )))
                    }
                }
            }
        }
    }
}

/// Streaming minimum. Every candidate participates; no per-call ranking array.
struct RankedSet {
    best: Option<Ranked>,
    priority_tie: bool,
}

impl RankedSet {
    fn empty() -> Self {
        Self {
            best: None,
            priority_tie: false,
        }
    }

    fn push(&mut self, item: Ranked) {
        let Some(best) = self.best.as_ref() else {
            self.best = Some(item);
            return;
        };
        match item.cost.ranking().cmp(&best.cost.ranking()) {
            std::cmp::Ordering::Less => {
                self.best = Some(item);
                self.priority_tie = false;
            }
            std::cmp::Ordering::Equal => {
                self.priority_tie |= item.kernel_index != best.kernel_index;
                if selection_key(&item) < selection_key(best) {
                    self.best = Some(item);
                }
            }
            std::cmp::Ordering::Greater => {}
        }
    }
}

fn rank_candidates(
    catalog: &Catalog,
    job: (&[OutputAlias], &[u32], &dyn Any, ConfigurationQuery<'_>),
    eligible: impl Fn(&KernelDescriptor) -> bool,
) -> Result<RankedSet, TensorError> {
    let (aliases, candidates, attributes, query) = job;
    let mut ranked = RankedSet::empty();

    for &index in candidates {
        let kernel = &catalog.kernels()[index as usize];
        if !eligible(kernel) {
            continue;
        }
        push_kernel_schedules(
            &mut ranked,
            kernel,
            (aliases, index, attributes, query, true, None),
        );
    }

    if ranked.best.is_none() {
        if !candidates.is_empty()
            && candidates.iter().all(|&index| {
                !catalog.kernels()[index as usize].devices_permitted(query.signature())
            })
        {
            return Err(TensorError::new(
                crate::ErrorKind::Device,
                "no kernel permits the requested input/output devices",
            ));
        }

        let signature = query.signature();
        if signature
            .inputs
            .iter()
            .chain(signature.outputs)
            .any(|spec| spec.device != crate::runtime::CPU_DEVICE)
        {
            return Err(TensorError::device("no eligible kernel"));
        }

        return Err(TensorError::catalog("no eligible kernel"));
    }

    Ok(ranked)
}

fn rank_one(
    kernel: &KernelDescriptor,
    job: (&[OutputAlias], u32, &dyn Any, ConfigurationQuery<'_>),
    forced: Option<ForcedSchedule<'_>>,
) -> RankedSet {
    let mut ranked = RankedSet::empty();
    push_kernel_schedules(
        &mut ranked,
        kernel,
        (job.0, job.1, job.2, job.3, false, forced),
    );
    ranked
}

fn selection_key(item: &Ranked) -> (u64, std::cmp::Reverse<i32>, u32) {
    (
        item.cost.ranking(),
        std::cmp::Reverse(item.priority),
        item.configuration.workers(),
    )
}

fn push_kernel_schedules(
    ranked: &mut RankedSet,
    kernel: &KernelDescriptor,
    job: (
        &[OutputAlias],
        u32,
        &dyn Any,
        ConfigurationQuery<'_>,
        bool,
        Option<ForcedSchedule<'_>>,
    ),
) {
    let (aliases, index, attributes, query, drop_scalar_on_vector_kernel, forced) = job;
    let enumerated = kernel.configurations(attributes, query);
    let layouts = query.signature();
    let numel = layouts
        .outputs
        .first()
        .map(|spec| spec.layout.numel() as u64)
        .unwrap_or(0);

    if enumerated.is_empty() {
        let work = opaque_traffic(layouts, aliases);
        let configuration = KernelConfiguration::OPAQUE.with_work(work);
        if forced.is_some_and(|force| !matches_forced(configuration, force)) {
            return;
        }

        ranked.push(Ranked {
            kernel_index: index,
            configuration,
            cost: estimate_cost(CostInput::from_work(1, work, true)),
            priority: kernel.priority(),
            fallback: FallbackReason::Selected,
        });
        return;
    }

    for configuration in enumerated.as_slice() {
        if forced.map_or(configuration.force_only(), |force| {
            !matches_forced(*configuration, force)
        }) {
            continue;
        }

        #[cfg(any(test, feature = "validation"))]
        if forced.is_none()
            && crate::kernel::elementwise_gate::skip(*configuration, enumerated.as_slice())
        {
            continue;
        }

        if drop_scalar_on_vector_kernel
            && !kernel.features().is_empty()
            && configuration.isa() == IsaLane::Scalar
        {
            continue;
        }

        let bandwidth = configuration.traversal().elementwise_bandwidth();
        let fallback = if numel == 0 {
            FallbackReason::EmptyDirect
        } else if configuration.traversal() == Traversal::StridedDirect {
            FallbackReason::StridedDirect
        } else if configuration.workers() == 1 && numel < ELEMENTWISE_GRAIN as u64 {
            FallbackReason::TinySerial
        } else {
            FallbackReason::Selected
        };

        ranked.push(Ranked {
            kernel_index: index,
            configuration: *configuration,
            cost: estimate_cost(CostInput::from_work(
                configuration.workers(),
                configuration.work(),
                bandwidth,
            )),
            priority: kernel.priority(),
            fallback,
        });
    }
}

fn matches_forced(configuration: KernelConfiguration, force: ForcedSchedule<'_>) -> bool {
    configuration.identity().name() == force.name
        && configuration.workers() == force.workers
        && force
            .version
            .is_none_or(|version| configuration.identity().version() == version)
}

fn finish_selection<'a>(
    catalog: &'a Catalog,
    ranked: &RankedSet,
) -> Result<SelectedSchedule<'a>, TensorError> {
    let Some(best) = ranked.best.as_ref() else {
        return Err(TensorError::catalog("no eligible kernel"));
    };
    Ok(SelectedSchedule {
        kernel: &catalog.kernels()[best.kernel_index as usize],
        kernel_index: best.kernel_index,
        configuration: best.configuration,
        cost: best.cost,
        fallback: if ranked.priority_tie {
            FallbackReason::PriorityTie
        } else {
            best.fallback
        },
    })
}

mod eligible;
mod exact;
mod freeze;
#[cfg(test)]
mod tests;
mod traffic;

mod registration;
