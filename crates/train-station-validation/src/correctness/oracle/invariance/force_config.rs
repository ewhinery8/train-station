//! One forced kernel configuration to re-execute, and the probe that lists a kernel's schedules.

use train_station::kernel::{ConfigurationQuery, Kernel};

/// One forced configuration to re-execute.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ForceConfig {
    pub name: String,
    pub version: String,
    pub configuration: Option<String>,
    pub workers: Option<u32>,
    pub available: bool,
}

impl ForceConfig {
    /// A registered path with no schedule forced; `available` says whether the host runs it.
    pub(in crate::correctness) fn path(name: &str, version: &str, available: bool) -> Self {
        Self {
            name: name.to_string(),
            version: version.to_string(),
            configuration: None,
            workers: None,
            available,
        }
    }

    /// One schedule of an available path, forced at its worker count.
    pub(in crate::correctness) fn scheduled(
        name: &str,
        version: &str,
        (configuration, workers): (String, u32),
    ) -> Self {
        Self {
            name: name.to_string(),
            version: version.to_string(),
            configuration: Some(configuration),
            workers: Some(workers),
            available: true,
        }
    }
}

/// The `(schedule name, workers)` pairs the kernel lists for the query, in its own order, less
/// the schedules `keeps` rejects.
pub(in crate::correctness) fn listed_schedules<K: Kernel>(
    kernel: &K,
    attributes: &K::Attributes,
    query: ConfigurationQuery<'_>,
    keeps: fn(&str) -> bool,
) -> Vec<(String, u32)> {
    kernel
        .configurations(attributes, query)
        .as_slice()
        .iter()
        .map(|configuration| {
            (
                configuration.identity().name().to_string(),
                configuration.resources().workers(),
            )
        })
        .filter(|(name, _)| keeps(name))
        .collect()
}

/// Every schedule the kernel lists.
pub(in crate::correctness) fn keeps_every_schedule(_name: &str) -> bool {
    true
}

/// Every schedule except the serial fallback that runs an opaque body.
pub(in crate::correctness) fn keeps_non_opaque_schedules(name: &str) -> bool {
    name != "opaque-serial"
}

/// Concrete schedules: neither the opaque serial fallback nor a narrower-vector alias.
pub(in crate::correctness) fn keeps_concrete_schedules(name: &str) -> bool {
    keeps_non_opaque_schedules(name) && !name.contains("narrower-vector")
}
