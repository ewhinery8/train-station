//! Schedules of generated device variants as tuning candidates.
//!
//! A device entry lists a finite set of schedules (block and vector geometry for the
//! CUDA provider); the first legal schedule is the analytical default. Tuning proposes
//! the others as candidates of the same variant, each admitted by the entry for the invocation's extent,
//! and a record names one by its configuration parameters, never by a position that a
//! different entry could reorder.
use crate::execution::admit_device_schedule;
use crate::kernel::KernelConfiguration;
use crate::layout::Layout;
use crate::plan::compile::select::Selected;
use crate::plan::compile::variants::VariantSet;
use crate::plan::{Executable, Extension};

/// Output elements of an invocation of `selected`: the resolved shape of a shape variant,
/// the frozen one of an exact variant.
pub(in crate::plan) fn elements(variant: &Executable, selected: &Selected) -> usize {
    selected
        .layout
        .as_ref()
        .or_else(|| variant.plan.outputs.first().map(|spec| &spec.layout))
        .map_or(0, Layout::numel)
}

/// First schedule admitting the real extent and supported resources. The empty list's
/// implicit opaque schedule goes through the same predicate as every listed schedule.
pub(in crate::plan) fn analytical(set: &VariantSet, mut selected: Selected) -> Option<Selected> {
    let variant = &set.variants[selected.index].executable;
    let Extension::Device(device) = &variant.plan.extension else {
        return Some(selected);
    };

    let extent = elements(variant, &selected);
    let ordinal = (0..device.entry.configurations().len().max(1)).find_map(|ordinal| {
        let ordinal = u8::try_from(ordinal).ok()?;
        admit_device_schedule(device.entry.as_ref(), ordinal, extent).map(|_| ordinal)
    })?;

    selected.ordinal = ordinal;
    Some(selected)
}

/// Configuration of an already admitted selection, including an implicit opaque schedule.
#[inline]
pub(in crate::plan) fn configuration(set: &VariantSet, selected: &Selected) -> KernelConfiguration {
    let plan = &set.variants[selected.index].executable.plan;
    match &plan.extension {
        Extension::Device(device) => match device.entry.configurations() {
            [] => KernelConfiguration::OPAQUE,
            listed => listed[usize::from(selected.ordinal)],
        },
        _ => plan.configuration,
    }
}

/// `selected` scheduled as `configuration` names, or `None` when the entry no longer
/// lists that schedule or does not admit it for this extent. A variant without a device
/// entry has one schedule, so it is returned unchanged.
pub(in crate::plan) fn schedule(
    set: &VariantSet,
    selected: Selected,
    configuration: &KernelConfiguration,
) -> Option<Selected> {
    let variant = &set.variants[selected.index].executable;
    let Extension::Device(device) = &variant.plan.extension else {
        return Some(selected);
    };

    let parameters = configuration.parameters();
    let listed = device.entry.configurations();
    let ordinal = if listed.is_empty() && parameters == KernelConfiguration::OPAQUE.parameters() {
        0
    } else {
        listed
            .iter()
            .position(|listed| listed.parameters() == parameters)?
    };

    let ordinal = u8::try_from(ordinal).ok()?;
    admit_device_schedule(device.entry.as_ref(), ordinal, elements(variant, &selected))?;

    Some(Selected {
        ordinal,
        ..selected
    })
}

/// Every schedule `selected` can run, as `(ordinal, configuration)`: the entry's admitted
/// schedules for a device variant, the variant's own for any other.
pub(in crate::plan) fn schedules(
    set: &VariantSet,
    selected: &Selected,
) -> Vec<(u8, KernelConfiguration)> {
    let variant = &set.variants[selected.index].executable;
    let Extension::Device(device) = &variant.plan.extension else {
        return vec![(0, variant.plan.configuration)];
    };

    let extent = elements(variant, selected);
    (0..device.entry.configurations().len().max(1))
        .filter_map(|ordinal| {
            let ordinal = u8::try_from(ordinal).ok()?;
            admit_device_schedule(device.entry.as_ref(), ordinal, extent)
                .map(|configuration| (ordinal, configuration))
        })
        .collect()
}
